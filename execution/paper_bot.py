# -*- coding: utf-8 -*-
"""
execution/paper_bot.py
───────────────────────
Automated paper trading bot for the BTC Multi-Horizon Engine.

Architecture
────────────
  • Wakes up exactly at the top of every minute (12:01:00, 12:02:00, …)
  • Calls GET /api/v1/signals/btc → parses JSON
  • Enters a virtual position when composite_signal is STRONG_LONG or STRONG_SHORT
  • Exits the position when composite_signal flips to NEUTRAL, LONG, or SHORT
    (i.e., when the "strong" conviction reverses or dissolves)
  • Uses ccxt Binance to fetch the live bid/ask for realistic fill price
  • Logs all trades to paper_trades.csv with full P&L accounting
  • Prints a rich terminal summary after every closed trade

Trade P&L Accounting
─────────────────────
  Virtual entry fill = ask price (buying) or bid price (selling)
  Virtual exit  fill = bid price (closing long) or ask price (closing short)
  Taker fee deducted on both legs = PAPER_TAKER_FEE * trade_size_usd
  Net P&L (USD) = (exit_price / entry_price - 1) * direction * size - fees

Usage
─────
  # Start the API server first:
  py -3.13 -m uvicorn api.main:app --host 0.0.0.0 --port 8000

  # Then in a second terminal:
  py -3.13 execution/paper_bot.py [--size 1000] [--fee 0.0005]
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv

load_dotenv(override=False)

# ── Encoding fix for Windows ──────────────────────────────────────────────────
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf_8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Config ────────────────────────────────────────────────────────────────────
SIGNAL_ENDPOINT  = os.getenv("PAPER_SIGNAL_ENDPOINT",
                              "http://localhost:8000/api/v1/signals/btc")
TRADE_SIZE_USD   = float(os.getenv("PAPER_TRADE_SIZE_USD",  "1000.0"))
TAKER_FEE        = float(os.getenv("PAPER_TAKER_FEE",       "0.0005"))
TRADES_CSV       = Path(os.getenv("PAPER_TRADES_CSV",
                                   "execution/paper_trades.csv"))
SYMBOL           = "BTC/USDT"

# Signals that trigger a position entry
ENTRY_SIGNALS    = {"STRONG_LONG", "STRONG_SHORT"}

# Signals that trigger a position exit (if currently holding)
EXIT_SIGNALS     = {"NEUTRAL", "LONG", "SHORT", "STRONG_LONG", "STRONG_SHORT"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("paper_bot")


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class Position:
    side:          str         # "LONG" or "SHORT"
    entry_ts:      str         # ISO timestamp
    entry_price:   float       # fill price at entry
    entry_signal:  str         # composite signal that triggered entry
    size_usd:      float       # notional in USD
    entry_fee:     float       # USD fee paid at entry
    btc_qty:       float       # = size_usd / entry_price


@dataclass
class ClosedTrade:
    side:           str
    entry_ts:       str
    exit_ts:        str
    entry_price:    float
    exit_price:     float
    entry_signal:   str
    exit_signal:    str
    size_usd:       float
    btc_qty:        float
    gross_pnl_usd:  float
    fees_usd:       float
    net_pnl_usd:    float
    net_pnl_pct:    float
    hold_minutes:   float


# ── Exchange helper ───────────────────────────────────────────────────────────

def _get_binance():
    """Create a public ccxt Binance instance (no auth needed for market data)."""
    import ccxt
    api_key = os.getenv("BINANCE_API_KEY", "")
    secret  = os.getenv("BINANCE_SECRET", "")
    return ccxt.binance({
        "apiKey":  api_key  or None,
        "secret":  secret   or None,
        "options": {"defaultType": "spot"},
    })


def _fetch_bid_ask(exchange) -> tuple[float, float]:
    """Fetch live bid/ask from Binance order book (level 1)."""
    ob  = exchange.fetch_order_book(SYMBOL, limit=1)
    bid = float(ob["bids"][0][0]) if ob["bids"] else 0.0
    ask = float(ob["asks"][0][0]) if ob["asks"] else 0.0
    return bid, ask


def _fetch_mid_price(exchange) -> float:
    """Fall back to ticker mid-price if order book fetch fails."""
    try:
        ticker = exchange.fetch_ticker(SYMBOL)
        return float(ticker["last"])
    except Exception:
        return 0.0


# ── Signal fetcher ────────────────────────────────────────────────────────────

async def _get_signal(client: httpx.AsyncClient) -> dict | None:
    try:
        resp = await client.get(SIGNAL_ENDPOINT, timeout=5.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.ConnectError:
        log.error("Cannot connect to API — is the server running at %s?",
                  SIGNAL_ENDPOINT)
        return None
    except Exception as exc:
        log.warning("Signal fetch error: %s", exc)
        return None


# ── CSV logger ────────────────────────────────────────────────────────────────

def _init_csv():
    TRADES_CSV.parent.mkdir(parents=True, exist_ok=True)
    if not TRADES_CSV.exists():
        with open(TRADES_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(ClosedTrade.__dataclass_fields__))
            writer.writeheader()
        log.info("Created trade log: %s", TRADES_CSV)


def _log_trade_csv(trade: ClosedTrade):
    with open(TRADES_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ClosedTrade.__dataclass_fields__))
        writer.writerow(asdict(trade))


# ── Terminal P&L summary ──────────────────────────────────────────────────────

def _print_trade_summary(trade: ClosedTrade, all_trades: list[ClosedTrade]):
    sep = "─" * 68
    total_pnl = sum(t.net_pnl_usd for t in all_trades)
    total_fees = sum(t.fees_usd for t in all_trades)
    wins = sum(1 for t in all_trades if t.net_pnl_usd > 0)
    win_rate = wins / len(all_trades) * 100 if all_trades else 0

    print(f"\n{sep}")
    print("  CLOSED TRADE")
    print(sep)
    print(f"  Side          : {trade.side}")
    print(f"  Entry         : {trade.entry_ts}  @ ${trade.entry_price:>12,.2f}")
    print(f"  Exit          : {trade.exit_ts}  @ ${trade.exit_price:>12,.2f}")
    print(f"  Hold time     : {trade.hold_minutes:.1f} min")
    print(f"  Signal        : {trade.entry_signal}  →  {trade.exit_signal}")
    print(f"  Size          : ${trade.size_usd:,.2f}  ({trade.btc_qty:.6f} BTC)")
    print(sep)
    pnl_sign = "+" if trade.net_pnl_usd >= 0 else ""
    print(f"  Gross P&L     : {pnl_sign}${trade.gross_pnl_usd:,.4f}")
    print(f"  Fees          :  -${trade.fees_usd:,.4f}")
    print(f"  Net P&L       : {pnl_sign}${trade.net_pnl_usd:,.4f}  "
          f"({pnl_sign}{trade.net_pnl_pct:.3f}%)")
    print(sep)
    total_sign = "+" if total_pnl >= 0 else ""
    print(f"  SESSION P&L   : {total_sign}${total_pnl:,.4f} "
          f"({len(all_trades)} trades, {win_rate:.1f}% win rate, "
          f"-${total_fees:,.4f} fees)")
    print(f"{sep}\n")


# ── Core bot logic ────────────────────────────────────────────────────────────

class PaperBot:
    def __init__(self, size_usd: float, fee: float):
        self.size_usd       = size_usd
        self.fee            = fee
        self.position:  Optional[Position]  = None
        self.all_trades:    list[ClosedTrade] = []
        self.exchange       = None
        self.tick_count     = 0

    def startup(self):
        self.exchange = _get_binance()
        _init_csv()
        self._load_history()
        log.info("Paper bot started | size=$%.0f | fee=%.3f%% | symbol=%s",
                 self.size_usd, self.fee * 100, SYMBOL)
        log.info("Endpoint: %s", SIGNAL_ENDPOINT)
        log.info("Waiting for STRONG_LONG or STRONG_SHORT signal …")

    def _load_history(self):
        self.all_trades = []
        if TRADES_CSV.exists():
            try:
                import csv
                with open(TRADES_CSV, "r") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        trade = ClosedTrade(
                            side          = row["side"],
                            entry_ts      = row["entry_ts"],
                            exit_ts       = row["exit_ts"],
                            entry_price   = float(row["entry_price"]),
                            exit_price    = float(row["exit_price"]),
                            entry_signal  = row["entry_signal"],
                            exit_signal   = row["exit_signal"],
                            size_usd      = float(row["size_usd"]),
                            btc_qty       = float(row["btc_qty"]),
                            gross_pnl_usd = float(row["gross_pnl_usd"]),
                            fees_usd      = float(row["fees_usd"]),
                            net_pnl_usd   = float(row["net_pnl_usd"]),
                            net_pnl_pct   = float(row["net_pnl_pct"]),
                            hold_minutes  = float(row["hold_minutes"]),
                        )
                        self.all_trades.append(trade)
                log.info("Loaded %d historical trades from CSV", len(self.all_trades))
            except Exception as e:
                log.warning("Failed to load trade history from CSV: %s", e)

    def _save_state(self, current_price: float):
        initial_equity = 10000.0
        realized_pnl = sum(t.net_pnl_usd for t in self.all_trades)
        
        unrealized_pnl = 0.0
        pos_dict = None
        if self.position:
            pos = self.position
            if pos.side == "LONG":
                unrealized_pnl = (current_price - pos.entry_price) * pos.btc_qty
            else:
                unrealized_pnl = (pos.entry_price - current_price) * pos.btc_qty
            pos_dict = asdict(pos)
            pos_dict["unrealized_pnl"] = unrealized_pnl
            pos_dict["current_price"] = current_price
            
        equity_balance = initial_equity + realized_pnl + unrealized_pnl
        wins = sum(1 for t in self.all_trades if t.net_pnl_usd > 0)
        win_rate = wins / len(self.all_trades) * 100 if self.all_trades else 0.0
        
        state = {
            "active_position": pos_dict,
            "initial_equity": initial_equity,
            "realized_pnl": realized_pnl,
            "unrealized_pnl": unrealized_pnl,
            "equity_balance": equity_balance,
            "total_trades": len(self.all_trades),
            "win_rate": win_rate,
            "closed_trades": [asdict(t) for t in self.all_trades[-10:]],  # last 10 trades
            "last_update": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        
        try:
            state_file = Path("execution/paper_state.json")
            state_file.write_text(json.dumps(state, indent=2))
        except Exception as e:
            log.warning("Failed to save paper state JSON: %s", e)

    def _open_position(self, composite: str, current_price: float):
        """Simulate entering a virtual position."""
        try:
            bid, ask = _fetch_bid_ask(self.exchange)
        except Exception:
            mid = current_price or _fetch_mid_price(self.exchange)
            bid, ask = mid * 0.9995, mid * 1.0005

        side         = "LONG" if composite == "STRONG_LONG" else "SHORT"
        fill_price   = ask if side == "LONG" else bid
        entry_fee    = self.size_usd * self.fee
        btc_qty      = (self.size_usd - entry_fee) / fill_price

        self.position = Position(
            side         = side,
            entry_ts     = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            entry_price  = fill_price,
            entry_signal = composite,
            size_usd     = self.size_usd,
            entry_fee    = entry_fee,
            btc_qty      = btc_qty,
        )
        log.info("▶ OPENED %s  @ $%.2f  (%.6f BTC, fee=$%.4f)",
                 side, fill_price, btc_qty, entry_fee)

    def _close_position(self, composite: str, current_price: float) -> ClosedTrade:
        """Simulate closing the current virtual position."""
        pos = self.position
        try:
            bid, ask = _fetch_bid_ask(self.exchange)
        except Exception:
            mid = current_price or _fetch_mid_price(self.exchange)
            bid, ask = mid * 0.9995, mid * 1.0005

        # Exit fill: closing a long → sell at bid; closing a short → buy at ask
        exit_price  = bid if pos.side == "LONG" else ask
        exit_fee    = self.size_usd * self.fee
        fees_total  = pos.entry_fee + exit_fee

        # Gross P&L
        if pos.side == "LONG":
            gross_pnl = (exit_price / pos.entry_price - 1) * self.size_usd
        else:
            gross_pnl = (1 - exit_price / pos.entry_price) * self.size_usd

        net_pnl     = gross_pnl - fees_total
        net_pnl_pct = net_pnl / self.size_usd * 100

        entry_dt    = datetime.strptime(pos.entry_ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        exit_dt     = datetime.now(timezone.utc)
        hold_min    = (exit_dt - entry_dt).total_seconds() / 60

        trade = ClosedTrade(
            side          = pos.side,
            entry_ts      = pos.entry_ts,
            exit_ts       = exit_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            entry_price   = pos.entry_price,
            exit_price    = exit_price,
            entry_signal  = pos.entry_signal,
            exit_signal   = composite,
            size_usd      = self.size_usd,
            btc_qty       = pos.btc_qty,
            gross_pnl_usd = gross_pnl,
            fees_usd      = fees_total,
            net_pnl_usd   = net_pnl,
            net_pnl_pct   = net_pnl_pct,
            hold_minutes  = hold_min,
        )

        self.position = None
        return trade

    def _load_state_from_disk(self):
        """Load latest active position and history to stay synced with manual trades from the UI."""
        # 1. Reload position
        state_file = Path("execution/paper_state.json")
        if state_file.exists():
            try:
                state_data = json.loads(state_file.read_text(encoding="utf-8"))
                pos_data = state_data.get("active_position")
                if pos_data:
                    self.position = Position(
                        side         = pos_data["side"],
                        entry_ts     = pos_data["entry_ts"],
                        entry_price  = float(pos_data["entry_price"]),
                        entry_signal = pos_data.get("entry_signal", "MANUAL"),
                        size_usd     = float(pos_data["size_usd"]),
                        entry_fee    = float(pos_data["entry_fee"]),
                        btc_qty      = float(pos_data["btc_qty"]),
                    )
                else:
                    self.position = None
            except Exception as e:
                log.warning("Failed to load paper state JSON during on_tick: %s", e)
        else:
            self.position = None

        # 2. Reload trade history
        self._load_history()

    async def on_tick(self, client: httpx.AsyncClient):
        self.tick_count += 1

        # Load latest state from disk to sync with manual orders
        self._load_state_from_disk()

        # Fetch signal
        signal_data = await _get_signal(client)
        if not signal_data:
            return

        composite     = signal_data.get("composite_signal", "NEUTRAL")
        current_price = float(signal_data.get("current_price", 0))
        inference_ms  = signal_data.get("inference_ms", 0)
        predictions   = signal_data.get("predictions", {})

        # Pretty-print horizon summary every tick
        short_summary = " | ".join(
            f"{h}:{p.get('direction','?')[:1]}({p.get('expected_return_pct',0):+.2f}%)"
            for h, p in predictions.items()
        )
        log.info("[tick %04d] %-16s | $%.2f | %s | %.0fms",
                 self.tick_count, composite, current_price,
                 short_summary, inference_ms)

        # ── Position management ───────────────────────────────────────────────

        if self.position is None:
            # Entry: only on STRONG signals
            if composite in ENTRY_SIGNALS:
                self._open_position(composite, current_price)
            else:
                log.debug("  No position. Waiting for STRONG signal …")

        else:
            pos = self.position
            # Exit condition: signal flips away from the entry direction
            should_exit = False

            if pos.side == "LONG" and composite in ("STRONG_SHORT", "SHORT", "NEUTRAL"):
                should_exit = True
                reason = "signal flipped"
            elif pos.side == "SHORT" and composite in ("STRONG_LONG", "LONG", "NEUTRAL"):
                should_exit = True
                reason = "signal flipped"
            elif pos.side == "LONG" and composite == "STRONG_LONG":
                # Still holding strong — no exit
                log.info("  Holding LONG position (entry=$%.2f, current=$%.2f, "
                         "unrealised=%+.3f%%)",
                         pos.entry_price, current_price,
                         (current_price / pos.entry_price - 1) * 100)
            elif pos.side == "SHORT" and composite == "STRONG_SHORT":
                log.info("  Holding SHORT position (entry=$%.2f, current=$%.2f, "
                         "unrealised=%+.3f%%)",
                         pos.entry_price, current_price,
                         (1 - current_price / pos.entry_price) * 100)

            if should_exit:
                log.info("◀ CLOSING %s — %s", pos.side, reason)
                trade = self._close_position(composite, current_price)
                self.all_trades.append(trade)
                _log_trade_csv(trade)
                _print_trade_summary(trade, self.all_trades)

                # Immediately re-enter if the new signal is strong in the other direction
                if composite in ENTRY_SIGNALS:
                    self._open_position(composite, current_price)

        # Save state on every tick
        self._save_state(current_price)


# ── Main event loop ───────────────────────────────────────────────────────────

async def run_bot(size_usd: float, fee: float):
    bot = PaperBot(size_usd=size_usd, fee=fee)
    bot.startup()

    async with httpx.AsyncClient() as client:
        # Verify server is up before starting loop
        log.info("Checking API connectivity …")
        health = None
        for attempt in range(5):
            try:
                r = await client.get(
                    SIGNAL_ENDPOINT.replace("/signals/btc", "/health").replace(
                        "/api/v1", ""), timeout=5.0)
                health = r.json()
                break
            except Exception as exc:
                log.warning("Health check attempt %d failed: %s", attempt + 1, exc)
                await asyncio.sleep(3)

        if health is None:
            log.error("API server unreachable after 5 attempts. Exiting.")
            return

        log.info("API healthy | models=%s", health.get("models_ready", []))
        log.info("─" * 68)
        log.info("Paper trading loop active. Ctrl-C to stop.")
        log.info("─" * 68)

        while True:
            # Align to top of next minute
            now = datetime.now(timezone.utc)
            seconds_to_next = 60.0 - now.second - now.microsecond / 1_000_000
            await asyncio.sleep(max(0.5, seconds_to_next))

            t0 = time.perf_counter()
            await bot.on_tick(client)
            elapsed = (time.perf_counter() - t0) * 1000
            log.debug("  Tick processing: %.1f ms", elapsed)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    global SIGNAL_ENDPOINT
    parser = argparse.ArgumentParser(
        description="BTC Paper Trading Bot — consumes /api/v1/signals/btc"
    )
    parser.add_argument("--size",    type=float, default=TRADE_SIZE_USD,
                        help=f"Virtual trade size in USD (default: {TRADE_SIZE_USD})")
    parser.add_argument("--fee",     type=float, default=TAKER_FEE,
                        help=f"Taker fee fraction (default: {TAKER_FEE})")
    parser.add_argument("--endpoint", type=str, default=SIGNAL_ENDPOINT,
                        help="Signal endpoint URL")
    args = parser.parse_args()

    SIGNAL_ENDPOINT = args.endpoint

    print("""
╔══════════════════════════════════════════════════════════════════════╗
║         BTC Multi-Horizon Engine — Paper Trading Bot                ║
║         Phase 4: Live Market Hookup                                  ║
╚══════════════════════════════════════════════════════════════════════╝
""")

    try:
        asyncio.run(run_bot(size_usd=args.size, fee=args.fee))
    except KeyboardInterrupt:
        print("\n\n  Bot stopped by user. Trade log saved to:", TRADES_CSV)


if __name__ == "__main__":
    main()
