# -*- coding: utf-8 -*-
"""
execution/test_paper_bot.py
────────────────────────────
Smoke test for the paper bot: fires one synthetic tick immediately
(does not wait for minute boundary) to verify the full trade logic path.
"""
from __future__ import annotations
import asyncio, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from execution.paper_bot import PaperBot, SIGNAL_ENDPOINT
import httpx

async def smoke_test():
    import json
    import os
    
    state_file = Path("execution/paper_state.json")
    trades_file = Path("execution/paper_trades.csv")
    
    backup_state = None
    backup_trades = None
    
    if state_file.exists():
        try:
            backup_state = state_file.read_text(encoding="utf-8")
        except Exception:
            pass
            
    if trades_file.exists():
        try:
            backup_trades = trades_file.read_text(encoding="utf-8")
        except Exception:
            pass

    clean_state = {
        "active_position": None,
        "initial_equity": 10000.0,
        "realized_pnl": 0.0,
        "unrealized_pnl": 0.0,
        "equity_balance": 10000.0,
        "total_trades": 0,
        "win_rate": 0.0,
        "closed_trades": [],
        "last_update": "2026-05-30T00:00:00Z"
    }
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(clean_state, indent=2), encoding="utf-8")
    
    if trades_file.exists():
        try:
            os.remove(trades_file)
        except Exception:
            pass

    try:
        bot = PaperBot(size_usd=1000.0, fee=0.0005)
        bot.startup()
        
        bot.position = None
        bot.all_trades = []

        async with httpx.AsyncClient() as client:
            print(f"\n[1] Fetching live signal from {SIGNAL_ENDPOINT} ...")
            try:
                r = await client.get(SIGNAL_ENDPOINT, timeout=8.0)
                data = r.json()
                composite = data.get("composite_signal", "?")
                price     = data.get("current_price", 0)
                preds     = data.get("predictions", {})
                print(f"    composite={composite}  price=${price:,.2f}")
                for h, p in preds.items():
                    print(f"    {h:>4}: {p['direction']:<8} {p['expected_return_pct']:+.4f}%  [{p['confidence']}]")
            except Exception as e:
                print(f"    ERROR: {e}")
                return

            print("\n[2] Simulating STRONG_LONG tick ...")
            data_strong = {**data, "composite_signal": "STRONG_LONG", "current_price": price or 95000}
            from unittest.mock import patch, AsyncMock

            async def mock_get(*args, **kwargs):
                resp = AsyncMock()
                resp.raise_for_status = lambda: None
                resp.json = lambda: data_strong
                return resp

            with patch.object(client, "get", side_effect=mock_get):
                await bot.on_tick(client)

            assert bot.position is not None, "Position should be open after STRONG_LONG"
            print(f"    Position opened: {bot.position.side} @ ${bot.position.entry_price:,.2f}")

            print("\n[3] Simulating STRONG_SHORT tick (should close + re-open SHORT) ...")
            data_short = {**data, "composite_signal": "STRONG_SHORT", "current_price": price or 95000}
            async def mock_get2(*args, **kwargs):
                resp = AsyncMock()
                resp.raise_for_status = lambda: None
                resp.json = lambda: data_short
                return resp

            with patch.object(client, "get", side_effect=mock_get2):
                await bot.on_tick(client)

            assert len(bot.all_trades) == 1, "Should have 1 closed trade"
            t = bot.all_trades[0]
            print(f"    Trade closed: P&L=${t.net_pnl_usd:+.4f}  ({t.net_pnl_pct:+.3f}%)")
            assert bot.position is not None and bot.position.side == "SHORT"
            print(f"    Re-opened: SHORT @ ${bot.position.entry_price:,.2f}")

            print("\n[4] Simulating NEUTRAL tick (should close SHORT) ...")
            data_neutral = {**data, "composite_signal": "NEUTRAL", "current_price": price or 95000}
            async def mock_get3(*args, **kwargs):
                resp = AsyncMock()
                resp.raise_for_status = lambda: None
                resp.json = lambda: data_neutral
                return resp

            with patch.object(client, "get", side_effect=mock_get3):
                await bot.on_tick(client)

            assert len(bot.all_trades) == 2, "Should have 2 closed trades"
            assert bot.position is None, "No open position after NEUTRAL"
            t2 = bot.all_trades[1]
            print(f"    Trade 2 closed: P&L=${t2.net_pnl_usd:+.4f}  ({t2.net_pnl_pct:+.3f}%)")

            total_pnl = sum(tr.net_pnl_usd for tr in bot.all_trades)
            print(f"\n  Total session P&L: ${total_pnl:+.4f}")
            print(f"  CSV logged to: execution/paper_trades.csv")
            print("\n  SMOKE TEST PASSED")
            
    finally:
        if backup_state is not None:
            state_file.write_text(backup_state, encoding="utf-8")
        else:
            if state_file.exists():
                try:
                    os.remove(state_file)
                except Exception:
                    pass
                    
        if backup_trades is not None:
            trades_file.write_text(backup_trades, encoding="utf-8")
        else:
            if trades_file.exists():
                try:
                    os.remove(trades_file)
                except Exception:
                    pass

if __name__ == "__main__":
    asyncio.run(smoke_test())
