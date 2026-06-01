"""
ingestion/lob_ingestor.py
─────────────────────────
Pulls 365 days of BTC/USDT 1-minute OHLCV data from Binance via ccxt.
Also synthesises bid/ask spread and volume-derived metrics from the
1-min candles (true L2 snapshots require a premium Binance stream; this
module is architected to slot those in later via the `fetch_orderbook_snapshot`
stub).

Public surface
──────────────
    run(days=365)  → pd.DataFrame  (index = UTC minute timestamps)
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

import ccxt
import numpy as np
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Exchange factory
# ──────────────────────────────────────────────────────────────────────────────

def _build_exchange(api_key: Optional[str] = None,
                    api_secret: Optional[str] = None) -> ccxt.binance:
    """Return an authenticated (or public) Binance ccxt instance."""
    params: dict = {
        "options": {"defaultType": "spot"},
        "rateLimit": True,
        "enableRateLimit": True,
    }
    if api_key and api_secret:
        params["apiKey"] = api_key
        params["secret"] = api_secret
    return ccxt.binance(params)


# ──────────────────────────────────────────────────────────────────────────────
# Core OHLCV fetch (paginated, rate-limit-safe)
# ──────────────────────────────────────────────────────────────────────────────

_SYMBOL        = "BTC/USDT"
_TIMEFRAME     = "1m"
_BATCH_LIMIT   = 1000          # Binance max per request
_SLEEP_BETWEEN = 0.35          # seconds – stay well below rate limits


def _fetch_ohlcv_range(exchange: ccxt.binance,
                       since_ms: int,
                       until_ms: int) -> pd.DataFrame:
    """
    Paginate through the [since_ms, until_ms) range and return a tidy DataFrame.
    Columns: open, high, low, close, volume
    Index  : UTC DatetimeIndex (1-min freq)
    """
    all_rows: list[list] = []
    cursor = since_ms

    total_minutes = (until_ms - since_ms) // 60_000
    pbar = tqdm(total=total_minutes, desc="LOB OHLCV fetch", unit="min")

    while cursor < until_ms:
        try:
            batch = exchange.fetch_ohlcv(
                _SYMBOL,
                timeframe=_TIMEFRAME,
                since=cursor,
                limit=_BATCH_LIMIT,
            )
        except ccxt.NetworkError as exc:
            logger.warning("Network error, retrying in 5 s: %s", exc)
            time.sleep(5)
            continue
        except ccxt.ExchangeError as exc:
            logger.error("Exchange error: %s", exc)
            raise

        if not batch:
            break

        # Filter rows beyond our window
        batch = [r for r in batch if r[0] < until_ms]
        all_rows.extend(batch)
        pbar.update(len(batch))

        last_ts = batch[-1][0]
        if last_ts >= until_ms - 60_000:
            break

        cursor = last_ts + 60_000           # advance one minute past last bar
        time.sleep(_SLEEP_BETWEEN)

    pbar.close()

    if not all_rows:
        logger.warning("No OHLCV rows returned for range %s → %s", since_ms, until_ms)
        return pd.DataFrame()

    df = pd.DataFrame(
        all_rows,
        columns=["timestamp_ms", "open", "high", "low", "close", "volume"],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    df = df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    df = df.drop(columns=["timestamp_ms"])
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Derived LOB / tape metrics
# ──────────────────────────────────────────────────────────────────────────────

def _engineer_lob_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add order-book-derived and tape features that can be reconstructed
    from 1-min OHLCV without a live L2 feed.

    True bid/ask spreads require a WebSocket L2 stream; here we proxy them
    via high–low range (a well-established microstructure estimator) and flag
    the column so downstream code knows the provenance.
    """
    # Spread proxy: Corwin-Schultz estimator variant using H/L
    beta = np.log(df["high"] / df["low"]) ** 2
    df["spread_proxy_pct"] = beta / (8 * np.log(2)) * 100          # % of mid

    # Mid-price
    df["mid_price"]        = (df["high"] + df["low"]) / 2.0

    # Candle body / wick features
    df["body_size"]        = (df["close"] - df["open"]).abs()
    df["upper_wick"]       = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_wick"]       = df[["open", "close"]].min(axis=1) - df["low"]
    df["candle_range"]     = df["high"] - df["low"]

    # Volume metrics
    df["vol_ma_20"]        = df["volume"].rolling(20, min_periods=1).mean()
    df["vol_ratio"]        = df["volume"] / df["vol_ma_20"].replace(0, np.nan)
    df["vwap"]             = (df["close"] * df["volume"]).cumsum() / df["volume"].cumsum()

    # Signed volume (buy vs sell pressure proxy via close position in range)
    candle_range_safe      = df["candle_range"].replace(0, np.nan)
    df["buy_pressure"]     = ((df["close"] - df["low"]) / candle_range_safe).fillna(0.5)
    df["sell_pressure"]    = 1.0 - df["buy_pressure"]
    df["net_buy_vol"]      = df["volume"] * df["buy_pressure"]
    df["net_sell_vol"]     = df["volume"] * df["sell_pressure"]

    # Returns
    df["ret_1m"]           = df["close"].pct_change(1)
    df["ret_5m"]           = df["close"].pct_change(5)
    df["ret_15m"]          = df["close"].pct_change(15)
    df["ret_1h"]           = df["close"].pct_change(60)

    # Volatility (rolling std of log returns)
    log_ret                = np.log(df["close"] / df["close"].shift(1))
    df["vol_1h"]           = log_ret.rolling(60,  min_periods=1).std()
    df["vol_4h"]           = log_ret.rolling(240, min_periods=1).std()

    # Pillar tag
    df["pillar"] = "LOB"
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Stub: live L2 orderbook snapshot (Phase 2 hook)
# ──────────────────────────────────────────────────────────────────────────────

def fetch_orderbook_snapshot(exchange: ccxt.binance,
                             depth: int = 20) -> dict:
    """
    Returns the live L2 orderbook snapshot dict:
        {'bids': [[price, qty], ...], 'asks': [[price, qty], ...]}

    Called during real-time inference (Phase 2). For Phase 1 historical
    back-fill, OHLCV proxies are used instead.
    """
    return exchange.fetch_order_book(_SYMBOL, limit=depth)


# ──────────────────────────────────────────────────────────────────────────────
# Public entry-point
# ──────────────────────────────────────────────────────────────────────────────

def run(days: int = 365,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None) -> pd.DataFrame:
    """
    Ingest `days` of 1-min BTC/USDT OHLCV from Binance and return a fully
    engineered LOB/tape feature DataFrame.

    Parameters
    ----------
    days       : lookback window (default 365)
    api_key    : Binance key (optional – public endpoints only for OHLCV)
    api_secret : Binance secret (optional)

    Returns
    -------
    pd.DataFrame  –  index: UTC DatetimeIndex (1-min),  ~525 600 rows × 24 cols
    """
    logger.info("Starting LOB ingestion (%d days of 1-min OHLCV) …", days)

    exchange = _build_exchange(api_key, api_secret)

    now_ms    = int(datetime.now(timezone.utc).timestamp() * 1000)
    since_ms  = now_ms - days * 24 * 3600 * 1000

    df = _fetch_ohlcv_range(exchange, since_ms, now_ms)

    if df.empty:
        raise RuntimeError("LOB ingestion returned empty DataFrame – check connectivity.")

    df = _engineer_lob_features(df)
    logger.info("LOB ingestion complete: %d rows × %d cols", len(df), df.shape[1])
    return df
