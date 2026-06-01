# -*- coding: utf-8 -*-
"""
ingestion/institutional_ingestor.py
─────────────────────────────────────
Pulls institutional BTC metrics (CME basis, ETF flows) from live APIs.

Live data priority:
  1. CoinGlass API  (COINGLASS_API_KEY) — ETF net inflows, BTC trust flows
  2. yfinance (no key)                  — CME futures basis (BTC=F vs BTC-USD)
  3. Mock (AR-1 synthetic) if all sources fail

All keys read from environment (.env via python-dotenv).

Public surface:  run(days=365) → pd.DataFrame (daily, UTC index)
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv(override=False)

try:
    import httpx
    _HAS_HTTPX = True
except ImportError:
    _HAS_HTTPX = False

logger = logging.getLogger(__name__)

_CG_BASE = "https://open-api.coinglass.com/public/v2"


# ── HTTP helper ───────────────────────────────────────────────────────────────

def _get_json(url: str, headers: dict, params: dict,
              retries: int = 3) -> dict | list | None:
    if not _HAS_HTTPX:
        return None
    for attempt in range(retries):
        try:
            r = httpx.get(url, headers=headers, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPStatusError as e:
            logger.warning("HTTP %d attempt %d: %s", e.response.status_code,
                           attempt + 1, url)
            if e.response.status_code in (401, 403):
                return None
            if e.response.status_code == 429:
                time.sleep(60)
        except Exception as exc:
            logger.warning("Request attempt %d failed: %s", attempt + 1, exc)
            time.sleep(2 ** attempt)
    return None


# ── CoinGlass: ETF flows ──────────────────────────────────────────────────────

def _fetch_etf_coinglass(api_key: str, days: int) -> pd.DataFrame:
    """
    Fetch BTC spot ETF net inflow history from CoinGlass.
    Covers IBIT, FBTC, GBTC, ARKB and all US-listed BTC ETFs.
    """
    headers = {"coinglassSecret": api_key}

    # Primary: Bitcoin ETF net inflow
    data = _get_json(f"{_CG_BASE}/etf/bitcoin/netInflow/history",
                     headers, {"type": "1"})  # type=1 → daily
    if data and isinstance(data, dict) and data.get("data"):
        try:
            rows   = data["data"]
            df_tmp = pd.DataFrame(rows)
            # CoinGlass returns timestamps in ms
            ts_col  = next((c for c in ("timestamp","t","date") if c in df_tmp.columns), None)
            amt_col = next((c for c in ("amount","v","value","netInflow") if c in df_tmp.columns), None)
            if ts_col and amt_col:
                idx = pd.to_datetime(df_tmp[ts_col], unit="ms", utc=True)
                s   = pd.Series(
                    df_tmp[amt_col].values.astype(float) / 1e6,  # → USD millions
                    index=idx,
                    name="etf_net_inflow_usd_m"
                ).sort_index().tail(days)
                logger.info("  CoinGlass ETF inflow: %d rows", len(s))
                df = s.to_frame()
                df["inst_source"] = "coinglass"
                df.index.name     = "timestamp"
                return df
        except Exception as exc:
            logger.warning("CoinGlass ETF parse error: %s", exc)

    return pd.DataFrame()


# ── yfinance: CME basis ───────────────────────────────────────────────────────

def _fetch_cme_basis_yfinance(days: int) -> pd.DataFrame:
    """
    Approximates CME BTC futures basis using Yahoo Finance.
    basis_pct = (BTC=F close / BTC-USD close - 1) * 100
    No API key required.
    """
    try:
        import yfinance as yf
    except ImportError:
        logger.info("yfinance not installed — skipping CME basis fetch.")
        return pd.DataFrame()

    end   = datetime.now(timezone.utc)
    start = end - timedelta(days=days + 10)
    s_str, e_str = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")

    try:
        spot    = yf.download("BTC-USD", start=s_str, end=e_str,
                              interval="1d", progress=False, auto_adjust=True)
        futures = yf.download("BTC=F",   start=s_str, end=e_str,
                              interval="1d", progress=False, auto_adjust=True)
    except Exception as exc:
        logger.warning("yfinance download failed: %s", exc)
        return pd.DataFrame()

    if spot.empty or futures.empty:
        return pd.DataFrame()

    close_col = "Close" if "Close" in spot.columns else "close"
    s = spot[[close_col]].rename(columns={close_col: "spot_close"})
    f = futures[[close_col]].rename(columns={close_col: "futures_close"})
    merged = s.join(f, how="inner")
    merged.index = pd.to_datetime(merged.index, utc=True)
    merged.index.name = "timestamp"
    merged["cme_basis_pct"] = (merged["futures_close"] / merged["spot_close"] - 1.0) * 100.0
    merged["inst_source"]   = "yfinance"
    logger.info("  yfinance CME basis: %d rows", len(merged))
    return merged[["cme_basis_pct", "inst_source"]].tail(days)


# ── Farside Investors Spot ETF scraper ─────────────────────────────────────────

def _fetch_farside_etf(days: int) -> pd.DataFrame:
    """
    Scrape live daily spot ETF net flows from Farside Investors.
    No keys required.
    """
    import httpx
    urls = ["https://farside.in/btc/", "https://farside.co.uk/btc/"]
    html = None
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }

    for url in urls:
        try:
            r = httpx.get(url, headers=headers, timeout=10.0, follow_redirects=True)
            if r.status_code == 200:
                html = r.text
                logger.info(f"Successfully fetched ETF data from {url}")
                break
        except Exception as e:
            logger.warning(f"Failed to fetch ETF data from {url}: {e}")

    if not html:
        return pd.DataFrame()

    try:
        tables = pd.read_html(html)
        df_etf = None
        for t in tables:
            col_str = str(t.columns.tolist()).lower()
            if "total" in col_str or "ibit" in col_str:
                df_etf = t
                break
        if df_etf is None and len(tables) > 0:
            df_etf = tables[0]

        if df_etf is not None:
            if isinstance(df_etf.columns, pd.MultiIndex):
                df_etf.columns = df_etf.columns.get_level_values(-1)

            first_col = df_etf.columns[0]
            df_etf = df_etf.rename(columns={first_col: "Date"})

            date_col = "Date"
            total_col = None
            for c in df_etf.columns:
                if "total" in str(c).lower():
                    total_col = c
                    break
            if not total_col:
                total_col = df_etf.columns[-1]

            df_cleaned = df_etf[[date_col, total_col]].dropna()
            df_cleaned["Date"] = pd.to_datetime(df_cleaned["Date"], errors="coerce")
            df_cleaned = df_cleaned.dropna(subset=["Date"])

            def clean_numeric(val):
                if pd.isna(val):
                    return 0.0
                val_str = str(val).strip().replace("$", "").replace(",", "")
                if not val_str:
                    return 0.0
                if val_str.startswith("(") and val_str.endswith(")"):
                    val_str = "-" + val_str[1:-1]
                try:
                    return float(val_str)
                except ValueError:
                    return 0.0

            df_cleaned["etf_net_inflow_usd_m"] = df_cleaned[total_col].apply(clean_numeric)
            df_cleaned = df_cleaned.set_index("Date")
            df_cleaned.index.name = "timestamp"
            df_cleaned.index = pd.to_datetime(df_cleaned.index, utc=True)
            df_cleaned = df_cleaned.sort_index()

            df_out = df_cleaned[["etf_net_inflow_usd_m"]].copy()
            df_out["inst_source"] = "farside"

            end_dt = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
            idx = pd.date_range(end=end_dt, periods=days, freq="D", tz="UTC")
            df_out = df_out.reindex(idx).fillna(0.0)
            df_out["inst_source"] = "farside"
            df_out.index.name = "timestamp"
            return df_out
    except Exception as e:
        logger.error(f"Error parsing farside HTML table: {e}")

    return pd.DataFrame()


def _fallback_baseline(days: int) -> pd.DataFrame:
    idx = pd.date_range(
        end=datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0),
        periods=days, freq="D", tz="UTC",
    )
    df = pd.DataFrame({
        "cme_basis_pct":        3.5,
        "etf_net_inflow_usd_m": 0.0,
        "etf_flow_7d_sum":      0.0,
        "inst_source":          "fallback",
    }, index=idx)
    df.index.name = "timestamp"
    return df


# ── Feature engineering ───────────────────────────────────────────────────────

def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    if "cme_basis_pct" in df.columns:
        roll30_mean = df["cme_basis_pct"].rolling(30, min_periods=1).mean()
        roll30_std  = df["cme_basis_pct"].rolling(30, min_periods=1).std().replace(0, 1)
        df["cme_basis_zscore_30d"] = (df["cme_basis_pct"] - roll30_mean) / roll30_std
        df["basis_slope"]          = df["cme_basis_pct"].diff(7)

    if "etf_net_inflow_usd_m" in df.columns:
        df["etf_flow_7d_sum"] = (
            df["etf_net_inflow_usd_m"].rolling(7, min_periods=1).sum()
        )
        df["etf_momentum"]    = df["etf_flow_7d_sum"].diff(7)

    df["pillar"] = "Institutional"
    return df


# ── Public entry-point ────────────────────────────────────────────────────────

def run(days: int = 365) -> pd.DataFrame:
    """
    Return daily institutional DataFrame.

    Fetch priority:
      1. Farside ETF flows     (no key)
      2. yfinance CME basis    (no key)
      3. fallback baseline
    """
    live_frames: list[pd.DataFrame] = []

    # Step 1 — Farside ETF flows
    logger.info("Institutional: scraping Farside ETF flows …")
    df_farside = _fetch_farside_etf(days)
    if not df_farside.empty:
        live_frames.append(df_farside)

    # Step 2 — yfinance CME basis (always attempt, no key needed)
    logger.info("Institutional: fetching CME basis via yfinance …")
    df_yf = _fetch_cme_basis_yfinance(days)
    if not df_yf.empty:
        live_frames.append(df_yf)

    if live_frames:
        # Merge all live frames on date index
        df = live_frames[0]
        for frame in live_frames[1:]:
            for col in frame.columns:
                if col != "inst_source" and col not in df.columns:
                    df[col] = frame[col].reindex(df.index)
        # Backfill inst_source
        if "inst_source" not in df.columns:
            df["inst_source"] = "live"

        # Fill any missing required columns from baseline
        baseline = _fallback_baseline(days)
        for col in ("cme_basis_pct", "etf_net_inflow_usd_m", "etf_flow_7d_sum"):
            if col not in df.columns:
                logger.info("  Filling missing column %s from baseline fallback", col)
                df[col] = baseline[col].reindex(df.index)
    else:
        logger.info("Institutional → using baseline fallback data.")
        df = _fallback_baseline(days)

    df = _engineer(df)
    logger.info("Institutional done: %d rows × %d cols | src=%s",
                len(df), df.shape[1], df["inst_source"].iloc[0])
    return df
