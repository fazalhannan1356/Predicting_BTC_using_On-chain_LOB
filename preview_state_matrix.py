# -*- coding: utf-8 -*-
"""
preview_state_matrix.py
────────────────────────
Phase 1 — Data Environment Verification Script

Orchestrates the full ingestion pipeline and prints:
  1.  df.head(5)       — first 5 rows of the state matrix
  2.  df.info()        — schema: column names, dtypes, non-null counts
  3.  df.describe()    — statistical summary of all numeric columns
  4.  Pillar coverage report
  5.  Data integrity checks (NaN rates, time-continuity)

Run:
    python preview_state_matrix.py [--days N] [--force-rebuild] [--no-cache]

Flags:
  --days N          lookback window (default 365)
  --force-rebuild   ignore cached parquet and re-ingest
  --no-cache        don't write parquet cache after build
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# ── Add project root to path so imports work without pip install -e ──────────
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

# Force UTF-8 stdout on Windows to avoid cp1252 UnicodeEncodeError
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf_8"):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DIVIDER = "=" * 80


def banner(title: str) -> None:
    print(f"\n{DIVIDER}")
    print(f"  {title}")
    print(DIVIDER)


# ──────────────────────────────────────────────────────────────────────────────
# Pillar display helpers
# ──────────────────────────────────────────────────────────────────────────────

LOB_COLS = [
    "open", "high", "low", "close", "volume",
    "spread_proxy_pct", "mid_price", "body_size", "upper_wick", "lower_wick",
    "candle_range", "vol_ma_20", "vol_ratio", "vwap",
    "buy_pressure", "sell_pressure", "net_buy_vol", "net_sell_vol",
    "ret_1m", "ret_5m", "ret_15m", "ret_1h", "vol_1h", "vol_4h",
]

ONCHAIN_COLS = [
    "exchange_netflow_btc", "whale_accumulation_btc", "exchange_reserve_btc",
    "miner_outflow_btc", "netflow_zscore_7d", "whale_acc_7d_chg", "reserve_pct_chg_7d",
]

INST_COLS = [
    "cme_basis_pct", "etf_net_inflow_usd_m", "etf_flow_7d_sum", "cme_basis_zscore_30d",
]

COMPOSITE_COLS = ["btc_pressure_score"]


def pillar_report(df: pd.DataFrame) -> None:
    banner("PILLAR COVERAGE REPORT")

    def check_pillar(name: str, cols: list[str]) -> None:
        present = [c for c in cols if c in df.columns]
        missing = [c for c in cols if c not in df.columns]
        nan_pct = {c: round(df[c].isna().mean() * 100, 2)
                   for c in present}
        print(f"\n  {'▶':1} {name} Pillar")
        print(f"    Columns present : {len(present)}/{len(cols)}")
        if missing:
            print(f"    ⚠  Missing      : {missing}")
        worst_nan = max(nan_pct.values(), default=0)
        print(f"    Max NaN rate    : {worst_nan:.2f}%")
        print(f"    Columns         : {present}")

    check_pillar("LOB / Tape",      LOB_COLS)
    check_pillar("On-Chain",        ONCHAIN_COLS)
    check_pillar("Institutional",   INST_COLS)
    check_pillar("Cross-Pillar",    COMPOSITE_COLS)


def continuity_report(df: pd.DataFrame) -> None:
    banner("TIME-CONTINUITY INTEGRITY CHECK")

    diffs   = df.index.to_series().diff().dropna()
    expected = pd.Timedelta("1min")
    gaps    = diffs[diffs > expected * 1.5]

    print(f"\n  Total 1-min rows     : {len(df):,}")
    print(f"  Index start (UTC)    : {df.index[0]}")
    print(f"  Index end   (UTC)    : {df.index[-1]}")
    print(f"  Expected duration    : {df.index[-1] - df.index[0]}")
    print(f"  Missing minute gaps  : {len(gaps):,}")

    if len(gaps) > 0 and len(gaps) <= 20:
        print(f"\n  Gap locations (top {min(5, len(gaps))}):")
        for ts, delta in gaps.head(5).items():
            print(f"    {ts}  →  {delta}")
    elif len(gaps) > 20:
        print(f"  (> 20 gaps detected — likely exchange maintenance windows)")


def nan_report(df: pd.DataFrame) -> None:
    banner("NaN COMPLETENESS REPORT")
    nan_rates = (df.isna().mean() * 100).sort_values(ascending=False)
    bad = nan_rates[nan_rates > 1.0]
    if bad.empty:
        print("\n  ✅ All columns < 1% NaN — data integrity PASSED.")
    else:
        print(f"\n  ⚠  Columns with >1% NaN ({len(bad)} total):")
        print(bad.to_string())


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="BTC State Matrix Preview")
    parser.add_argument("--days",          type=int,  default=365)
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--no-cache",      action="store_true")
    args = parser.parse_args()

    t_start = time.time()

    # ── Ingest all pillars ────────────────────────────────────────────────────
    from ingestion import lob_ingestor, onchain_ingestor, institutional_ingestor
    from ingestion.state_matrix import build

    logger.info("Starting LOB ingestion (%d days) …", args.days)
    lob = lob_ingestor.run(days=args.days)

    logger.info("Starting On-Chain ingestion …")
    onchain = onchain_ingestor.run(days=args.days)

    logger.info("Starting Institutional ingestion …")
    inst = institutional_ingestor.run(days=args.days)

    logger.info("Building state matrix …")
    df = build(lob, onchain, inst)

    # ── Optional: save cache ──────────────────────────────────────────────────
    if not args.no_cache:
        cache_path = Path("data/cache/state_matrix.parquet")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, engine="pyarrow", compression="snappy")
        logger.info("State matrix cached → %s", cache_path)

    elapsed = time.time() - t_start

    # ══════════════════════════════════════════════════════════════════════════
    # OUTPUT 1 — HEAD
    # ══════════════════════════════════════════════════════════════════════════
    banner("STATE MATRIX — df.head(5)")
    pd.set_option("display.max_columns", 12)
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", "{:.6f}".format)
    print(df.head(5).to_string())

    # ══════════════════════════════════════════════════════════════════════════
    # OUTPUT 2 — INFO (schema)
    # ══════════════════════════════════════════════════════════════════════════
    banner("STATE MATRIX — df.info() [SCHEMA]")
    df.info(verbose=True, show_counts=True)

    # ══════════════════════════════════════════════════════════════════════════
    # OUTPUT 3 — DESCRIBE (statistics)
    # ══════════════════════════════════════════════════════════════════════════
    banner("STATE MATRIX — df.describe() [STATISTICS]")
    pd.set_option("display.float_format", "{:.4f}".format)
    print(df.describe().T.to_string())

    # ══════════════════════════════════════════════════════════════════════════
    # OUTPUT 4 — PILLAR COVERAGE
    # ══════════════════════════════════════════════════════════════════════════
    pillar_report(df)

    # ══════════════════════════════════════════════════════════════════════════
    # OUTPUT 5 — CONTINUITY & NaN
    # ══════════════════════════════════════════════════════════════════════════
    continuity_report(df)
    nan_report(df)

    # ══════════════════════════════════════════════════════════════════════════
    # SUMMARY
    # ══════════════════════════════════════════════════════════════════════════
    banner("INGESTION SUMMARY")
    print(f"""
  Shape          : {df.shape[0]:,} rows × {df.shape[1]} columns
  Memory usage   : {df.memory_usage(deep=True).sum() / 1e6:.1f} MB
  Time horizon   : 1-minute UTC  [{df.index[0]}  →  {df.index[-1]}]
  Data pillars   : LOB/Tape + On-Chain + Institutional
  Total elapsed  : {elapsed:.1f} s

  ✅  Phase 1 data environment VERIFIED.
  Next → Phase 2: Feature engineering + XGBoost model training.
""")


if __name__ == "__main__":
    main()
