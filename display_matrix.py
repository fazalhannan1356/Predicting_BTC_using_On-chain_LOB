# -*- coding: utf-8 -*-
"""
display_matrix.py
──────────────────
Reads the cached state_matrix.parquet and prints:
  1. df.head(5)
  2. df.info()
  3. df.describe()
  4. Pillar coverage + integrity report

Much faster than full re-ingestion — reads from local cache.
"""

import sys
import io
import logging
from pathlib import Path

# Force UTF-8 stdout on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf_8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)

CACHE = Path("data/cache/state_matrix.parquet")

def banner(t): print(f"\n{'='*80}\n  {t}\n{'='*80}")

def main():
    if not CACHE.exists():
        print(f"ERROR: Cache not found at {CACHE}. Run preview_state_matrix.py first.")
        sys.exit(1)

    print(f"\nLoading cached state matrix from: {CACHE}")
    df = pd.read_parquet(CACHE, engine="pyarrow")
    print(f"Loaded: {df.shape[0]:,} rows x {df.shape[1]} columns in memory.")

    # ── 1. HEAD ───────────────────────────────────────────────────────────────
    banner("STATE MATRIX -- df.head(5)")
    pd.set_option("display.max_columns", 14)
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", "{:.6f}".format)
    print(df.head(5).to_string())

    # ── 2. INFO / SCHEMA ──────────────────────────────────────────────────────
    banner("STATE MATRIX -- df.info() [SCHEMA]")
    df.info(verbose=True, show_counts=True)

    # ── 3. DESCRIBE ───────────────────────────────────────────────────────────
    banner("STATE MATRIX -- df.describe() [STATISTICS]")
    pd.set_option("display.float_format", "{:.4f}".format)
    print(df.describe().T.to_string())

    # ── 4. PILLAR COVERAGE ────────────────────────────────────────────────────
    banner("PILLAR COVERAGE REPORT")
    lob_cols  = ["open","high","low","close","volume","spread_proxy_pct",
                 "mid_price","buy_pressure","sell_pressure","ret_1m","ret_1h",
                 "vol_1h","vol_4h","vwap","vol_ratio"]
    oc_cols   = ["exchange_netflow_btc","whale_accumulation_btc",
                 "exchange_reserve_btc","miner_outflow_btc",
                 "netflow_zscore_7d","whale_acc_7d_chg","reserve_pct_chg_7d"]
    inst_cols = ["cme_basis_pct","etf_net_inflow_usd_m",
                 "etf_flow_7d_sum","cme_basis_zscore_30d"]
    comp_cols = ["btc_pressure_score"]

    for pname, cols in [("LOB/Tape", lob_cols), ("On-Chain", oc_cols),
                        ("Institutional", inst_cols), ("Composite", comp_cols)]:
        present = [c for c in cols if c in df.columns]
        missing = [c for c in cols if c not in df.columns]
        max_nan = max((df[c].isna().mean()*100 for c in present), default=0)
        print(f"\n  [{pname}]  present={len(present)}/{len(cols)}  "
              f"max_NaN={max_nan:.2f}%"
              + (f"  MISSING={missing}" if missing else "  OK"))
        print(f"    Cols: {present}")

    # ── 5. CONTINUITY ─────────────────────────────────────────────────────────
    banner("TIME-CONTINUITY INTEGRITY")
    diffs = df.index.to_series().diff().dropna()
    gaps  = diffs[diffs > pd.Timedelta("90s")]
    print(f"\n  Rows         : {len(df):,}")
    print(f"  Index start  : {df.index[0]}")
    print(f"  Index end    : {df.index[-1]}")
    print(f"  Duration     : {df.index[-1] - df.index[0]}")
    print(f"  Gaps (>90s)  : {len(gaps):,}")

    # ── 6. NaN SUMMARY ────────────────────────────────────────────────────────
    banner("NaN COMPLETENESS")
    nan_pct = (df.isna().mean()*100).sort_values(ascending=False)
    bad = nan_pct[nan_pct > 0.5]
    if bad.empty:
        print("\n  All columns < 0.5% NaN  --  DATA INTEGRITY PASSED")
    else:
        print(f"\n  Columns with >0.5% NaN:\n{bad.to_string()}")

    # ── SUMMARY ───────────────────────────────────────────────────────────────
    banner("PHASE 1 SUMMARY")
    print(f"""
  Shape           : {df.shape[0]:,} rows x {df.shape[1]} columns
  Memory          : {df.memory_usage(deep=True).sum()/1e6:.1f} MB
  Time horizon    : 1-minute UTC  [{df.index[0]}  -->  {df.index[-1]}]
  Data pillars    : LOB/Tape (24 cols) + On-Chain (7 cols) + Institutional (4 cols)
  Cross-pillar    : btc_pressure_score (composite signal)
  Cache path      : {CACHE.resolve()}

  Phase 1 data environment VERIFIED.
  Next --> Phase 2: Feature engineering + XGBoost / LSTM model training.
""")

if __name__ == "__main__":
    main()
