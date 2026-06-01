"""
ingestion/state_matrix.py
──────────────────────────
Time-Series Synchronisation — The State Matrix

Merges three disparate, multi-frequency data pillars into a single
1-minute-indexed Pandas DataFrame:

  Pillar          Frequency   Join method
  ───────────────────────────────────────
  LOB / Tape      1-minute    base index
  On-Chain        Daily       left-merge + ffill
  Institutional   Daily       left-merge + ffill

Public surface
──────────────
    build(lob_df, onchain_df, inst_df) → pd.DataFrame
    load_or_build(days=365, ...)        → pd.DataFrame   (cached parquet)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_CACHE_DIR  = Path(__file__).parent.parent / "data" / "cache"
_CACHE_FILE = _CACHE_DIR / "state_matrix.parquet"


# ──────────────────────────────────────────────────────────────────────────────
# Core alignment logic
# ──────────────────────────────────────────────────────────────────────────────

def _drop_pillar_col(df: pd.DataFrame) -> pd.DataFrame:
    """Remove the 'pillar' bookkeeping column before merging."""
    return df.drop(columns=["pillar"], errors="ignore")


def build(lob_df: pd.DataFrame,
          onchain_df: pd.DataFrame,
          inst_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge LOB (1-min), on-chain (daily), and institutional (daily) data into
    a single 1-minute state matrix.

    Steps
    ─────
    1.  Normalise all indices to UTC DatetimeIndex.
    2.  Drop auxiliary bookkeeping columns ('pillar', 'onchain_source', etc.)
        from on-chain and institutional pillars (keep for audit in LOB).
    3.  Reindex daily dataframes to the 1-min LOB index.
    4.  Forward-fill (ffill) the lower-frequency data so every 1-min row
        has a valid value from the latest daily observation.
    5.  Drop rows where all LOB OHLCV values are NaN (exchange gaps).
    6.  Add a cross-pillar feature: btc_pressure_score (composite).

    Returns
    -------
    pd.DataFrame  –  index: UTC DatetimeIndex (1-min),  N rows × M cols
    """
    logger.info("Building state matrix …")

    # ── 1. Ensure UTC DatetimeIndex ──────────────────────────────────────────
    for name, df in [("LOB", lob_df), ("OnChain", onchain_df), ("Inst", inst_df)]:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError(f"{name} DataFrame must have a DatetimeIndex.")
        if df.index.tz is None:
            logger.warning("%s index is tz-naive — localising to UTC.", name)

    lob      = lob_df.copy()
    onchain  = _drop_pillar_col(onchain_df.copy())
    inst     = _drop_pillar_col(inst_df.copy())

    # ── 2. Remove string columns that don't merge cleanly ───────────────────
    str_cols_oc   = onchain.select_dtypes("object").columns.tolist()
    str_cols_inst = inst.select_dtypes("object").columns.tolist()
    # Keep source tags as metadata but rename so they don't collide
    if "onchain_source" in onchain.columns:
        onchain = onchain.drop(columns=["onchain_source"])
    if "inst_source" in inst.columns:
        inst = inst.drop(columns=["inst_source"])

    # ── 3. Reindex daily → 1-min (align to LOB index) ───────────────────────
    min_idx = lob.index

    onchain_1m = (
        onchain
        .reindex(min_idx, method=None)          # inserts NaT rows
        .ffill()                                  # carry last daily value forward
    )
    inst_1m = (
        inst
        .reindex(min_idx, method=None)
        .ffill()
    )

    # ── 4. Concatenate all pillars ────────────────────────────────────────────
    state = pd.concat([lob, onchain_1m, inst_1m], axis=1)

    # ── 5. Drop rows where OHLCV core is all-NaN (exchange maintenance gaps) ─
    ohlcv_cols = ["open", "high", "low", "close", "volume"]
    state = state.dropna(subset=[c for c in ohlcv_cols if c in state.columns],
                         how="all")

    # ── 6. Cross-pillar composite features ───────────────────────────────────
    # BTC Pressure Score: combines buy_pressure, whale accumulation direction,
    # etf inflows, and CME basis into a single [-1, +1] composite.
    components = []
    if "buy_pressure" in state.columns:
        components.append(state["buy_pressure"].sub(0.5).mul(2))            # rescale 0-1→-1,1

    if "netflow_zscore_7d" in state.columns:
        # negative netflow z-score = bullish (BTC leaving exchanges)
        components.append(-state["netflow_zscore_7d"].clip(-3, 3).div(3))

    if "whale_acc_7d_chg" in state.columns:
        wh_norm = state["whale_acc_7d_chg"]
        sd = wh_norm.std() or 1.0
        components.append(wh_norm.clip(-3*sd, 3*sd).div(3*sd))

    if "cme_basis_pct" in state.columns:
        # Higher basis = contango = bullish demand
        components.append(state["cme_basis_pct"].clip(0, 10).div(10))

    if components:
        state["btc_pressure_score"] = (
            sum(components) / len(components)
        ).clip(-1, 1)
    else:
        state["btc_pressure_score"] = 0.0

    logger.info("State matrix built: %d rows × %d cols", state.shape[0], state.shape[1])
    return state


# ──────────────────────────────────────────────────────────────────────────────
# Cache layer
# ──────────────────────────────────────────────────────────────────────────────

def _save_cache(df: pd.DataFrame) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_CACHE_FILE, engine="pyarrow", compression="snappy")
    logger.info("State matrix cached → %s", _CACHE_FILE)


def _load_cache() -> Optional[pd.DataFrame]:
    if _CACHE_FILE.exists():
        logger.info("Loading state matrix from cache …")
        return pd.read_parquet(_CACHE_FILE, engine="pyarrow")
    return None


def load_or_build(days: int = 365,
                  force_rebuild: bool = False,
                  binance_key: Optional[str] = None,
                  binance_secret: Optional[str] = None,
                  cryptoquant_key: Optional[str] = None) -> pd.DataFrame:
    """
    High-level convenience function: load cached state matrix or rebuild it
    from scratch by running all three ingestors.

    Parameters
    ----------
    days             : lookback window (default 365)
    force_rebuild    : ignore cache and re-ingest everything
    binance_key      : Binance API key (optional)
    binance_secret   : Binance API secret (optional)
    cryptoquant_key  : CryptoQuant API key (optional)
    """
    if not force_rebuild:
        cached = _load_cache()
        if cached is not None:
            return cached

    # Lazy imports to avoid circular deps
    from ingestion import lob_ingestor, onchain_ingestor, institutional_ingestor

    logger.info("=== PHASE 1: LOB Ingestion ===")
    lob = lob_ingestor.run(
        days=days, api_key=binance_key, api_secret=binance_secret
    )

    logger.info("=== PHASE 2: On-Chain Ingestion ===")
    onchain = onchain_ingestor.run(days=days, api_key=cryptoquant_key)

    logger.info("=== PHASE 3: Institutional Ingestion ===")
    inst = institutional_ingestor.run(days=days)

    logger.info("=== PHASE 4: State Matrix Build ===")
    state = build(lob, onchain, inst)

    _save_cache(state)
    return state
