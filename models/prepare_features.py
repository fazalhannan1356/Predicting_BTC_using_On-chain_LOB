# -*- coding: utf-8 -*-
"""
models/prepare_features.py
───────────────────────────
Phase 2 — Feature Engineering & Dataset Preparation

Pipeline:
  1. Load the 1-min state matrix from Parquet cache.
  2. Drop raw price columns that would cause lookahead bias; keep only
     rate-of-change, structural, and cross-pillar derived features.
  3. Engineer additional alpha features:
       • RSI, MACD, Bollinger Band width   (momentum / mean-reversion)
       • Order-book imbalance proxy         (microstructure)
       • Whale/Netflow acceleration         (on-chain momentum)
  4. Build target arrays (log-return) for each horizon k ∈ {5,15,60,240,1440}.
  5. Drop NaN rows caused by feature rolling windows + target look-ahead.
  6. Sequential 80/10/10 split — NO shuffling to prevent temporal leakage.
  7. Fit StandardScaler on TRAIN only; transform Val + Test.
  8. Persist:
       data/features/X_train.parquet, X_val.parquet, X_test.parquet
       data/features/y_{5,15,60,240,1440}_{train,val,test}.parquet
       data/features/scaler.pkl   (fitted scaler — reused at inference)
       data/features/feature_meta.json  (column list, split indices, horizon map)

Usage:
    python models/prepare_features.py [--force]
    --force  : recompute even if cache already exists
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# ── UTF-8 stdout on Windows ───────────────────────────────────────────────────
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf_8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ROOT        = Path(__file__).parent.parent
CACHE_PATH  = ROOT / "data" / "cache" / "state_matrix.parquet"
FEAT_DIR    = ROOT / "data" / "features"
HORIZONS    = [5, 15, 60, 240, 1440]           # minutes

# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOAD
# ─────────────────────────────────────────────────────────────────────────────

def load_matrix() -> pd.DataFrame:
    log.info("Loading state matrix from %s", CACHE_PATH)
    df = pd.read_parquet(CACHE_PATH, engine="pyarrow")
    df = df.drop(columns=["pillar"], errors="ignore")
    df = df.select_dtypes(include="number")           # strip any residual str cols
    log.info("Loaded: %s", df.shape)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2.  FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period, min_periods=1).mean()
    loss  = (-delta.clip(upper=0)).rolling(period, min_periods=1).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_f  = series.ewm(span=fast,   adjust=False).mean()
    ema_s  = series.ewm(span=slow,   adjust=False).mean()
    macd   = ema_f - ema_s
    sig    = macd.ewm(span=signal, adjust=False).mean()
    return macd - sig          # histogram


def _bollinger_width(series: pd.Series, period: int = 20) -> pd.Series:
    ma  = series.rolling(period, min_periods=1).mean()
    std = series.rolling(period, min_periods=1).std()
    return (std * 2) / ma.replace(0, np.nan)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Engineering alpha features ...")
    c = df["close"]

    # ── Momentum / Mean-Reversion ─────────────────────────────────────────────
    df["rsi_14"]        = _rsi(c, 14)
    df["rsi_7"]         = _rsi(c, 7)
    df["macd_hist"]     = _macd(c)
    df["bb_width"]      = _bollinger_width(c)
    df["bb_pct_b"]      = (c - c.rolling(20).mean()) / (2 * c.rolling(20).std())

    # ── Volatility regime ─────────────────────────────────────────────────────
    log_ret              = np.log(c / c.shift(1))
    df["vol_5m"]         = log_ret.rolling(5,   min_periods=1).std()
    df["vol_30m"]        = log_ret.rolling(30,  min_periods=1).std()
    df["vol_ratio_hr"]   = df["vol_1h"] / df["vol_4h"].replace(0, np.nan)

    # ── Order-book imbalance proxy (microstructure) ────────────────────────────
    # Imbalance = (buy_vol - sell_vol) / total_vol
    total                = (df["net_buy_vol"] + df["net_sell_vol"]).replace(0, np.nan)
    df["ob_imbalance"]   = (df["net_buy_vol"] - df["net_sell_vol"]) / total
    df["ob_imb_ema5"]    = df["ob_imbalance"].ewm(span=5, adjust=False).mean()
    df["ob_imb_ema20"]   = df["ob_imbalance"].ewm(span=20, adjust=False).mean()

    # ── Volume surprise ───────────────────────────────────────────────────────
    df["vol_surprise"]   = df["vol_ratio"] - 1.0          # > 0 = above average

    # ── On-chain momentum (acceleration of netflow z-score) ───────────────────
    df["netflow_accel"]  = df["netflow_zscore_7d"].diff(5)
    df["whale_accel"]    = df["whale_acc_7d_chg"].diff(7)

    # ── Institutional regime ──────────────────────────────────────────────────
    df["basis_slope"]    = df["cme_basis_pct"].diff(7)           # basis trend
    df["etf_momentum"]   = df["etf_flow_7d_sum"].diff(7)          # flow change

    # ── Cross-timeframe return divergence ─────────────────────────────────────
    df["ret_diverge"]    = df["ret_1h"] - df["ret_15m"] * 4       # deviation
    df["ret_accel"]      = df["ret_1m"] - df["ret_5m"] / 5        # 1m vs 5m pace

    # ── Time-of-day features (cyclical encoding) ──────────────────────────────
    hour                 = df.index.hour + df.index.minute / 60
    df["hour_sin"]       = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"]       = np.cos(2 * np.pi * hour / 24)
    dow                  = df.index.dayofweek
    df["dow_sin"]        = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"]        = np.cos(2 * np.pi * dow / 7)

    log.info("Feature engineering complete: %d columns total", df.shape[1])
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3.  FEATURE COLUMN SELECTION
# ─────────────────────────────────────────────────────────────────────────────

# Columns that MUST be excluded from the feature matrix
# (raw prices — model should learn from returns/derived, not absolute levels)
_EXCLUDE = {
    "open", "high", "low", "close", "mid_price", "vwap",
    "vol_ma_20", "net_buy_vol", "net_sell_vol",
    "exchange_reserve_btc",    # highly co-integrated with price
}

def select_features(df: pd.DataFrame) -> list[str]:
    """Return the ordered list of feature columns for the model."""
    feat_cols = [c for c in df.columns if c not in _EXCLUDE]
    log.info("Feature columns selected: %d", len(feat_cols))
    return feat_cols


# ─────────────────────────────────────────────────────────────────────────────
# 4.  TARGET CONSTRUCTION
# ─────────────────────────────────────────────────────────────────────────────

def build_targets(df: pd.DataFrame) -> dict[int, pd.Series]:
    """
    For each horizon k, compute forward log-return:
        y_{t,k} = log( close_{t+k} / close_t )
    Positive = up move, Negative = down move.
    """
    targets = {}
    for k in HORIZONS:
        y = np.log(df["close"].shift(-k) / df["close"])
        y.name = f"target_{k}m"
        targets[k] = y
        log.info("  Target %4dm: %.6f mean, %.6f std", k, y.mean(), y.std())
    return targets


# ─────────────────────────────────────────────────────────────────────────────
# 5.  SPLIT + SCALE
# ─────────────────────────────────────────────────────────────────────────────

def sequential_split(n: int):
    """80 / 10 / 10 sequential split — returns index boundaries."""
    t1 = int(n * 0.80)
    t2 = int(n * 0.90)
    return t1, t2


def prepare(force: bool = False) -> None:
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = FEAT_DIR / "feature_meta.json"

    if not force and meta_path.exists():
        log.info("Feature cache exists — skipping. Use --force to recompute.")
        return

    # ── Load & engineer ───────────────────────────────────────────────────────
    df      = load_matrix()
    df      = engineer_features(df)
    targets = build_targets(df)

    feat_cols = select_features(df)

    # ── Align: drop rows where ANY feature or target is NaN ──────────────────
    # Use the max horizon target to determine valid row range
    max_horizon = max(HORIZONS)
    valid_mask  = df[feat_cols].notna().all(axis=1)
    for k, y in targets.items():
        valid_mask &= y.notna()

    df_feat = df.loc[valid_mask, feat_cols].copy()
    targets_aligned = {k: y.loc[valid_mask] for k, y in targets.items()}

    n = len(df_feat)
    log.info("Valid rows after NaN drop: %d  (%.1f%% of total)", n, 100*n/len(df))

    # ── Sequential split ──────────────────────────────────────────────────────
    t1, t2 = sequential_split(n)
    splits  = {
        "train": (0,  t1),
        "val":   (t1, t2),
        "test":  (t2, n),
    }
    log.info("Split → train=%d | val=%d | test=%d", t1, t2-t1, n-t2)

    # ── Scale: fit ONLY on train ───────────────────────────────────────────────
    X_train_raw = df_feat.iloc[splits["train"][0]:splits["train"][1]]
    scaler      = StandardScaler()
    scaler.fit(X_train_raw)

    def transform_split(name, start, end):
        X_raw = df_feat.iloc[start:end]
        X_sc  = pd.DataFrame(
            scaler.transform(X_raw),
            index=X_raw.index,
            columns=feat_cols,
        )
        return X_sc

    X = {s: transform_split(s, *splits[s]) for s in splits}

    # ── Persist features ───────────────────────────────────────────────────────
    log.info("Saving feature matrices ...")
    for split_name, X_df in X.items():
        path = FEAT_DIR / f"X_{split_name}.parquet"
        X_df.to_parquet(path, engine="pyarrow", compression="snappy")
        log.info("  Saved %s → %s  shape=%s", split_name, path.name, X_df.shape)

    # ── Persist targets ────────────────────────────────────────────────────────
    log.info("Saving target arrays ...")
    for k, y_full in targets_aligned.items():
        for split_name, (start, end) in splits.items():
            y_part = y_full.iloc[start:end]
            path   = FEAT_DIR / f"y_{k}m_{split_name}.parquet"
            y_part.to_frame().to_parquet(path, engine="pyarrow", compression="snappy")
        log.info("  Horizon %4dm targets saved.", k)

    # ── Persist scaler ────────────────────────────────────────────────────────
    scaler_path = FEAT_DIR / "scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.info("Scaler saved → %s", scaler_path)

    # ── Metadata ──────────────────────────────────────────────────────────────
    meta = {
        "feature_columns": feat_cols,
        "n_features":       len(feat_cols),
        "horizons_minutes": HORIZONS,
        "n_total":          n,
        "splits": {s: {"start": splits[s][0], "end": splits[s][1],
                       "n": splits[s][1]-splits[s][0]} for s in splits},
        "index_start": str(df_feat.index[0]),
        "index_end":   str(df_feat.index[-1]),
        "train_end_ts": str(df_feat.index[t1-1]),
        "val_end_ts":   str(df_feat.index[t2-1]),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info("Metadata saved → %s", meta_path)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*72)
    print("  FEATURE PREPARATION COMPLETE")
    print("="*72)
    print(f"  Features          : {len(feat_cols)} columns")
    print(f"  Train rows        : {t1:,}")
    print(f"  Val   rows        : {t2-t1:,}")
    print(f"  Test  rows        : {n-t2:,}")
    print(f"  Horizons          : {HORIZONS}")
    print(f"  Scaler            : StandardScaler (fit on train only)")
    print(f"  Output directory  : {FEAT_DIR}")
    print("="*72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare(force=args.force)
