# -*- coding: utf-8 -*-
"""
models/train_short_term.py
───────────────────────────
Phase 2 — Engine A: Short-Term LightGBM Regressor (5m, 15m, 1h)

Architecture
────────────
  • LightGBM Gradient Boosted Trees — optimal for tabular financial data:
      - Histogram-based splits (fast on CPU)
      - DART (Dropout Additive Regression Trees) sampler for regularization
      - L1 + L2 regularization to suppress overfit
  • Optuna Bayesian hyper-parameter search (30 trials per horizon)
  • Early stopping against Val MAE (50 rounds patience)
  • Feature importance logged per model
  • Saved artefacts:
      models/weights/{horizon}_lgbm.txt       (native LightGBM model)
      models/weights/{horizon}_lgbm.onnx      (ONNX export)
      models/weights/{horizon}_lgbm_meta.json (feature list, params, metrics)

Usage:
    python models/train_short_term.py [--horizons 5 15 60] [--trials 30]
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore")

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf_8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from sklearn.metrics import mean_absolute_error, mean_squared_error

optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ROOT        = Path(__file__).parent.parent
FEAT_DIR    = ROOT / "data" / "features"
WEIGHTS_DIR = ROOT / "models" / "weights"

SHORT_HORIZONS = [5, 15, 60]


# ─────────────────────────────────────────────────────────────────────────────
# Data loading helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_split(split: str) -> pd.DataFrame:
    path = FEAT_DIR / f"X_{split}.parquet"
    return pd.read_parquet(path, engine="pyarrow")


def load_target(horizon: int, split: str) -> pd.Series:
    path = FEAT_DIR / f"y_{horizon}m_{split}.parquet"
    df   = pd.read_parquet(path, engine="pyarrow")
    return df.iloc[:, 0]


# ─────────────────────────────────────────────────────────────────────────────
# Optuna objective
# ─────────────────────────────────────────────────────────────────────────────

def _objective(trial: optuna.Trial,
               X_tr: np.ndarray, y_tr: np.ndarray,
               X_va: np.ndarray, y_va: np.ndarray) -> float:
    """Minimise Val MAE — uses a sampled subset for fast trial evaluation."""

    params = {
        "objective":        "regression_l1",      # MAE loss — robust to fat-tail returns
        "metric":           "mae",
        "boosting":         "gbdt",               # gbdt only for search speed
        "n_estimators":     trial.suggest_int("n_estimators", 200, 800),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "num_leaves":       trial.suggest_int("num_leaves", 31, 255),
        "max_depth":        trial.suggest_int("max_depth", 4, 10),
        "min_child_samples":trial.suggest_int("min_child_samples", 30, 300),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq":   1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        "verbose":          -1,
        "n_jobs":           -1,
        "random_state":     42,
    }

    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=30, verbose=False),
            lgb.log_evaluation(period=-1),
        ],
    )
    preds  = model.predict(X_va)
    return float(mean_absolute_error(y_va, preds))


# ─────────────────────────────────────────────────────────────────────────────
# ONNX export
# ─────────────────────────────────────────────────────────────────────────────

def _export_onnx(model: lgb.LGBMRegressor,
                 n_features: int,
                 path: Path) -> bool:
    """Export LightGBM -> ONNX via native LightGBM ONNX export."""
    try:
        # Use LightGBM's native ONNX converter via the booster object
        booster = model.booster_
        booster.save_model(str(path.with_suffix('.onnx_tmp.txt')))

        # Try native LightGBM ONNX if available (lgb >= 4.0)
        try:
            onnx_model = booster.dump_model()
            # Fallback: use skl2onnx with explicit registration
            from skl2onnx import convert_sklearn, update_registered_converter
            from skl2onnx.common.data_types import FloatTensorType
            from onnxmltools.convert.lightgbm.operator_converters.LightGbm import (
                convert_lightgbm
            )
            raise ImportError("use direct path")  # skip to except
        except Exception:
            pass

        # Direct path: use onnxmltools (most reliable for LightGBM)
        try:
            import onnxmltools
            from onnxmltools.convert import convert_lightgbm as lgb2onnx
            from onnxmltools.convert.common.data_types import FloatTensorType as FTT
            initial_types  = [("float_input", FTT([None, n_features]))]
            onnx_model     = lgb2onnx(model, initial_types=initial_types,
                                      target_opset=15)
            with open(path, "wb") as f:
                f.write(onnx_model.SerializeToString())
            log.info("    ONNX export (onnxmltools) -> %s", path.name)
            return True
        except ImportError:
            pass

        # Second fallback: save as native LightGBM .txt and note in meta
        booster.save_model(str(path.with_suffix('.txt')))
        log.info("    ONNX skipped — saved native LightGBM text model: %s",
                 path.with_suffix('.txt').name)
        # Clean up temp file
        tmp = path.with_suffix('.onnx_tmp.txt')
        if tmp.exists(): tmp.unlink()
        return False
    except Exception as exc:
        log.warning("    ONNX export failed: %s", exc)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Feature importance table
# ─────────────────────────────────────────────────────────────────────────────

def _feature_importance_table(model: lgb.LGBMRegressor,
                               feature_names: list[str],
                               top_n: int = 20) -> str:
    imp  = model.feature_importances_
    idx  = np.argsort(imp)[::-1][:top_n]
    rows = [f"  {feature_names[i]:<35s}  {imp[i]:>8.0f}" for i in idx]
    return "\n".join(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Train one horizon
# ─────────────────────────────────────────────────────────────────────────────

def train_horizon(horizon: int, n_trials: int = 30) -> dict:
    log.info("=" * 64)
    log.info("Training Engine A  |  Horizon: %dm", horizon)
    log.info("=" * 64)

    X_train = load_split("train")
    X_val   = load_split("val")
    y_train = load_target(horizon, "train")
    y_val   = load_target(horizon, "val")

    feature_cols = X_train.columns.tolist()
    n_features   = len(feature_cols)

    # ── Align lengths ─────────────────────────────────────────────────────────
    min_tr = min(len(X_train), len(y_train))
    min_va = min(len(X_val),   len(y_val))
    X_tr, y_tr = X_train.values[:min_tr], y_train.values[:min_tr]
    X_va, y_va = X_val.values[:min_va],   y_val.values[:min_va]

    log.info("Data shapes  train=(%d, %d)  val=(%d, %d)",
             X_tr.shape[0], X_tr.shape[1], X_va.shape[0], X_va.shape[1])

    # ── Sample subset for Optuna (40K train / 10K val — fast trials) ──────────
    SAMPLE_N = 40_000
    rng      = np.random.default_rng(42)
    tr_idx   = rng.choice(len(X_tr), min(SAMPLE_N, len(X_tr)), replace=False)
    va_idx   = rng.choice(len(X_va), min(10_000,   len(X_va)), replace=False)
    X_tr_s, y_tr_s = X_tr[tr_idx], y_tr[tr_idx]
    X_va_s, y_va_s = X_va[va_idx], y_va[va_idx]
    log.info("Optuna sample: train=%d  val=%d", len(X_tr_s), len(X_va_s))

    # ── Optuna hyper-parameter search ─────────────────────────────────────────
    log.info("Running Optuna search (%d trials, sample=40K) ...", n_trials)
    t0    = time.time()
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(
        lambda trial: _objective(trial, X_tr_s, y_tr_s, X_va_s, y_va_s),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    best_params = study.best_params
    log.info("Best val MAE: %.8f  (%.1f s)", study.best_value, time.time()-t0)

    # ── Final retrain with best params on FULL training data ──────────────────
    best_params.update({
        "objective":      "regression_l1",
        "metric":         "mae",
        "boosting":       "gbdt",          # gbdt for final; stable & fast
        "subsample_freq": 1,
        "verbose":        -1,
        "n_jobs":         -1,
        "random_state":   42,
        "n_estimators":   min(best_params.get("n_estimators", 500) * 2, 2000),
    })
    log.info("Retraining on full %d-row dataset with best params ...", len(X_tr))
    final_model = lgb.LGBMRegressor(**best_params)
    final_model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=80, verbose=False),
            lgb.log_evaluation(period=-1),
        ],
    )

    # ── Val metrics ───────────────────────────────────────────────────────────
    val_preds = final_model.predict(X_va)
    val_mae   = mean_absolute_error(y_va, val_preds)
    val_rmse  = float(np.sqrt(mean_squared_error(y_va, val_preds)))
    val_dir   = float(np.mean(np.sign(val_preds) == np.sign(y_va))) * 100

    log.info("Val MAE=%.8f  RMSE=%.8f  Dir=%.2f%%", val_mae, val_rmse, val_dir)

    # ── Feature importance ────────────────────────────────────────────────────
    fi_table = _feature_importance_table(final_model, feature_cols)
    log.info("Top 20 features (by split gain):\n%s", fi_table)

    # ── Save artefacts ────────────────────────────────────────────────────────
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    # Native LightGBM text model
    lgb_path = WEIGHTS_DIR / f"{horizon}m_lgbm.txt"
    final_model.booster_.save_model(str(lgb_path))
    log.info("Saved LightGBM model -> %s", lgb_path.name)

    # ONNX export
    onnx_path   = WEIGHTS_DIR / f"{horizon}m_lgbm.onnx"
    onnx_ok     = _export_onnx(final_model, n_features, onnx_path)

    # Metadata JSON
    meta = {
        "horizon_minutes":  horizon,
        "engine":           "LightGBM",
        "best_params":      best_params,
        "n_features":       n_features,
        "feature_columns":  feature_cols,
        "val_mae":          val_mae,
        "val_rmse":         val_rmse,
        "val_dir_acc":      val_dir,
        "optuna_trials":    n_trials,
        "best_optuna_mae":  study.best_value,
        "onnx_exported":    onnx_ok,
        "model_path":       str(lgb_path),
        "onnx_path":        str(onnx_path) if onnx_ok else None,
    }
    meta_path = WEIGHTS_DIR / f"{horizon}m_lgbm_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return meta


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizons", nargs="+", type=int, default=SHORT_HORIZONS)
    parser.add_argument("--trials",   type=int,  default=30,
                        help="Optuna trials per horizon")
    args = parser.parse_args()

    results = {}
    for h in args.horizons:
        results[h] = train_horizon(h, n_trials=args.trials)

    print("\n" + "="*72)
    print("  ENGINE A — TRAINING COMPLETE")
    print("="*72)
    print(f"  {'Horizon':<10} {'Val MAE':>12} {'Val RMSE':>12} {'Dir Acc%':>10} {'ONNX':>6}")
    print("-"*72)
    for h, m in results.items():
        print(f"  {str(h)+'m':<10} {m['val_mae']:>12.8f} {m['val_rmse']:>12.8f}"
              f"  {m['val_dir_acc']:>9.2f}  {'YES' if m['onnx_exported'] else 'NO':>4}")
    print("="*72)
    print(f"  Weights directory: {WEIGHTS_DIR}")


if __name__ == "__main__":
    main()
