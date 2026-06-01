# -*- coding: utf-8 -*-
"""
models/evaluate_backtest.py
────────────────────────────
Phase 2 — Unified Out-of-Sample Evaluation & Backtest

Loads all trained models and runs them on the unseen 10% test set.

Metrics per horizon
───────────────────
  Regression quality:
    • MAE  — mean absolute error of log-return predictions
    • RMSE — root mean squared error

  Directional accuracy:
    • Hit Rate %  — correct sign prediction (long/short)

  Simulated backtest (vectorised):
    • Entry: trade when |predicted_return| > confidence_threshold
    • Side : sign(predicted_return)
    • P&L  : actual_return * side - slippage per trade
    • Metrics: Total Return, Ann. Sharpe, Max Drawdown, Win Rate

Outputs
───────
  Console: formatted table of all metrics
  data/results/eval_results.json   — machine-readable
  data/results/backtest_curves.csv — equity curve per horizon

Usage:
    python models/evaluate_backtest.py [--slippage 0.0005] [--threshold 0.0002]
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf_8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ROOT        = Path(__file__).parent.parent
FEAT_DIR    = ROOT / "data" / "features"
WEIGHTS_DIR = ROOT / "models" / "weights"
RESULTS_DIR = ROOT / "data" / "results"

HORIZONS      = [5, 15, 60, 240, 1440]
SHORT_ENGINE  = [5, 15, 60]
LONG_ENGINE   = [240, 1440]

SLIPPAGE      = 0.0005      # 0.05% round-trip default
CONF_THRESH   = 0.0002      # min |predicted_log_return| to take trade


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_test_features() -> np.ndarray:
    return pd.read_parquet(FEAT_DIR / "X_test.parquet", engine="pyarrow").values

def load_test_target(horizon: int) -> np.ndarray:
    df = pd.read_parquet(FEAT_DIR / f"y_{horizon}m_test.parquet", engine="pyarrow")
    return df.iloc[:, 0].values

def load_feature_cols() -> list[str]:
    with open(FEAT_DIR / "feature_meta.json") as f:
        return json.load(f)["feature_columns"]


# ─────────────────────────────────────────────────────────────────────────────
# Prediction: Engine A (LightGBM)
# ─────────────────────────────────────────────────────────────────────────────

def predict_lgbm(horizon: int, X_test: np.ndarray) -> np.ndarray | None:
    lgb_path = WEIGHTS_DIR / f"{horizon}m_lgbm.txt"
    if not lgb_path.exists():
        log.warning("LightGBM model not found: %s", lgb_path)
        return None
    try:
        import lightgbm as lgb
        model = lgb.Booster(model_file=str(lgb_path))
        preds = model.predict(X_test)
        log.info("LightGBM %dm predict: %d samples", horizon, len(preds))
        return preds
    except Exception as exc:
        log.error("LightGBM inference error [%dm]: %s", horizon, exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Prediction: Engine B (GRU+Attention)
# ─────────────────────────────────────────────────────────────────────────────

def predict_gru(horizon: int, X_test: np.ndarray, seq_len: int = 60) -> np.ndarray | None:
    pt_path = WEIGHTS_DIR / f"{horizon}m_gru.pt"
    if not pt_path.exists():
        log.warning("GRU model not found: %s", pt_path)
        return None
    try:
        import torch
        import torch.nn as nn

        # ── Ensure project root is on sys.path so models package is importable ─
        _root = str(ROOT)
        if _root not in sys.path:
            sys.path.insert(0, _root)

        from models.train_long_term import (BTCSequenceModel,
                                            _build_feature_groups,
                                            BTCSequenceDataset)

        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(pt_path, map_location=DEVICE, weights_only=False)
        cfg        = checkpoint["model_config"]
        feat_cols  = checkpoint["feature_columns"]
        n_features = cfg["n_features"]

        feature_groups = _build_feature_groups(feat_cols)
        model = BTCSequenceModel(
            n_features     = n_features,
            hidden         = cfg["hidden"],
            n_layers       = cfg["n_layers"],
            n_heads        = cfg["n_heads"],
            dropout        = 0.0,           # no dropout at inference
            horizon_idx    = cfg["horizon_idx"],
            feature_groups = feature_groups,
        ).to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        dummy_y = np.zeros(len(X_test))
        ds      = BTCSequenceDataset(X_test, dummy_y, seq_len)
        loader  = torch.utils.data.DataLoader(ds, batch_size=1024, shuffle=False)

        preds = []
        with torch.no_grad():
            for xb, _ in loader:
                p = model(xb.to(DEVICE)).cpu().numpy()
                preds.extend(p)

        log.info("GRU %dm predict: %d samples (device=%s)", horizon, len(preds), DEVICE)
        return np.array(preds)
    except Exception as exc:
        log.error("GRU inference error [%dm]: %s", horizon, exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_regression_metrics(y_true: np.ndarray,
                               y_pred: np.ndarray) -> dict:
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    dir_acc = float(np.mean(np.sign(y_pred) == np.sign(y_true))) * 100
    return {"mae": mae, "rmse": rmse, "dir_acc": dir_acc}


def run_backtest(y_true: np.ndarray,
                 y_pred: np.ndarray,
                 slippage: float = SLIPPAGE,
                 threshold: float = CONF_THRESH,
                 periods_per_year: int = 525_600  # 1-min periods in 365d
                 ) -> dict:
    """
    Vectorised backtest:
      - Trade only when |y_pred| > threshold (confidence filter)
      - Position = sign(y_pred)
      - Realised P&L per bar = position * actual_return - |position| * slippage
      - Periods per year adjusted for horizon (annualisation of Sharpe)
    """
    pos     = np.where(np.abs(y_pred) > threshold, np.sign(y_pred), 0.0)
    pnl     = pos * y_true - np.abs(pos) * slippage

    # Equity curve
    equity = np.cumprod(1 + pnl) - 1          # cumulative return (not log)

    # Only on actual trades
    trade_mask = pos != 0
    n_trades   = int(trade_mask.sum())
    if n_trades == 0:
        return {
            "n_trades": 0, "coverage_pct": 0.0,
            "total_return": 0.0, "sharpe": 0.0,
            "max_drawdown": 0.0, "win_rate": 0.0,
        }

    trade_pnl  = pnl[trade_mask]
    win_rate   = float(np.mean(trade_pnl > 0)) * 100
    total_ret  = float(np.sum(pnl))            # log-return sum ≈ cumulative

    # Sharpe (annualised): use per-bar P&L, not just trade bars
    pnl_std    = float(pnl.std())
    pnl_mean   = float(pnl.mean())
    bars_in_year = periods_per_year
    sharpe     = (pnl_mean / (pnl_std + 1e-12)) * np.sqrt(bars_in_year)

    # Max drawdown on equity curve
    running_max = np.maximum.accumulate(equity + 1)
    drawdown    = (equity + 1) / running_max - 1
    max_dd      = float(drawdown.min())

    coverage    = float(n_trades / len(y_pred)) * 100

    return {
        "n_trades":      n_trades,
        "coverage_pct":  coverage,
        "total_return":  total_ret,
        "sharpe":        sharpe,
        "max_drawdown":  max_dd,
        "win_rate":      win_rate,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(slippage: float = SLIPPAGE,
             threshold: float = CONF_THRESH) -> None:

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_test = load_test_features()
    log.info("Test set: %d rows x %d features", X_test.shape[0], X_test.shape[1])

    all_results = {}
    equity_curves = {}

    for horizon in HORIZONS:
        log.info("--- Evaluating horizon: %dm ---", horizon)
        y_true = load_test_target(horizon)

        # Get predictions from appropriate engine
        if horizon in SHORT_ENGINE:
            y_pred = predict_lgbm(horizon, X_test)
        else:
            y_pred = predict_gru(horizon, X_test)

        if y_pred is None:
            log.warning("No predictions for %dm — skipping.", horizon)
            continue

        # Align lengths (GRU shortens by seq_len)
        n      = min(len(y_true), len(y_pred))
        y_true = y_true[-n:]
        y_pred = y_pred[:n]

        # Metrics
        reg   = compute_regression_metrics(y_true, y_pred)

        # Annualisation factor varies by horizon
        ppy   = {5: 105_120, 15: 35_040, 60: 8_760, 240: 2_190, 1440: 365}
        bt    = run_backtest(y_true, y_pred,
                             slippage=slippage,
                             threshold=threshold,
                             periods_per_year=ppy.get(horizon, 525_600))

        result = {**reg, **bt, "horizon": horizon,
                  "engine": "LightGBM" if horizon in SHORT_ENGINE else "GRU+Attention"}
        all_results[horizon] = result

        # Store equity curve
        pos    = np.where(np.abs(y_pred) > threshold, np.sign(y_pred), 0.0)
        pnl    = pos * y_true - np.abs(pos) * slippage
        equity_curves[f"{horizon}m"] = np.cumsum(pnl).tolist()

        log.info("  MAE=%.8f  RMSE=%.8f  Dir=%.2f%%  Sharpe=%.3f  MaxDD=%.4f",
                 reg["mae"], reg["rmse"], reg["dir_acc"],
                 bt["sharpe"], bt["max_drawdown"])

    # ── Save results ──────────────────────────────────────────────────────────
    with open(RESULTS_DIR / "eval_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Equity curves CSV
    max_len = max(len(v) for v in equity_curves.values()) if equity_curves else 0
    eq_df   = pd.DataFrame({
        k: v + [np.nan] * (max_len - len(v)) for k, v in equity_curves.items()
    })
    eq_df.to_csv(RESULTS_DIR / "backtest_curves.csv", index=False)

    # ── Print table ───────────────────────────────────────────────────────────
    _print_results_table(all_results, slippage, threshold)


def _print_results_table(results: dict, slippage: float, threshold: float) -> None:
    print("\n")
    print("=" * 100)
    print("  BTC MULTI-HORIZON ENGINE — OUT-OF-SAMPLE EVALUATION REPORT")
    print("=" * 100)
    print(f"  Slippage: {slippage*100:.3f}% per side   |   Confidence threshold: {threshold:.4f}")
    print()
    print(f"  {'Horizon':<10} {'Engine':<14} {'MAE':>12} {'RMSE':>12} "
          f"{'Dir Acc%':>10} {'Sharpe':>9} {'MaxDD%':>9} {'WinRate%':>10} {'Trades':>8}")
    print("-" * 100)

    for h in sorted(results.keys()):
        r = results[h]
        print(
            f"  {str(h)+'m':<10} {r['engine']:<14} "
            f"{r['mae']:>12.8f} {r['rmse']:>12.8f} "
            f"{r['dir_acc']:>9.2f}% "
            f"{r['sharpe']:>9.3f} "
            f"{r['max_drawdown']*100:>9.2f}% "
            f"{r['win_rate']:>9.2f}% "
            f"{r['n_trades']:>8,}"
        )

    print("=" * 100)
    print()
    print("  Directional accuracy > 52% is typically the minimum edge threshold.")
    print("  Sharpe > 1.0 is considered tradeable; > 2.0 is excellent.")
    print(f"\n  Results saved -> {RESULTS_DIR}")
    print("=" * 100)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slippage",  type=float, default=0.0005,
                        help="Per-side execution slippage (default 0.05%%)")
    parser.add_argument("--threshold", type=float, default=0.0002,
                        help="Min |predicted return| to trigger trade")
    args = parser.parse_args()

    evaluate(slippage=args.slippage, threshold=args.threshold)
