# -*- coding: utf-8 -*-
"""
api/risk.py
────────────
Signal threshold system — converts raw log-return predictions into
actionable directional signals and confidence tiers.

Design
──────
  1. Convert predicted log-return → expected percentage move
  2. Apply a fee-aware threshold to filter noise
  3. Assign confidence tier based on magnitude relative to threshold
  4. Derive a composite signal from all 5 horizons

Threshold logic (fixes the negative Sharpe from the backtest)
─────────────────────────────────────────────────────────────
  If |expected_pct| < NEUTRAL_THRESHOLD_PCT  →  NEUTRAL  (skip trade)
  If |expected_pct| < MEDIUM_THRESHOLD_PCT   →  LOW confidence
  If |expected_pct| < HIGH_THRESHOLD_PCT     →  MEDIUM confidence
  Else                                       →  HIGH confidence

Default thresholds (tunable via environment variables):
  NEUTRAL  = 0.15%  (covers 0.10% round-trip fee + 0.05% buffer)
  MEDIUM   = 0.30%
  HIGH     = 0.60%

Composite signal logic
──────────────────────
  Score each horizon signal: LONG=+1, SHORT=-1, NEUTRAL=0
  Weight short-term signals lower for the composite:
    weights = {5m: 0.10, 15m: 0.15, 1h: 0.25, 4h: 0.25, 24h: 0.25}
  Weighted score → label:
    > +0.35  → STRONG_LONG
    > +0.10  → LONG
    < -0.35  → STRONG_SHORT
    < -0.10  → SHORT
    else     → NEUTRAL
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

# ── Configurable thresholds (override via env vars) ───────────────────────────
NEUTRAL_THRESHOLD_PCT: float = float(os.getenv("SIGNAL_NEUTRAL_PCT",  "0.15"))
MEDIUM_THRESHOLD_PCT:  float = float(os.getenv("SIGNAL_MEDIUM_PCT",   "0.30"))
HIGH_THRESHOLD_PCT:    float = float(os.getenv("SIGNAL_HIGH_PCT",     "0.60"))

# Composite signal horizon weights (must sum to 1.0)
_HORIZON_WEIGHTS: dict[str, float] = {
    "5m":  0.10,
    "15m": 0.15,
    "1h":  0.25,
    "4h":  0.25,
    "24h": 0.25,
}

import pickle
import math
from pathlib import Path

ROOT = Path(__file__).parent.parent
SCALER_PATH = ROOT / "data" / "features" / "scaler.pkl"

_scaler = None
_vol_mean = 0.0
_vol_scale = 1.0
_scaler_loaded = False

def _load_scaler():
    global _scaler, _vol_mean, _vol_scale, _scaler_loaded
    if _scaler_loaded:
        return
    if SCALER_PATH.exists():
        try:
            with open(SCALER_PATH, "rb") as f:
                _scaler = pickle.load(f)
            if hasattr(_scaler, "feature_names_in_"):
                names = list(_scaler.feature_names_in_)
                if "vol_1h" in names:
                    idx = names.index("vol_1h")
                    _vol_mean = float(_scaler.mean_[idx])
                    _vol_scale = float(_scaler.scale_[idx])
                    _scaler_loaded = True
        except Exception:
            pass

Direction   = Literal["LONG", "SHORT", "NEUTRAL"]
Confidence  = Literal["HIGH", "MEDIUM", "LOW", "NONE"]
Composite   = Literal["STRONG_LONG", "LONG", "NEUTRAL", "SHORT", "STRONG_SHORT"]


@dataclass
class HorizonSignal:
    horizon:             str
    predicted_log_ret:   float
    expected_return_pct: float
    direction:           Direction
    confidence:          Confidence


@dataclass
class SignalPayload:
    horizon_signals:   dict[str, HorizonSignal]
    composite_signal:  Composite
    composite_score:   float   # raw weighted score, useful for downstream ranking


# ── Core risk filter ─────────────────────────────────────────────────────────

def _log_ret_to_pct(log_ret: float) -> float:
    """Convert log return to percentage: (e^r - 1) * 100"""
    return (math.expm1(log_ret)) * 100.0


def _classify(predicted_log_ret: float, raw_vol_1h: float) -> tuple[Direction, Confidence]:
    """Apply threshold rules and return (direction, confidence)."""
    abs_pred = abs(predicted_log_ret)
    threshold = max(1.5 * raw_vol_1h, 0.0015)

    if abs_pred <= threshold:
        return "NEUTRAL", "NONE"

    direction: Direction = "LONG" if predicted_log_ret > 0 else "SHORT"

    expected_pct = _log_ret_to_pct(predicted_log_ret)
    abs_pct = abs(expected_pct)

    if abs_pct < MEDIUM_THRESHOLD_PCT:
        confidence: Confidence = "LOW"
    elif abs_pct < HIGH_THRESHOLD_PCT:
        confidence = "MEDIUM"
    else:
        confidence = "HIGH"

    return direction, confidence


def _composite(signals: dict[str, HorizonSignal]) -> tuple[Composite, float]:
    """Compute weighted composite score across all 5 horizons."""
    score = 0.0
    for key, sig in signals.items():
        w = _HORIZON_WEIGHTS.get(key, 0.0)
        if sig.direction == "LONG":
            score += w
        elif sig.direction == "SHORT":
            score -= w

    if score > 0.35:
        label: Composite = "STRONG_LONG"
    elif score > 0.10:
        label = "LONG"
    elif score < -0.35:
        label = "STRONG_SHORT"
    elif score < -0.10:
        label = "SHORT"
    else:
        label = "NEUTRAL"

    return label, round(score, 4)


# ── Public API ────────────────────────────────────────────────────────────────

def get_raw_vol_1h(state: dict | None) -> float:
    """Unscale vol_1h to raw log-return units using feature scaler."""
    _load_scaler()
    vol_1h_scaled = 0.0
    if state:
        vol_1h_scaled = float(state.get("vol_1h", 0.0))

    if _scaler_loaded:
        raw_vol_1h = vol_1h_scaled * _vol_scale + _vol_mean
    else:
        raw_vol_1h = vol_1h_scaled if vol_1h_scaled > 0.0 else 0.001

    return max(raw_vol_1h, 1e-6)


def apply_risk_filter(raw_predictions: dict[str, float], state: dict | None = None) -> SignalPayload:
    """
    Convert raw log-return predictions from InferenceEngine.predict()
    into a fully-classified SignalPayload.

    Parameters
    ──────────
    raw_predictions : {"5m": log_ret, "15m": log_ret, ...}
    state           : dict containing feature matrix values (for vol_1h)
    """
    raw_vol_1h = get_raw_vol_1h(state)

    horizon_signals: dict[str, HorizonSignal] = {}

    for key, log_ret in raw_predictions.items():
        direction, confidence = _classify(log_ret, raw_vol_1h)
        pct          = _log_ret_to_pct(log_ret)
        horizon_signals[key] = HorizonSignal(
            horizon             = key,
            predicted_log_ret   = log_ret,
            expected_return_pct = round(pct, 4),
            direction           = direction,
            confidence          = confidence,
        )

    composite_label, composite_score = _composite(horizon_signals)

    return SignalPayload(
        horizon_signals  = horizon_signals,
        composite_signal = composite_label,
        composite_score  = composite_score,
    )

