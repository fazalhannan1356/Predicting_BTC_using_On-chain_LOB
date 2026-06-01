# -*- coding: utf-8 -*-
"""
api/inference.py
─────────────────
High-performance hybrid inference engine for the BTC multi-horizon engine.

Model backend strategy (latency-optimised)
──────────────────────────────────────────
  Engine A (5m, 15m, 1h):  LightGBM native .txt  → <1 ms per model
  Engine B (4h, 24h):      PyTorch .pt (GRU)      → ~10-15 ms per model
                           (ONNX GRU on CPU ORT is ~500ms — too slow)

  Combined total:  ~25-30 ms for all 5 models simultaneously

Input contract
──────────────
  Engine A: float32 array (1, 48)      — single 1-minute feature row
  Engine B: float32 array (60, 48)     — last 60 minutes of features

Output
──────
  dict[str, float]  — {"5m": log_ret, "15m": ..., "1h": ..., "4h": ..., "24h": ...}
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

ROOT        = Path(__file__).parent.parent
WEIGHTS_DIR = ROOT / "models" / "weights"
FEAT_DIR    = ROOT / "data"  / "features"

# Ensure project root on path for model imports
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# LightGBM .txt registry
_LGBM_FILES: dict[str, str] = {
    "5m":  "5m_lgbm.txt",
    "15m": "15m_lgbm.txt",
    "1h":  "60m_lgbm.txt",
}

# PyTorch .pt registry
_GRU_FILES: dict[str, str] = {
    "4h":  "240m_gru.pt",
    "24h": "1440m_gru.pt",
}

SEQ_LEN = 60


class InferenceEngine:
    """
    Loads Engine A (LightGBM) and Engine B (GRU+Attention) at startup,
    then provides <50ms unified inference across all 5 horizons.
    """

    def __init__(self):
        self._lgbm:         dict[str, object] = {}    # LightGBM Booster objects
        self._gru_models:   dict[str, object] = {}    # PyTorch nn.Module objects
        self._gru_device                       = None  # torch.device
        self._feature_cols: list[str]          = []
        self._n_features:   int                = 48
        self._loaded:       bool               = False
        self._timings:      dict[str, list]    = defaultdict(list)

    # ── Startup ───────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load all models. Called once at FastAPI startup."""
        t0 = time.perf_counter()
        log.info("InferenceEngine: loading models ...")

        # Load feature metadata
        meta_path = FEAT_DIR / "feature_meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            self._feature_cols = meta.get("feature_columns", [])
            self._n_features   = len(self._feature_cols)
        log.info("  Feature columns: %d", self._n_features)

        # ── Engine A: LightGBM native ─────────────────────────────────────────
        try:
            import lightgbm as lgb
            for key, fname in _LGBM_FILES.items():
                path = WEIGHTS_DIR / fname
                if path.exists():
                    self._lgbm[key] = lgb.Booster(model_file=str(path))
                    log.info("  ✓ LGBM [%s] loaded: %s", key, fname)
                else:
                    log.warning("  ✗ LGBM [%s] not found: %s", key, path)
        except ImportError:
            log.error("  lightgbm not installed — Engine A unavailable")

        # ── Engine B: PyTorch GRU ─────────────────────────────────────────────
        try:
            import torch
            self._gru_device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            log.info("  GRU device: %s", self._gru_device)

            from models.train_long_term import (BTCSequenceModel,
                                                _build_feature_groups)

            for key, fname in _GRU_FILES.items():
                path = WEIGHTS_DIR / fname
                if not path.exists():
                    log.warning("  ✗ GRU [%s] not found: %s", key, path)
                    continue
                try:
                    ckpt   = torch.load(path, map_location=self._gru_device,
                                        weights_only=False)
                    cfg    = ckpt["model_config"]
                    fcols  = ckpt["feature_columns"]
                    fg     = _build_feature_groups(fcols)
                    model  = BTCSequenceModel(
                        n_features     = cfg["n_features"],
                        hidden         = cfg["hidden"],
                        n_layers       = cfg["n_layers"],
                        n_heads        = cfg["n_heads"],
                        dropout        = 0.0,
                        horizon_idx    = cfg["horizon_idx"],
                        feature_groups = fg,
                    ).to(self._gru_device)
                    model.load_state_dict(ckpt["model_state_dict"])
                    model.eval()
                    self._gru_models[key] = model
                    log.info("  ✓ GRU [%s] loaded: %s (device=%s)",
                             key, fname, self._gru_device)
                except Exception as exc:
                    log.warning("  ✗ GRU [%s] load failed: %s", key, exc)

        except ImportError:
            log.error("  torch not installed — Engine B unavailable")

        # ── Pre-warm all models (eliminates first-call JIT cost) ──────────────
        self._loaded = True   # set early so _warmup can call predict()
        self._warmup()

        elapsed = (time.perf_counter() - t0) * 1000
        log.info("InferenceEngine ready: %d LGBM + %d GRU  (%.0f ms startup)",
                 len(self._lgbm), len(self._gru_models), elapsed)

    def _warmup(self) -> None:
        """Run a dummy inference to trigger JIT compilation & memory allocation."""
        log.info("  Pre-warming models ...")
        dummy_flat = np.zeros(self._n_features, dtype=np.float32)
        dummy_seq  = np.zeros((SEQ_LEN, self._n_features), dtype=np.float32)
        try:
            t0 = time.perf_counter()
            _ = self.predict(dummy_flat, dummy_seq)
            ms = (time.perf_counter() - t0) * 1000
            log.info("  ✓ Warmup complete in %.1f ms", ms)
        except Exception as exc:
            log.warning("  Warmup failed (non-fatal): %s", exc)

    # ── Core prediction ───────────────────────────────────────────────────────

    def predict(self,
                flat_row:   np.ndarray,
                seq_buffer: Optional[np.ndarray] = None,
                ) -> dict[str, float]:
        """
        Run all 5 models and return predicted log-returns.

        Parameters
        ──────────
        flat_row   : (48,) or (1,48) — current 1-min feature vector
        seq_buffer : (N, 48) — last N minutes; padded/trimmed to 60 internally

        Returns
        ───────
        {"5m": float, "15m": float, "1h": float, "4h": float, "24h": float}
        """
        if not self._loaded:
            raise RuntimeError("Call engine.load() before predict()")

        x_flat = np.asarray(flat_row, dtype=np.float32).reshape(1, self._n_features)
        results: dict[str, float] = {}
        t_all = time.perf_counter()

        # Engine A — LightGBM (< 1ms each)
        for key, booster in self._lgbm.items():
            t0 = time.perf_counter()
            try:
                pred = float(booster.predict(x_flat)[0])
            except Exception as exc:
                log.warning("[%s] LightGBM error: %s", key, exc)
                pred = 0.0
            results[key] = pred
            self._timings[key].append((time.perf_counter() - t0) * 1000)

        # Engine B — GRU PyTorch (~10-15ms each)
        if self._gru_models:
            x_seq = self._build_seq(seq_buffer, x_flat[0])
            for key, model in self._gru_models.items():
                t0 = time.perf_counter()
                try:
                    pred = self._run_gru(model, x_seq)
                except Exception as exc:
                    log.warning("[%s] GRU error: %s", key, exc)
                    pred = 0.0
                results[key] = pred
                self._timings[key].append((time.perf_counter() - t0) * 1000)

        total_ms = (time.perf_counter() - t_all) * 1000
        log.debug("predict() total: %.2f ms | %s",
                  total_ms,
                  {k: f"{v:.4f}" for k, v in results.items()})

        # Ensure all 5 keys present even if a model is missing
        for key in ("5m", "15m", "1h", "4h", "24h"):
            results.setdefault(key, 0.0)

        return results

    def _build_seq(self,
                   seq_buffer: Optional[np.ndarray],
                   latest_row: np.ndarray) -> "torch.Tensor":
        """Build (1, 60, 48) tensor for GRU input."""
        import torch
        if seq_buffer is None or len(seq_buffer) == 0:
            buf = np.zeros((SEQ_LEN, self._n_features), dtype=np.float32)
            buf[-1] = latest_row
        else:
            buf = np.asarray(seq_buffer, dtype=np.float32)
            if buf.ndim == 1:
                buf = buf.reshape(1, -1)
            buf = buf[-SEQ_LEN:]
            if len(buf) < SEQ_LEN:
                pad = np.zeros((SEQ_LEN - len(buf), self._n_features), np.float32)
                buf = np.vstack([pad, buf])
        return torch.from_numpy(buf).unsqueeze(0).to(self._gru_device)  # (1,60,48)

    def _run_gru(self, model, x_seq: "torch.Tensor") -> float:
        """Run GRU model with inference_mode (no grad, fused ops)."""
        import torch
        with torch.inference_mode():
            out = model(x_seq)
        return float(out.cpu().item())

    # ── Health / diagnostics ──────────────────────────────────────────────────

    @property
    def loaded_models(self) -> list[str]:
        return sorted(list(self._lgbm.keys()) + list(self._gru_models.keys()))

    @property
    def is_ready(self) -> bool:
        return self._loaded and bool(self._lgbm or self._gru_models)

    def avg_latency_ms(self, key: str) -> float:
        t = self._timings.get(key, [])
        return round(sum(t) / len(t), 2) if t else 0.0


# Module-level singleton — imported by api/main.py
engine = InferenceEngine()
