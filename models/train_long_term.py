# -*- coding: utf-8 -*-
"""
models/train_long_term.py
──────────────────────────
Phase 2 — Engine B: Deep Sequence Network for 4h and 24h horizons

Architecture
────────────
  Multi-Layer GRU with Scaled Dot-Product Self-Attention

  ┌──────────────────────────────────────────────────────────┐
  │  Input: [batch, seq_len, n_features]                     │
  │                                                          │
  │  VariableSelectionNetwork   ←  pillar-aware feature      │
  │     (soft attention over feature groups)                 │
  │         ↓                                                │
  │  GRU Stack  (3 layers, hidden=256, dropout=0.3)          │
  │         ↓                                                │
  │  Multi-Head Self-Attention  (8 heads)                    │
  │     Captures long-range temporal dependencies            │
  │         ↓                                                │
  │  LayerNorm + Residual                                    │
  │         ↓                                                │
  │  FC Head → scalar log-return prediction                  │
  └──────────────────────────────────────────────────────────┘

Variable Selection Logic
────────────────────────
  The VSN learns separate feature-group attention weights:
    • LOB group    — down-weighted for 24h horizon
    • OnChain group— up-weighted for 4h, 24h horizons
    • Institutional— up-weighted for 24h horizon
  This is implemented via learned per-group gating vectors
  that are passed as auxiliary inputs conditioned on horizon.

Device Policy
─────────────
  Uses CUDA if available; falls back to CPU automatically.
  CPU training is ~10-30x slower — consider GPU activation for 24h model.

Usage:
    python models/train_long_term.py [--horizons 240 1440] [--epochs 30]
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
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
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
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

LONG_HORIZONS = [240, 1440]

# ── Device selection & GPU tuning ─────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info("PyTorch device: %s", DEVICE)
if DEVICE.type == "cuda":
    # GTX 1050 Ti: 4 GB VRAM — cap allocation to 85% to leave headroom
    torch.cuda.set_per_process_memory_fraction(0.85)
    # Enable TF32 for faster matmuls on Ampere+ (safe on Pascal too)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark   = True   # auto-tune conv kernels
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
    log.info("GPU: %s  |  VRAM: %.2f GB", gpu_name, vram_gb)
else:
    log.warning(
        "GPU not detected — running on CPU. Training 24h model will be slow. "
        "Ensure NVIDIA drivers are installed and use py -3.13 to run this script."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Feature group definitions (for Variable Selection Network)
# ─────────────────────────────────────────────────────────────────────────────

LOB_FEATURES = [
    "volume", "spread_proxy_pct", "body_size", "upper_wick", "lower_wick",
    "candle_range", "vol_ratio", "buy_pressure", "sell_pressure",
    "ret_1m", "ret_5m", "ret_15m", "ret_1h", "vol_1h", "vol_4h",
    "rsi_14", "rsi_7", "macd_hist", "bb_width", "bb_pct_b",
    "vol_5m", "vol_30m", "vol_ratio_hr", "ob_imbalance", "ob_imb_ema5",
    "ob_imb_ema20", "vol_surprise", "ret_diverge", "ret_accel",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]

ONCHAIN_FEATURES = [
    "exchange_netflow_btc", "whale_accumulation_btc",
    "miner_outflow_btc", "netflow_zscore_7d", "whale_acc_7d_chg",
    "reserve_pct_chg_7d", "netflow_accel", "whale_accel",
]

INST_FEATURES = [
    "cme_basis_pct", "etf_net_inflow_usd_m", "etf_flow_7d_sum",
    "cme_basis_zscore_30d", "btc_pressure_score",
    "basis_slope", "etf_momentum",
]


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class BTCSequenceDataset(Dataset):
    """
    Sliding-window sequence dataset for the GRU model.

    Returns:
        x  : (seq_len, n_features)  float32 tensor
        y  : scalar float32 log-return
    """
    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int = 60):
        self.X       = torch.from_numpy(X.astype(np.float32))
        self.y       = torch.from_numpy(y.astype(np.float32))
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, idx):
        x_seq = self.X[idx : idx + self.seq_len]          # (seq_len, n_feat)
        y_val = self.y[idx + self.seq_len]                 # scalar
        return x_seq, y_val


# ─────────────────────────────────────────────────────────────────────────────
# Model: Variable Selection Network
# ─────────────────────────────────────────────────────────────────────────────

class VariableSelectionNetwork(nn.Module):
    """
    Learns soft feature-group gating weights conditioned on a horizon embedding.
    Produces a convex-combination of features within each group, then
    concatenates the compressed group representations.

    For the 24h horizon the LOB gate is regularised toward 0 during training
    via a group-specific dropout applied during the gating step.
    """
    def __init__(self, feature_groups: dict[str, list[int]], hidden: int,
                 horizon_embed_dim: int = 8):
        super().__init__()
        self.groups   = feature_groups
        # Per-group FC gating (input dim = group size + horizon_embed)
        self.gates    = nn.ModuleDict({
            g: nn.Sequential(
                nn.Linear(len(idxs) + horizon_embed_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, len(idxs)),
            )
            for g, idxs in feature_groups.items()
        })
        self.horizon_emb = nn.Embedding(2, horizon_embed_dim)  # 0=4h, 1=24h

    def forward(self, x: torch.Tensor, horizon_idx: int) -> torch.Tensor:
        """
        x : (batch, seq_len, n_features)
        Returns weighted x: same shape.
        """
        h_emb = self.horizon_emb(
            torch.tensor(horizon_idx, device=x.device)
        ).unsqueeze(0).unsqueeze(0)                         # (1,1,emb_dim)

        weighted_parts = []
        for g, idxs in self.groups.items():
            x_g    = x[:, :, idxs]                         # (B, T, g_size)
            h_rep  = h_emb.expand(x_g.shape[0], x_g.shape[1], -1)
            gate_in = torch.cat([x_g, h_rep], dim=-1)
            weights = torch.softmax(self.gates[g](gate_in), dim=-1)
            weighted_parts.append(x_g * weights)

        return torch.cat(weighted_parts, dim=-1)            # (B, T, n_feat)


# ─────────────────────────────────────────────────────────────────────────────
# Model: Multi-Head Self-Attention
# ─────────────────────────────────────────────────────────────────────────────

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                          batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x)
        return self.norm(x + attn_out)


# ─────────────────────────────────────────────────────────────────────────────
# Model: Main GRU + Attention Architecture
# ─────────────────────────────────────────────────────────────────────────────

class BTCSequenceModel(nn.Module):
    """
    3-layer GRU → Multi-Head Self-Attention → FC head.
    Variable Selection Network (VSN) is applied at the input.
    """
    def __init__(self,
                 n_features:   int,
                 hidden:       int  = 256,
                 n_layers:     int  = 3,
                 n_heads:      int  = 8,
                 dropout:      float = 0.3,
                 horizon_idx:  int  = 0,
                 feature_groups: Optional[dict[str, list[int]]] = None):
        super().__init__()
        self.horizon_idx   = horizon_idx
        self.has_vsn       = feature_groups is not None

        if self.has_vsn:
            self.vsn = VariableSelectionNetwork(
                feature_groups, hidden=64, horizon_embed_dim=8
            )
            vsn_out_dim = n_features        # VSN preserves dim
        else:
            vsn_out_dim = n_features

        self.input_proj = nn.Sequential(
            nn.Linear(vsn_out_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size  = hidden,
            hidden_size = hidden,
            num_layers  = n_layers,
            batch_first = True,
            dropout     = dropout if n_layers > 1 else 0.0,
        )
        self.attn = MultiHeadSelfAttention(hidden, n_heads, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, n_features) → (batch,) predictions"""
        if self.has_vsn:
            x = self.vsn(x, self.horizon_idx)
        x = self.input_proj(x)                  # (B, T, hidden)
        gru_out, _ = self.gru(x)                # (B, T, hidden)
        attn_out   = self.attn(gru_out)         # (B, T, hidden)
        last        = attn_out[:, -1, :]        # take last timestep
        return self.head(last).squeeze(-1)      # (B,)


# ─────────────────────────────────────────────────────────────────────────────
# Training utilities
# ─────────────────────────────────────────────────────────────────────────────

class HuberLoss(nn.Module):
    """Huber loss — less sensitive to extreme return outliers than MSE."""
    def __init__(self, delta: float = 0.001):
        super().__init__()
        self.delta = delta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return nn.functional.huber_loss(pred, target, delta=self.delta)


def _build_feature_groups(feature_cols: list[str]) -> dict[str, list[int]]:
    """Map feature group names → column index lists."""
    col_idx = {c: i for i, c in enumerate(feature_cols)}
    groups  = {}
    for g_name, g_cols in [
        ("lob",   LOB_FEATURES),
        ("chain", ONCHAIN_FEATURES),
        ("inst",  INST_FEATURES),
    ]:
        idxs = [col_idx[c] for c in g_cols if c in col_idx]
        if idxs:
            groups[g_name] = idxs
    # 'other' group: remaining cols not in any group
    covered = {i for idxs in groups.values() for i in idxs}
    other   = [i for i in range(len(feature_cols)) if i not in covered]
    if other:
        groups["other"] = other
    return groups


def _cosine_schedule(optimizer, warmup_steps: int, total_steps: int):
    """Cosine annealing LR schedule with linear warmup."""
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_split(split: str) -> np.ndarray:
    return pd.read_parquet(FEAT_DIR / f"X_{split}.parquet", engine="pyarrow").values

def load_target(horizon: int, split: str) -> np.ndarray:
    df = pd.read_parquet(FEAT_DIR / f"y_{horizon}m_{split}.parquet", engine="pyarrow")
    return df.iloc[:, 0].values


# ─────────────────────────────────────────────────────────────────────────────
# ONNX export
# ─────────────────────────────────────────────────────────────────────────────

def _export_onnx(model: nn.Module, seq_len: int, n_features: int, path: Path) -> bool:
    try:
        model.eval()
        dummy = torch.randn(1, seq_len, n_features, device="cpu")
        model_cpu = model.cpu()
        torch.onnx.export(
            model_cpu, dummy, str(path),
            input_names=["sequence"],
            output_names=["prediction"],
            dynamic_axes={"sequence": {0: "batch_size"}, "prediction": {0: "batch_size"}},
            opset_version=17,
        )
        log.info("    ONNX export -> %s", path.name)
        if DEVICE.type == "cuda":
            model.to(DEVICE)
        return True
    except Exception as exc:
        log.warning("    ONNX export failed: %s", exc)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Train one horizon
# ─────────────────────────────────────────────────────────────────────────────

def train_horizon(horizon: int,
                  epochs:    int  = 30,
                  seq_len:   int  = 60,
                  batch_size:int  = 256,   # 256 fits GTX 1050 Ti 4GB safely
                  lr:        float = 3e-4) -> dict:

    log.info("=" * 64)
    log.info("Training Engine B  |  Horizon: %dm  |  Device: %s", horizon, DEVICE)
    log.info("=" * 64)

    # ── Load metadata for feature list ────────────────────────────────────────
    meta_path  = FEAT_DIR / "feature_meta.json"
    with open(meta_path) as f:
        meta = json.load(f)
    feature_cols = meta["feature_columns"]
    n_features   = len(feature_cols)

    # ── Load data ─────────────────────────────────────────────────────────────
    X_tr = load_split("train")
    X_va = load_split("val")
    y_tr = load_target(horizon, "train")
    y_va = load_target(horizon, "val")

    min_tr = min(len(X_tr), len(y_tr))
    min_va = min(len(X_va), len(y_va))
    X_tr, y_tr = X_tr[:min_tr], y_tr[:min_tr]
    X_va, y_va = X_va[:min_va], y_va[:min_va]

    # ── Datasets / Loaders ────────────────────────────────────────────────────
    train_ds = BTCSequenceDataset(X_tr, y_tr, seq_len)
    val_ds   = BTCSequenceDataset(X_va, y_va, seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=(DEVICE.type=="cuda"),
                              persistent_workers=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size * 2, shuffle=False,
                              num_workers=0, pin_memory=(DEVICE.type=="cuda"),
                              persistent_workers=False)

    log.info("Dataset: train=%d  val=%d  seq_len=%d", len(train_ds), len(val_ds), seq_len)

    # ── Model ─────────────────────────────────────────────────────────────────
    horizon_idx   = 0 if horizon == 240 else 1
    feature_groups = _build_feature_groups(feature_cols)

    model = BTCSequenceModel(
        n_features    = n_features,
        hidden        = 256,
        n_layers      = 3,
        n_heads       = 8,
        dropout       = 0.3,
        horizon_idx   = horizon_idx,
        feature_groups= feature_groups,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("Model parameters: %s", f"{n_params:,}")

    # ── Optimiser + Schedule ──────────────────────────────────────────────────
    optimizer  = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = epochs * len(train_loader)
    warmup      = total_steps // 10
    scheduler   = _cosine_schedule(optimizer, warmup, total_steps)
    criterion   = HuberLoss(delta=0.001)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_mae  = float("inf")
    best_state    = None
    patience_ctr  = 0
    patience_max  = 8          # early-stop patience (epochs)
    history       = []

    t_start = time.time()

    for epoch in range(1, epochs + 1):
        # -- Train --
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(train_ds)

        # -- Validate --
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                p  = model(xb).cpu().numpy()
                all_preds.extend(p)
                all_true.extend(yb.numpy())

        val_mae  = mean_absolute_error(all_true, all_preds)
        val_rmse = float(np.sqrt(mean_squared_error(all_true, all_preds)))
        val_dir  = float(np.mean(np.sign(all_preds) == np.sign(all_true))) * 100

        history.append({"epoch": epoch, "train_loss": tr_loss,
                        "val_mae": val_mae, "val_dir": val_dir})

        log.info("Epoch %3d/%d | train_loss=%.8f | val_mae=%.8f | val_dir=%.2f%%",
                 epoch, epochs, tr_loss, val_mae, val_dir)

        # -- Early stopping --
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience_max:
                log.info("Early stopping at epoch %d.", epoch)
                break

    elapsed = time.time() - t_start
    log.info("Training time: %.1f s", elapsed)

    # ── Restore best weights ──────────────────────────────────────────────────
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    # ── Final val metrics ─────────────────────────────────────────────────────
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            p = model(xb.to(DEVICE)).cpu().numpy()
            all_preds.extend(p); all_true.extend(yb.numpy())

    final_mae  = mean_absolute_error(all_true, all_preds)
    final_rmse = float(np.sqrt(mean_squared_error(all_true, all_preds)))
    final_dir  = float(np.mean(np.sign(all_preds) == np.sign(all_true))) * 100
    log.info("BEST val_mae=%.8f  rmse=%.8f  dir=%.2f%%", final_mae, final_rmse, final_dir)

    # ── Save artefacts ────────────────────────────────────────────────────────
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    pt_path = WEIGHTS_DIR / f"{horizon}m_gru.pt"
    torch.save({
        "model_state_dict": best_state,
        "model_config": {
            "n_features": n_features, "hidden": 256, "n_layers": 3,
            "n_heads": 8, "dropout": 0.3, "horizon_idx": horizon_idx,
        },
        "feature_columns": feature_cols,
    }, pt_path)
    log.info("Saved PyTorch model -> %s", pt_path.name)

    onnx_path = WEIGHTS_DIR / f"{horizon}m_gru.onnx"
    onnx_ok   = _export_onnx(model, seq_len, n_features, onnx_path)

    meta_out = {
        "horizon_minutes": horizon,
        "engine":          "GRU+Attention",
        "n_features":      n_features,
        "seq_len":         seq_len,
        "hidden":          256,
        "n_layers":        3,
        "n_heads":         8,
        "val_mae":         final_mae,
        "val_rmse":        final_rmse,
        "val_dir_acc":     final_dir,
        "best_epoch":      epochs - patience_ctr,
        "onnx_exported":   onnx_ok,
        "model_path":      str(pt_path),
        "onnx_path":       str(onnx_path) if onnx_ok else None,
        "training_time_s": elapsed,
        "device":          str(DEVICE),
    }
    with open(WEIGHTS_DIR / f"{horizon}m_gru_meta.json", "w") as f:
        json.dump(meta_out, f, indent=2)

    return meta_out


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizons", nargs="+", type=int, default=LONG_HORIZONS)
    parser.add_argument("--epochs",   type=int,  default=30)
    parser.add_argument("--seq_len",  type=int,  default=60,
                        help="Lookback window in minutes")
    parser.add_argument("--batch",    type=int,  default=512)
    args = parser.parse_args()

    results = {}
    for h in args.horizons:
        results[h] = train_horizon(h, epochs=args.epochs,
                                   seq_len=args.seq_len,
                                   batch_size=args.batch)

    print("\n" + "="*72)
    print("  ENGINE B -- TRAINING COMPLETE")
    print("="*72)
    print(f"  {'Horizon':<10} {'Val MAE':>12} {'Val RMSE':>12} {'Dir Acc%':>10} {'ONNX':>6}")
    print("-"*72)
    for h, m in results.items():
        print(f"  {str(h)+'m':<10} {m['val_mae']:>12.8f} {m['val_rmse']:>12.8f}"
              f"  {m['val_dir_acc']:>9.2f}  {'YES' if m['onnx_exported'] else 'NO':>4}")
    print("="*72)


if __name__ == "__main__":
    main()
