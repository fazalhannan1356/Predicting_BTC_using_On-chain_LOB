# run_phase2.ps1
# ─────────────────────────────────────────────────────────────
# Phase 2 GPU-accelerated training pipeline launcher
# Uses py -3.13 which has torch 2.7.1+cu118 (CUDA-enabled)
# GTX 1050 Ti, 4GB VRAM
#
# Usage:  .\run_phase2.ps1
# ─────────────────────────────────────────────────────────────

$ErrorActionPreference = "Stop"
$PY = "py"
$PY_VER = "-3.13"

Write-Host "`n================================================" -ForegroundColor Cyan
Write-Host "  BTC ENGINE PHASE 2 — GPU TRAINING PIPELINE" -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan

# Verify GPU
Write-Host "`n[0/4] Verifying CUDA GPU..." -ForegroundColor Yellow
& $PY $PY_VER -c "import torch; gpu=torch.cuda.is_available(); print(f'  CUDA: {gpu}  |  GPU: {torch.cuda.get_device_name(0) if gpu else \"NONE\"}')"

# Step 1: Feature preparation
Write-Host "`n[1/4] Feature Engineering & Labeling..." -ForegroundColor Yellow
& $PY $PY_VER models/prepare_features.py --force
if ($LASTEXITCODE -ne 0) { Write-Error "Feature prep failed"; exit 1 }

# Step 2: Engine A — LightGBM short-term (5m, 15m, 1h)
Write-Host "`n[2/4] Training Engine A — LightGBM (5m, 15m, 1h)..." -ForegroundColor Yellow
& $PY $PY_VER models/train_short_term.py --horizons 5 15 60 --trials 30
if ($LASTEXITCODE -ne 0) { Write-Error "Engine A training failed"; exit 1 }

# Step 3: Engine B — GRU+Attention long-term (4h, 24h) on GPU
Write-Host "`n[3/4] Training Engine B — GRU+Attention GPU (4h, 24h)..." -ForegroundColor Yellow
& $PY $PY_VER models/train_long_term.py --horizons 240 1440 --epochs 30 --seq_len 60 --batch 256
if ($LASTEXITCODE -ne 0) { Write-Error "Engine B training failed"; exit 1 }

# Step 4: Evaluation & Backtest
Write-Host "`n[4/4] Out-of-Sample Evaluation & Backtest..." -ForegroundColor Yellow
& $PY $PY_VER models/evaluate_backtest.py --slippage 0.0005 --threshold 0.0002
if ($LASTEXITCODE -ne 0) { Write-Error "Evaluation failed"; exit 1 }

Write-Host "`n================================================" -ForegroundColor Green
Write-Host "  PHASE 2 COMPLETE — All models trained & evaluated" -ForegroundColor Green
Write-Host "  Weights: models/weights/" -ForegroundColor Green
Write-Host "  Results: data/results/" -ForegroundColor Green
Write-Host "================================================`n" -ForegroundColor Green
