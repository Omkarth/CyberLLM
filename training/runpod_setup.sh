#!/bin/bash
# ============================================================================
# CyberLLM — RunPod Training Setup Script
#
# Run this on your RunPod instance after uploading the project.
#
# Setup:
#   1. Create a RunPod GPU pod (A100 80GB recommended)
#   2. Use template: RunPod PyTorch 2.x
#   3. Attach a network volume (50+ GB) at /workspace/volume
#   4. Upload your project: rsync -avz cyberllm/ runpod:/workspace/cyberllm/
#   5. Upload your data shards: rsync -avz data/processed/shards/ runpod:/workspace/cyberllm/data/processed/shards/
#   6. SSH in and run: bash training/runpod_setup.sh
#
# Or use runpodctl:
#   runpodctl create pod --name cyberllm --gpu "NVIDIA A100 80GB" \
#     --template "runpod/pytorch:2.2.0-py3.11-cuda12.1.1-devel" \
#     --volume 50
# ============================================================================

set -e

echo "╔════════════════════════════════════════════════════════════╗"
echo "║        CyberLLM — RunPod Setup                           ║"
echo "╚════════════════════════════════════════════════════════════╝"

cd /workspace/cyberllm

# ── Install dependencies ──
echo ""
echo "━━━ Installing Python packages ━━━"
pip install -q torch torchvision torchaudio
pip install -q transformers datasets accelerate wandb sentencepiece
pip install -q einops pyyaml numpy

# Flash Attention (huge speedup on A100)
echo ""
echo "━━━ Installing Flash Attention ━━━"
pip install -q flash-attn --no-build-isolation 2>/dev/null || echo "⚠️ Flash Attention install failed (will use PyTorch SDPA instead)"

# ── Verify GPU ──
echo ""
echo "━━━ GPU Check ━━━"
python -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA: {torch.version.cuda}')
print(f'  GPU: {torch.cuda.get_device_name()}')
print(f'  Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
print(f'  BF16: {torch.cuda.is_bf16_supported()}')
print(f'  Flash Attn: ', end='')
try:
    import flash_attn
    print(f'{flash_attn.__version__}')
except:
    print('not installed (using SDPA)')
"

# ── Verify data ──
echo ""
echo "━━━ Data Check ━━━"
python -c "
from pathlib import Path
shards = list(Path('data/processed/shards').glob('shard_*.npy'))
if shards:
    import json, numpy as np
    meta = json.load(open('data/processed/shards/metadata.json'))
    print(f'  Shards: {len(shards)}')
    print(f'  Tokens: {meta[\"total_tokens\"]:,}')
    print(f'  ✅ Data ready')
else:
    print('  ❌ No shards found! Upload data first:')
    print('     rsync -avz data/processed/shards/ runpod:/workspace/cyberllm/data/processed/shards/')
    exit(1)
"

# ── Verify model ──
echo ""
echo "━━━ Model Check ━━━"
python -c "
from model.config import ModelConfig
cfg = ModelConfig.from_yaml('configs/model_125m.yaml')
p = cfg.estimate_params()
print(f'  Model: {cfg.name}')
print(f'  Params: {p[\"total\"]:,} ({p[\"total_millions\"]:.1f}M)')
print(f'  ✅ Config valid')
"

# ── W&B login ──
echo ""
echo "━━━ Weights & Biases ━━━"
if [ -z "$WANDB_API_KEY" ]; then
    echo "  Set your W&B key: export WANDB_API_KEY=your_key"
    echo "  Or run: wandb login"
    echo "  (Training will work without it, just no logging)"
else
    echo "  ✅ WANDB_API_KEY is set"
fi

echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║  Setup complete! Start training with:                     ║"
echo "║                                                           ║"
echo "║  # Quick test first (30 steps, ~1 minute):                ║"
echo "║  python training/pretrain.py --test-local                 ║"
echo "║                                                           ║"
echo "║  # Full training:                                         ║"
echo "║  python training/pretrain.py \                             ║"
echo "║    --config configs/model_125m.yaml \                      ║"
echo "║    --checkpoint-dir /workspace/volume/checkpoints          ║"
echo "║                                                           ║"
echo "║  # With custom token count (for your data size):          ║"
echo "║  python training/pretrain.py \                             ║"
echo "║    --config configs/model_125m.yaml \                      ║"
echo "║    --total-tokens 2000000000 \                             ║"
echo "║    --checkpoint-dir /workspace/volume/checkpoints          ║"
echo "║                                                           ║"
echo "║  TIP: Save checkpoints to /workspace/volume/ so they      ║"
echo "║  survive pod restarts (network volume persists).           ║"
echo "╚════════════════════════════════════════════════════════════╝"
