#!/bin/bash
# ============================================================================
# CyberLLM 350M Training Script v2 — Enhanced Data Pipeline
# ============================================================================
#
# All-in-one RunPod script. Downloads ALL security data, cleans, tokenizes,
# pretrains 350M model, and runs SFT.
#
# Usage:
#   bash training/train_350m.sh              # Full pipeline
#   bash training/train_350m.sh --data-only  # Only download + process data
#   bash training/train_350m.sh --train-only # Skip data, straight to training
#
# RunPod setup:
#   GPU:    A40 48GB (spot ~$0.20/hr) or A100 SXM 80GB
#   Disk:   100GB+ (Primus-FineWeb is large)
#   Volume: Mount network volume at /workspace/network_volume
#
# Estimated time:
#   Data download:  2-4 hours
#   Pretraining:    ~50 hours on A40
#   SFT:            ~2 hours
# ============================================================================

set -e

# ─── Configuration ─────────────────────────────────────────────────────────

PROJECT_DIR="${PROJECT_DIR:-/workspace/cyberllm}"
LOG_DIR="$PROJECT_DIR/logs"

DATA_ONLY=false
TRAIN_ONLY=false
for arg in "$@"; do
    case $arg in
        --data-only)  DATA_ONLY=true ;;
        --train-only) TRAIN_ONLY=true ;;
    esac
done

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(timestamp)] $1" | tee -a "$LOG_DIR/train_350m.log"; }

# ─── Step 0: Environment Setup ────────────────────────────────────────────

echo ""
echo "============================================"
echo "  CyberLLM 350M Training Pipeline v2"
echo "============================================"
echo ""

# Check GPU
if nvidia-smi &>/dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    echo "✅ GPU: $GPU_NAME ($GPU_MEM MiB)"
else
    echo "❌ No GPU detected!"
    exit 1
fi

mkdir -p "$PROJECT_DIR" "$LOG_DIR"
cd "$PROJECT_DIR"

log "Setting up environment..."

# System deps
apt-get update -qq && apt-get install -y -qq wget git p7zip-full > /dev/null 2>&1
log "✅ System deps installed"

# Python deps
pip install -q --break-system-packages \
    torch datasets transformers tiktoken pdfplumber tqdm wandb pyyaml numpy

log "✅ Python deps installed"

# ─── Step 1-4: Data Pipeline ──────────────────────────────────────────────

if [ "$TRAIN_ONLY" = false ]; then
    log "═══ PHASE 1: Download Security Data ═══"
    log "Sources: Primus-FineWeb, Primus-Seed, StackExchange, ArXiv, GitHub, NIST, CWE"

    python data/pipeline/05_security_data_v2.py --all 2>&1 | tee -a "$LOG_DIR/data_download.log"

    log "✅ Security data download complete"

    # ── Download more FineWeb-Edu if needed ──
    FINEWEB_FILE="data/raw/fineweb/fineweb_edu.txt"
    FINEWEB_SIZE=$(stat -c%s "$FINEWEB_FILE" 2>/dev/null || echo 0)

    # If existing FineWeb is < 4GB, supplement it
    if [ "$FINEWEB_SIZE" -lt 4000000000 ]; then
        log "Supplementing FineWeb-Edu (current: ${FINEWEB_SIZE} bytes)..."
        python3 -c "
from datasets import load_dataset
import os

out = '$FINEWEB_FILE'
existing = os.path.getsize(out) if os.path.exists(out) else 0
target_chars = 8_000_000_000  # ~2B tokens

if existing >= target_chars:
    print(f'FineWeb-Edu already large enough ({existing/1e9:.1f}GB)')
    exit()

print(f'Streaming FineWeb-Edu (current: {existing/1e9:.1f}GB, target: {target_chars/1e9:.0f}GB)...')
ds = load_dataset('HuggingFaceFW/fineweb-edu', split='train', streaming=True)

count = 0
total = existing
with open(out, 'a') as f:
    for ex in ds:
        text = ex.get('text', '')
        if len(text) < 100: continue
        f.write(text.strip() + '\n\n')
        count += 1
        total += len(text)
        if count % 100000 == 0:
            print(f'  ... {count:,} docs, ~{total//4:,} tokens')
        if total >= target_chars:
            break

print(f'✅ FineWeb-Edu: {count:,} new docs added. Total ~{total//4:,} tokens')
" 2>&1 | tee -a "$LOG_DIR/data_download.log"
    else
        log "✅ FineWeb-Edu already sufficient ($(echo "scale=1; $FINEWEB_SIZE/1000000000" | bc)GB)"
    fi

    # ── Clean + Tokenize ──
    log "═══ PHASE 2: Clean & Filter ═══"

    # With ~2.5B genuine security tokens from Primus, reduce oversample to 2
    python data/pipeline/02_clean_filter.py --skip-dedup --security-oversample 2 \
        2>&1 | tee -a "$LOG_DIR/clean.log"

    log "═══ PHASE 3: Tokenize ═══"

    python data/pipeline/03_tokenize_shard.py 2>&1 | tee -a "$LOG_DIR/tokenize.log"

    SHARD_COUNT=$(ls data/processed/shards/shard_*.npy 2>/dev/null | wc -l)
    SHARD_SIZE=$(du -sh data/processed/shards/ 2>/dev/null | cut -f1)
    log "✅ ${SHARD_COUNT} shards, ${SHARD_SIZE} total"

    python data/pipeline/05_security_data_v2.py --stats

    if [ "$DATA_ONLY" = true ]; then
        log "═══ DATA-ONLY: Stopping here ═══"
        exit 0
    fi
fi

# ─── Step 5: Pretrain 350M ───────────────────────────────────────────────

log "═══ PHASE 4: Pretraining 350M ═══"
log "Config: 24 layers, hidden=1024, 16Q/4KV heads, seq_len=2048, 5B tokens"

python training/pretrain.py \
    --config configs/model_350m.yaml \
    2>&1 | tee -a "$LOG_DIR/pretrain_350m.log"

log "✅ Pretraining complete"

# ─── Step 6: SFT ─────────────────────────────────────────────────────────

log "═══ PHASE 5: Build SFT Dataset ═══"

python training/build_sft_data_v2.py 2>&1 | tee -a "$LOG_DIR/sft_data.log"

log "═══ PHASE 6: Instruction Fine-Tuning ═══"

# Use the best pretrained checkpoint
PRETRAIN_MODEL="checkpoints/best/checkpoint.pt"
if [ ! -f "$PRETRAIN_MODEL" ]; then
    PRETRAIN_MODEL="checkpoints/final_model/model.pt"
fi

python training/sft.py \
    --model-path "$PRETRAIN_MODEL" \
    --data-path data/sft/cybersec_sft_v3.jsonl \
    --output-dir checkpoints/sft \
    --max-len 512 \
    --batch-size 2 \
    --gradient-checkpointing \
    --epochs 3 \
    --lr 2e-5 \
    2>&1 | tee -a "$LOG_DIR/sft_350m.log"

log "✅ SFT complete"

# ─── Step 7: Save ────────────────────────────────────────────────────────

log "═══ PHASE 7: Saving ═══"

if [ -d "/workspace/network_volume" ]; then
    cp -r checkpoints/ /workspace/network_volume/
    cp -r "$LOG_DIR" /workspace/network_volume/
    log "✅ Saved to network volume"
else
    log "⚠️  No network volume. Models in checkpoints/"
    log "   Download before terminating!"
fi

echo ""
echo "============================================"
echo "  🎉 CyberLLM 350M Training Complete!"
echo "============================================"
echo ""
echo "  Pretrained: checkpoints/final_model/"
echo "  SFT:        checkpoints/sft/best/"
echo "  Logs:       $LOG_DIR/"
echo ""
echo "  Test: python training/chat.py --model checkpoints/sft/best/model.pt"
echo ""
echo "  ⚠️  Download models before terminating the pod!"
echo "============================================"
