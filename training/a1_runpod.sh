#!/usr/bin/env bash
# ============================================================================
# CyberLLM experiment A1: continued pretraining of the 1B base on RunPod
#
# Starts from Omk07/CyberLLM-1B pretrained_1b.pt with:
#   - the next-token objective (double label shift fixed),
#   - the option A+ tokeniser (same vocabulary, newlines/tabs/spaces kept),
#   - 2,048-token sequences, 100M tokens of formatted text.
#
# Stages (each skips itself if its output already exists, so re-running after
# a disconnect is safe):
#   1. install Python packages
#   2. download the tokeniser and pretrained_1b.pt
#   3. tests: tokeniser round-trip (A+) and label alignment
#   4. build shards (about 10-15 min, CPU)
#   5. train (stopped after A1_MAX_HOURS; an emergency checkpoint is saved)
#   6. evaluate: full val set, and the A0 whitespace probe on the result
#   7. optional: upload results to Omk07/CyberLLM-1B as a pull request
#
# Environment:
#   HF_TOKEN        required (Primus-FineWeb and Primus-Seed are gated)
#   A1_ROOT         work directory (default /workspace/a1)
#   A1_MAX_HOURS    training time cap in hours (default 8)
#   A1_TOKENS       training tokens (default 100000000)
#   A1_BATCH        micro batch (default 2); A1_ACCUM grad accumulation (default 48)
#   A1_UPLOAD=1     upload results as a PR to Omk07/CyberLLM-1B at the end
#
# Usage (inside tmux on the pod):
#   bash training/a1_runpod.sh
# ============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
A1_ROOT="${A1_ROOT:-/workspace/a1}"
A1_MAX_HOURS="${A1_MAX_HOURS:-8}"
A1_TOKENS="${A1_TOKENS:-100000000}"
A1_BATCH="${A1_BATCH:-2}"
A1_ACCUM="${A1_ACCUM:-48}"
SHARDS="$A1_ROOT/shards"
CKPT="$A1_ROOT/ckpt"
RESULTS="$A1_ROOT/results"
LOGS="$A1_ROOT/logs"
mkdir -p "$A1_ROOT" "$RESULTS" "$LOGS"
cd "$REPO"
export A1_ROOT
# Keep the Hugging Face cache (4.5 GB of base weights) on the persistent volume.
export HF_HOME="${HF_HOME:-$A1_ROOT/hf_cache}"
# W&B only if a key is set; otherwise it could stop and wait for a login prompt.
if [ -z "${WANDB_API_KEY:-}" ]; then export WANDB_MODE=disabled; fi

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS/a1.log"; }

if [ -z "${HF_TOKEN:-}" ]; then
    echo "HF_TOKEN is not set. Run: export HF_TOKEN=hf_..." >&2
    exit 1
fi

# 1. Packages (the RunPod PyTorch template already has CUDA torch)
log "Stage 1: packages"
pip install -q sentencepiece protobuf datasets huggingface_hub pyyaml numpy pytest 2>&1 | tail -1 || true
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; print('GPU:', torch.cuda.get_device_name())" | tee -a "$LOGS/a1.log"

# 2. Tokeniser and base weights
log "Stage 2: downloads"
python - <<'EOF'
import os, shutil
from huggingface_hub import hf_hub_download
root = os.environ.get("A1_ROOT", "/workspace/a1")
tok = hf_hub_download("Omk07/CyberLLM-350M", "cybersec_tokenizer.model")
shutil.copy(tok, "tokenizer/cybersec_tokenizer.model")
dst = os.path.join(root, "pretrained_1b.pt")
if not os.path.exists(dst):
    src = hf_hub_download("Omk07/CyberLLM-1B", "pretrained_1b.pt")
    os.symlink(src, dst)
print("tokeniser and base weights ready")
EOF
python tokenizer/variants.py option-a tokenizer/cybersec_tokenizer.model tokenizer/cybersec_tokenizer_optA.model

# 3. Tests
log "Stage 3: tests"
python -m pytest -q tests/test_tokenizer_roundtrip.py 2>&1 | tail -1 | tee -a "$LOGS/a1.log"
python -m pytest -q tests/test_label_alignment.py 2>&1 | tail -1 | tee -a "$LOGS/a1.log"

# 4. Shards
if [ -f "$SHARDS/train/metadata.json" ]; then
    log "Stage 4: shards exist, skipping"
else
    log "Stage 4: building shards"
    python data/pipeline/a1_build_shards.py --out "$SHARDS" --train-tokens "$A1_TOKENS" 2>&1 \
        | tee "$LOGS/build_shards.log"
fi
cp "$SHARDS/train/metadata.json" "$RESULTS/shards_train_metadata.json"
cp "$SHARDS/val/metadata.json" "$RESULTS/shards_val_metadata.json"

# 5. Train
if [ -f "$CKPT/final_model/model.pt" ]; then
    log "Stage 5: final model exists, skipping training"
else
    RESUME=()
    LAST=$(ls -d "$CKPT"/step_* 2>/dev/null | sort -t_ -k2 -n | tail -1 || true)
    if [ -n "$LAST" ]; then
        log "Stage 5: resuming from $LAST"
        RESUME=(--resume "$LAST")
    else
        log "Stage 5: training from pretrained_1b.pt"
        RESUME=(--init-weights "$A1_ROOT/pretrained_1b.pt")
    fi
    log "Training cap: ${A1_MAX_HOURS} h. Watch tok/s and ETA in the first minutes."
    STATUS=0
    timeout --signal=TERM --kill-after=15m "${A1_MAX_HOURS}h" \
        python training/pretrain.py \
            --config configs/a1_continued_1b.yaml \
            "${RESUME[@]}" \
            --shard-dir "$SHARDS/train" \
            --val-shard-dir "$SHARDS/val" \
            --checkpoint-dir "$CKPT" \
            --total-tokens "$A1_TOKENS" \
            --batch-size "$A1_BATCH" \
            --grad-accum "$A1_ACCUM" \
            2>&1 | tee -a "$LOGS/train.log" || STATUS=$?
    if [ "$STATUS" -ne 0 ]; then
        # pretrain.py still writes final_model/ when stopped; keep it apart so a
        # partial model is never evaluated or skipped over as finished.
        log "Training stopped early (status $STATUS; 124 = time cap). Re-run this script to resume."
        if [ -d "$CKPT/final_model" ]; then
            rm -rf "$CKPT/final_model_partial"
            mv "$CKPT/final_model" "$CKPT/final_model_partial"
        fi
    fi
fi
cp "$CKPT/val_history.json" "$RESULTS/" 2>/dev/null || true

# 6. Evaluate
FINAL="$CKPT/final_model/model.pt"
if [ -f "$FINAL" ]; then
    log "Stage 6: evaluation"
    python training/val_eval.py --model "$FINAL" --config configs/a1_continued_1b.yaml \
        --val-dir "$SHARDS/val" --out "$RESULTS/val_full_final.json" | tee -a "$LOGS/a1.log"
    python scripts/a0_whitespace_baseline.py --model "$FINAL" --offset 1 \
        --out "$RESULTS/a0_probe_after_a1.json" 2>&1 | tee "$LOGS/a0_probe.log" | tail -8
    python scripts/a1_summary.py --results "$RESULTS" | tee "$RESULTS/summary.txt"
else
    log "Stage 6: no final model (training stopped early); see $CKPT for the emergency checkpoint"
fi
cp "$LOGS"/*.log "$RESULTS/" 2>/dev/null || true

# 7. Optional upload, as a PR
if [ "${A1_UPLOAD:-0}" = "1" ] && [ -f "$FINAL" ]; then
    log "Stage 7: uploading to Omk07/CyberLLM-1B as a pull request"
    cp "$FINAL" "$RESULTS/model.pt"
    cp tokenizer/cybersec_tokenizer_optA.model "$RESULTS/"
    python - <<EOF
from huggingface_hub import HfApi
pr = HfApi().upload_folder(
    repo_id="Omk07/CyberLLM-1B", folder_path="$RESULTS", path_in_repo="a1",
    commit_message="Add experiment A1 (continued pretraining, option A+ tokeniser)",
    create_pr=True,
)
print("PR:", pr)
EOF
fi

log "Done. Results in $RESULTS. Stop the pod now to stop billing."
