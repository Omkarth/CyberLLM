#!/bin/bash
# ============================================================================
# CyberLLM 1B Pretraining — RunPod A40 48GB (on-demand, NOT spot)
# ============================================================================
#
# Model:  1,128,892,416 params (24L / 2048H / 32Q / 8KV / I=5504)
# Train:  seq_len 1024, 7B tokens, bf16, gradient checkpointing
# Cost:   ~$85-95 (watch RunPod credits; pretrain.py prints live tok/s + ETA)
#
# ── RUNBOOK (do these on the pod, in order) ────────────────────────────────
#   1. Accept dataset terms (once, in a browser, logged into HuggingFace):
#        https://huggingface.co/datasets/trendmicro-ailab/Primus-FineWeb
#        https://huggingface.co/datasets/trendmicro-ailab/Primus-Seed
#   2. Get the code on the pod via git (NOT scp — scp is ~1.3KB/s here):
#        cd /workspace && git clone https://github.com/Omkarth/CyberLLM.git cyberllm
#        cd /workspace/cyberllm
#   3. Start tmux so the run survives SSH drops:
#        tmux new -s train      # detach: Ctrl+B then D ; reattach: tmux attach -t train
#   4. Export the token INSIDE tmux (env from outside tmux does NOT carry in):
#        export HF_TOKEN="hf_xxx"
#   5. Run it:
#        bash training/train_1b.sh                  # full: data + pretrain
#        bash training/train_1b.sh --download-only  # download only; verify mix BEFORE staging
#        bash training/train_1b.sh --data-only      # download + stage + clean + tokenize
#        bash training/train_1b.sh --train-only     # skip data, straight to pretrain
#      Verify the mix after --download-only:
#        python scripts/check_data_mix.py --raw-dir /workspace/cyberllm/data/raw
#   6. When done, get the model off the pod WITHOUT slow scp — upload to HF
#      from the pod, then pull to the Legion (see footer).
#
# Disk: use a 150GB volume. If it fills during a later on-pod SFT, clean with:
#   rm -rf checkpoints/1b/step_* data/raw/primus_fineweb data/raw/primus_seed wandb/
# ============================================================================

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/workspace/cyberllm}"
LOG_DIR="$PROJECT_DIR/logs"
CKPT_DIR="checkpoints/1b"
RAW="data/raw"

DATA_ONLY=false
TRAIN_ONLY=false
DOWNLOAD_ONLY=false
for arg in "$@"; do
    case $arg in
        --data-only)     DATA_ONLY=true ;;
        --train-only)    TRAIN_ONLY=true ;;
        --download-only) DOWNLOAD_ONLY=true ;;   # stop after download, BEFORE staging
    esac
done

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(timestamp)] $1" | tee -a "$LOG_DIR/train_1b.log"; }

mkdir -p "$PROJECT_DIR" "$LOG_DIR"
cd "$PROJECT_DIR"

echo ""
echo "============================================"
echo "  CyberLLM 1B Pretraining Pipeline"
echo "============================================"

# ─── GPU ──────────────────────────────────────────────────────────────────
if nvidia-smi &>/dev/null; then
    echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
else
    echo "No GPU detected!"; exit 1
fi

# ─── Deps (don't clobber a working CUDA torch if present) ─────────────────
log "Installing deps..."
apt-get update -qq && apt-get install -y -qq wget git p7zip-full bc > /dev/null 2>&1
python -c "import torch" 2>/dev/null || pip install -q torch
pip install -q datasets sentencepiece huggingface_hub pdfplumber tqdm wandb pyyaml numpy
log "Deps ready"

# ─── HF auth PREFLIGHT — hard-fail early if Primus isn't accessible ───────
# (HF_TOKEN must be exported INSIDE this tmux session — see runbook.)
if [ "${HF_TOKEN:-}" = "" ]; then
    echo ""
    echo "ERROR: HF_TOKEN is not set in this shell."
    echo "  Inside tmux run:  export HF_TOKEN=\"hf_xxx\"   then re-run this script."
    exit 1
fi
python - <<'PY'
import os, sys
from huggingface_hub import HfApi, login
tok = os.environ["HF_TOKEN"]
login(tok, add_to_git_credential=False)
api = HfApi()
try:
    api.dataset_info("trendmicro-ailab/Primus-FineWeb", token=tok)
    print("HF auth OK — Primus-FineWeb is accessible.")
except Exception as e:
    print("ERROR: cannot access gated Primus-FineWeb:", str(e)[:200])
    print("Accept the dataset terms (once) while logged into HuggingFace:")
    print("  https://huggingface.co/datasets/trendmicro-ailab/Primus-FineWeb")
    print("  https://huggingface.co/datasets/trendmicro-ailab/Primus-Seed")
    sys.exit(1)
PY
log "HuggingFace authenticated"

# ─── Tokenizer from HF (repo is gitignored for *.model; avoid slow scp) ───
if [ ! -f "tokenizer/cybersec_tokenizer.model" ]; then
    log "Fetching tokenizer from HuggingFace..."
    mkdir -p tokenizer
    python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='Omk07/CyberLLM-350M', filename='cybersec_tokenizer.model', local_dir='tokenizer')"
fi

# ─── Data pipeline ────────────────────────────────────────────────────────
if [ "$TRAIN_ONLY" = false ]; then
    log "=== PHASE 1: Download security data (Primus, StackExchange, ArXiv, GitHub, NIST) ==="
    # Tolerant: ArXiv 500s / NIST hiccups are non-critical (issues #6/#8). Primus
    # was already validated in preflight, so partial failures here are acceptable.
    python data/pipeline/05_security_data_v2.py --all 2>&1 | tee -a "$LOG_DIR/data_download.log" \
        || log "WARN: 05_security_data_v2 returned non-zero (partial sources) — continuing"

    log "=== PHASE 2: Download general (FineWeb-Edu -> general/, capped ~1.5B) + NVD/MITRE ==="
    # 01_download writes the general slice to data/raw/general/general_english.txt.
    python data/pipeline/01_download.py --all --general-mb 6000 2>&1 | tee -a "$LOG_DIR/data_download.log" \
        || log "WARN: 01_download returned non-zero (e.g. NVD 404) — continuing"

    # Cap the general slice to ~6GB (~1.5B tokens) so it stays ~30% of the mix.
    GEN="$RAW/general/general_english.txt"
    if [ -f "$GEN" ] && [ "$(stat -c%s "$GEN")" -gt 6000000000 ]; then
        log "Capping general slice to 6GB (~1.5B tokens)..."
        head -c 6000000000 "$GEN" > "$GEN.tmp" && mv "$GEN.tmp" "$GEN"
    fi

    log "=== PHASE 2b: Download security-relevant code (~470M tokens target) ==="
    CODE_OUT="$RAW/code/security_code.txt"
    mkdir -p "$RAW/code"
    # Skip if a previous run already filled the slice (repos + HF supplement).
    if [ -f "$CODE_OUT" ] && [ "$(stat -c%s "$CODE_OUT")" -gt 1500000000 ]; then
        log "Code slice already filled ($(du -sh "$CODE_OUT" | cut -f1)) — skipping PHASE 2b"
    else
    : > "$CODE_OUT"
    CODE_TMP="$RAW/code/_clones"; mkdir -p "$CODE_TMP"
    CODE_REPOS=(
        "https://github.com/SigmaHQ/sigma"                    # Sigma detection rules
        "https://github.com/Neo23x0/signature-base"           # YARA rules
        "https://github.com/Yara-Rules/rules"                 # YARA rules
        "https://github.com/projectdiscovery/nuclei-templates" # nuclei YAML (bulk)
        "https://github.com/swisskyrepo/PayloadsAllTheThings" # offensive/defensive refs
        "https://github.com/ansible-lockdown/RHEL9-CIS"       # CIS hardening playbooks
        "https://github.com/ansible-lockdown/UBUNTU22-CIS"    # CIS hardening playbooks
        "https://github.com/OWASP/CheatSheetSeries"           # secure-coding guidance
    )
    for repo in "${CODE_REPOS[@]}"; do
        name=$(basename "$repo")
        if git clone --depth 1 "$repo" "$CODE_TMP/$name" >/dev/null 2>&1; then
            find "$CODE_TMP/$name" -type f \( -name '*.yml' -o -name '*.yaml' -o -name '*.yar' \
                -o -name '*.yara' -o -name '*.rules' -o -name '*.py' -o -name '*.sh' \
                -o -name '*.ps1' -o -name '*.md' \) -exec cat {} + >> "$CODE_OUT" 2>/dev/null || true
            log "  code: $name ($(du -sh "$CODE_OUT" 2>/dev/null | cut -f1) total)"
        else
            log "  WARN: code repo clone failed: $name"
        fi
    done
    rm -rf "$CODE_TMP"
    log "Code from security repos: $(du -sh "$CODE_OUT" 2>/dev/null | cut -f1)"
    # Repo clones alone give ~60MB (~15M tokens) — nowhere near the 10% slice.
    # Top up to ~1.9GB (~475M tokens) with real code streamed from HF
    # (starcoderdata if its gate is accepted, else codeparrot-clean, ungated).
    log "Topping up code slice from HuggingFace..."
    python scripts/06_code_supplement.py --target-mb 1900 2>&1 | tee -a "$LOG_DIR/data_download.log" \
        || log "WARN: code supplement fell short — the mix gate below will catch it"
    fi
    log "Code slice: $(du -sh "$CODE_OUT" 2>/dev/null | cut -f1)"

    # ── DE-STAGE before measuring: staging (below) copies sources into the
    #    paths 02 reads (fineweb/, hf_security/, ...). Those bridge copies
    #    persist across reruns and double-count in check_data_mix — Primus
    #    shows up as BOTH security (primus_fineweb/) and general (fineweb/),
    #    inverting the verdict. Remove them; staging recreates them post-gate. ──
    rm -f "$RAW/fineweb/fineweb_edu.txt" "$RAW/hf_security/security_extra.txt" \
          "$RAW/cwe/cwe_descriptions.txt" "$RAW/synthetic_security/security_corpus.txt" \
          "$RAW/tool_docs/security_tools.txt"

    # ── Verify the mix on RAW data, BEFORE staging (staging moves Primus into
    #    fineweb/, which check_data_mix would then misclassify as general). ──
    if [ "$DOWNLOAD_ONLY" = true ]; then
        log "=== DOWNLOAD-ONLY: reporting mix (no gate); re-run without the flag to train ==="
        python scripts/check_data_mix.py --raw-dir "$PROJECT_DIR/$RAW" || true
        exit 0
    fi
    log "=== MIX GATE: verify 60/30/10 before spending training GPU ==="
    if ! python scripts/check_data_mix.py --raw-dir "$PROJECT_DIR/$RAW" --gate; then
        echo ""
        echo "ABORT: data mix is off target — not starting training (saves GPU hours)."
        echo "  Fixes: raise security via 02_clean_filter --security-oversample N;"
        echo "         add more code repos to PHASE 2b; adjust --general-mb / the 6GB cap."
        echo "  Re-check anytime:  bash training/train_1b.sh --download-only"
        exit 1
    fi

    # ── STAGE data into the paths 02_clean_filter.py actually reads (issue #7) ──
    # 05 writes to per-source dirs; 02 reads different filenames. Bridge them.
    log "=== Staging downloaded sources into 02_clean_filter's expected paths ==="
    mkdir -p "$RAW/fineweb" "$RAW/hf_security"
    # Primus-FineWeb -> general/fineweb ingestion (bulk cyber-web corpus)
    # Truncating `>` (not `>>`): appending would duplicate Primus on reruns.
    [ -f "$RAW/primus_fineweb/primus_fineweb.txt" ] && cat "$RAW/primus_fineweb/primus_fineweb.txt" > "$RAW/fineweb/fineweb_edu.txt" && log "  staged primus_fineweb -> fineweb_edu.txt"
    # Primus-Seed + StackExchange + ArXiv + GitHub + NIST -> security_extra.txt
    : > "$RAW/hf_security/security_extra.txt"
    for src in "$RAW/primus_seed/primus_seed.txt" $RAW/stackexchange/*.txt "$RAW/arxiv/cs_cr_abstracts.txt" "$RAW/github_security/github_docs.txt" "$RAW/nist/nist_sp800.txt"; do
        [ -f "$src" ] && cat "$src" >> "$RAW/hf_security/security_extra.txt" && log "  staged $(basename "$src") -> security_extra.txt"
    done
    # Filename mismatches 02 expects
    [ -f "$RAW/cwe/cwe_weaknesses.txt" ]      && cp "$RAW/cwe/cwe_weaknesses.txt"      "$RAW/cwe/cwe_descriptions.txt"
    [ -f "$RAW/synthetic_security/synthetic.txt" ] && cp "$RAW/synthetic_security/synthetic.txt" "$RAW/synthetic_security/security_corpus.txt"
    [ -f "$RAW/tool_docs/tool_docs.txt" ]     && cp "$RAW/tool_docs/tool_docs.txt"     "$RAW/tool_docs/security_tools.txt"

    # Fail loudly if the bulk corpus never made it (don't train on nothing).
    if [ ! -s "$RAW/fineweb/fineweb_edu.txt" ]; then
        echo "ERROR: no bulk corpus at $RAW/fineweb/fineweb_edu.txt after staging."; exit 1
    fi

    log "=== PHASE 3: Clean & filter (security oversample x2) ==="
    python data/pipeline/02_clean_filter.py --skip-dedup --security-oversample 2 2>&1 | tee -a "$LOG_DIR/clean.log"

    log "=== PHASE 4: Tokenize & shard (seq_len 1024) ==="
    python data/pipeline/03_tokenize_shard.py --seq-len 1024 2>&1 | tee -a "$LOG_DIR/tokenize.log"

    SHARDS=$(ls data/processed/shards/shard_*.npy 2>/dev/null | wc -l)
    if [ "$SHARDS" -eq 0 ]; then echo "ERROR: no shards produced — check logs."; exit 1; fi
    log "Shards: ${SHARDS} files, $(du -sh data/processed/shards/ 2>/dev/null | cut -f1)"

    if [ "$DATA_ONLY" = true ]; then log "=== DATA-ONLY done ==="; exit 0; fi
fi

# ─── Pretraining ──────────────────────────────────────────────────────────
log "=== PHASE 5: Pretraining 1B (seq_len 1024, 7B tokens, bf16, grad-ckpt) ==="
python training/pretrain.py --config configs/model_1b.yaml --checkpoint-dir "$CKPT_DIR" \
    2>&1 | tee -a "$LOG_DIR/pretrain_1b.log"
log "Pretraining complete"

echo ""
echo "============================================"
echo "  1B pretraining done — get the weights OFF the pod (avoid slow scp):"
echo "    # from the pod, upload to a private HF repo:"
echo "    python -c \"from huggingface_hub import HfApi; HfApi().upload_file(path_or_fileobj='$CKPT_DIR/final_model/model.pt', path_in_repo='pretrained_1b.pt', repo_id='Omk07/CyberLLM-1B', repo_type='model')\""
echo "    # then on the Legion: hf_hub_download(repo_id='Omk07/CyberLLM-1B', filename='pretrained_1b.pt')"
echo "  Weights:  $CKPT_DIR/final_model/model.pt   |   Best: $CKPT_DIR/best/checkpoint.pt"
echo "============================================"
