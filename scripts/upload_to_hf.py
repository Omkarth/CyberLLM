#!/usr/bin/env python3
"""
Upload CyberLLM model to HuggingFace Hub.

Usage:
    python scripts/upload_to_hf.py

Prerequisites:
    pip install huggingface_hub
    huggingface-cli login (or set HF_TOKEN env var)
"""

from huggingface_hub import HfApi, create_repo
from pathlib import Path
import shutil
import yaml

# ─── Configuration ───────────────────────────────────────────────────────────

REPO_ID = "Omkarth/CyberLLM-350M"  # Change to your HF username
MODEL_PATH = "checkpoints/350m_sft_best.pt"
CONFIG_PATH = "configs/model_350m.yaml"
TOKENIZER_PATH = "tokenizer/cybersec_tokenizer.model"

# ─── Create Model Card ──────────────────────────────────────────────────────

MODEL_CARD = """---
language:
  - en
license: mit
tags:
  - cybersecurity
  - llm
  - from-scratch
  - pytorch
pipeline_tag: text-generation
---

# CyberLLM-350M

A 350M parameter cybersecurity language model built entirely from scratch.

## Model Details

- **Architecture**: LLaMA-3 style decoder-only transformer
- **Parameters**: 303.4M
- **Training Data**: 5B tokens (3.2B security + general)
- **Final Loss**: 3.80 (pretrain) → 1.28 (SFT)
- **Vocab**: 32,000 tokens (custom SentencePiece)
- **Context**: 2,048 tokens

## Training

Pretrained from random initialization on cybersecurity-weighted data including
Trend Micro Primus-FineWeb, Stack Exchange security sites, ArXiv cs.CR,
MITRE ATT&CK, NIST SP 800 series, and OWASP documentation.

Fine-tuned with 3,750 cybersecurity instruction-response pairs.

## Usage

```python
# Download and chat
git clone https://github.com/Omkarth/CyberLLM.git
cd CyberLLM

pip install huggingface_hub torch sentencepiece pyyaml
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='Omkarth/CyberLLM-350M', filename='model.pt', local_dir='checkpoints')
hf_hub_download(repo_id='Omkarth/CyberLLM-350M', filename='config.yaml', local_dir='checkpoints')
hf_hub_download(repo_id='Omkarth/CyberLLM-350M', filename='cybersec_tokenizer.model', local_dir='tokenizer')
"

python training/chat.py --model checkpoints/model.pt --question "What is SQL injection?"
```

## Limitations

350M parameters is small — handles common security topics but struggles with
niche technical details. Not a production security tool.

## Author

Omkar Thombre — Master of Computer Science, University of Adelaide
"""

# ─── Upload ──────────────────────────────────────────────────────────────────

def main():
    api = HfApi()
    
    # Verify auth
    try:
        user = api.whoami()
        print(f"  Logged in as: {user['name']}")
    except Exception:
        print("  ❌ Not logged in. Run: huggingface-cli login")
        print("     Or: python -c \"from huggingface_hub import login; login()\"")
        return
    
    # Create repo
    print(f"\n  Creating repo: {REPO_ID}")
    try:
        create_repo(REPO_ID, repo_type="model", exist_ok=True)
        print(f"  ✅ Repo ready: https://huggingface.co/{REPO_ID}")
    except Exception as e:
        print(f"  ⚠️  Repo creation: {e}")
    
    # Upload model card
    print("\n  Uploading README.md (model card)...")
    api.upload_file(
        path_or_fileobj=MODEL_CARD.encode(),
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type="model",
    )
    
    # Upload model weights
    model_path = Path(MODEL_PATH)
    if model_path.exists():
        size_gb = model_path.stat().st_size / 1e9
        print(f"\n  Uploading model.pt ({size_gb:.2f} GB)...")
        print(f"  This may take a few minutes on slow connections.")
        api.upload_file(
            path_or_fileobj=str(model_path),
            path_in_repo="model.pt",
            repo_id=REPO_ID,
            repo_type="model",
        )
        print(f"  ✅ Model uploaded")
    else:
        print(f"  ❌ Model not found: {MODEL_PATH}")
    
    # Upload config
    config_path = Path(CONFIG_PATH)
    if config_path.exists():
        print(f"  Uploading config.yaml...")
        api.upload_file(
            path_or_fileobj=str(config_path),
            path_in_repo="config.yaml",
            repo_id=REPO_ID,
            repo_type="model",
        )
    
    # Upload tokenizer
    tok_path = Path(TOKENIZER_PATH)
    if tok_path.exists():
        print(f"  Uploading tokenizer...")
        api.upload_file(
            path_or_fileobj=str(tok_path),
            path_in_repo="cybersec_tokenizer.model",
            repo_id=REPO_ID,
            repo_type="model",
        )
    
    print(f"\n  🎉 Done! View at: https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()
