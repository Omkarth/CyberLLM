# 🛡️ CyberLLM

**Domain-specific cybersecurity language models built entirely from scratch.**

No fine-tuning of existing models. Custom tokeniser, custom transformer architecture and custom data pipeline. There are two models:

- **[CyberLLM-1B](https://huggingface.co/Omk07/CyberLLM-1B):** 1.13B parameters, pretrained on 7B tokens of mostly cybersecurity text, then instruction-tuned. This model serves the live demo.
- **[CyberLLM-350M](https://huggingface.co/Omk07/CyberLLM-350M):** 303M parameters, pretrained on 5B tokens, then instruction-tuned. This was the first model, and the demo's offline mode shows answers it pre-generated.

**Live demo:** [omkarthombre.com/cyberllm](https://www.omkarthombre.com/cyberllm/), a SOC analyst dashboard running the 1.13B model ([CyberLLM-1B](https://huggingface.co/Omk07/CyberLLM-1B)) on CPU, so replies take about 20–40 s. Live answers are experimental and can include made-up details.

<p align="center">
  <img src="assets/cyberllm-demo.png" alt="CyberLLM Demo" width="700">
</p>

## Results

```
You: What is SQL injection?

CyberLLM: SQL injection occurs when an attacker inserts malicious SQL into input
fields that get incorporated into database queries, allowing the execution of
arbitrary commands in the application's database. Prevention: use parameterized
queries and prepared statements for user input; proper validation and sanitization
of incoming data; least privilege database roles; and access management controls.
```

## Model Card

| | CyberLLM-1B | CyberLLM-350M |
|---|---|---|
| **Parameters** | 1.13B | 303.4M |
| **Architecture** | LLaMA-3 style decoder-only transformer | LLaMA-3 style decoder-only transformer |
| **Pretraining Tokens** | 7.0B (~1.2 epochs over 6.04B unique tokens) | 5B (1.5 epochs over 3.4B unique tokens) |
| **Training Mix** | 67% security / 23% general / 10% code | 3.2B security tokens (90%+ of mix) |
| **Final Loss** | ≈3.5 training loss at the end of pretraining (best batch 3.29); SFT validation loss not recorded | 3.80 (pretrain) → 1.28 (SFT) |
| **SFT Data** | 3,750 instruction pairs (`cybersec_sft_v3.jsonl`) | 3,750 instruction pairs (`cybersec_sft_v3.jsonl`) |
| **Vocab Size** | 32,000 (shared custom SentencePiece) | 32,000 (shared custom SentencePiece) |
| **Context Length** | 2,048 tokens (pretrained at 1,024) | 2,048 tokens |
| **Training Hardware** | NVIDIA A40 48GB (RunPod) | NVIDIA A40 48GB (RunPod) |
| **Training Time** | 254 hours (pretrain, 35,603 steps) + 18 min (SFT) | ~85 hours (pretrain) + 10 min (SFT) |
| **Total Cost** | ~$150 (~$117 of it pretraining compute) | ~$61 |

## Architecture

```
CyberLLM-1B
├── Token Embedding (32,000 × 2,048)
├── 24 × Transformer Block
│   ├── RMSNorm
│   ├── Grouped Query Attention (32 Q-heads, 8 KV-heads, head dim 64)
│   │   └── RoPE positional encoding
│   ├── RMSNorm
│   └── SwiGLU FFN (2,048 → 5,504 → 2,048)
├── RMSNorm
└── LM Head (2,048 → 32,000, tied weights)
```

```
CyberLLM-350M
├── Token Embedding (32,000 × 1,024)
├── 24 × Transformer Block
│   ├── RMSNorm
│   ├── Grouped Query Attention (16 Q-heads, 4 KV-heads)
│   │   └── RoPE positional encoding
│   ├── RMSNorm
│   └── SwiGLU FFN (1,024 → 2,816 → 1,024)
├── RMSNorm
└── LM Head (1,024 → 32,000, tied weights)
```

## What I Built (End-to-End)

### 1. Custom Tokeniser
- Trained a 32,000-token SentencePiece BPE tokeniser on a cybersecurity-weighted corpus, shared by both models
- Includes security-specific vocabulary (CVE IDs, MITRE techniques, tool names)

### 2. Data Pipeline
Collected and processed 3.4B tokens from 10+ sources for the 350M run. The 1B run downloaded Primus-FineWeb and Primus-Seed again and used the same kinds of sources:

| Source | Tokens | Description |
|--------|--------|-------------|
| Primus-FineWeb | 3.07B | Cyber-filtered web pages (Trend Micro) |
| Primus-Seed | 72M | Curated security content |
| Stack Exchange | 45M | InfoSec, Crypto, RevEng, NetEng Q&A |
| NVD/CVE | 25M | Vulnerability descriptions |
| ArXiv cs.CR | 3.7M | Security research abstracts |
| GitHub Repos | 4M | OWASP, awesome-security, pentest wikis |
| MITRE ATT&CK | 390K | Adversary techniques & procedures |
| NIST SP 800 | 1.2M | Security standards (15 publications) |
| Security RFCs | 1.2M | Network security protocols |
| Security Wikipedia | 3.4M | Security topic articles |

### 3. Transformer Architecture
- Implemented a LLaMA-3 style transformer from scratch in PyTorch
- Grouped Query Attention (GQA): 32 query and 8 KV heads in the 1B, 16 and 4 in the 350M
- SwiGLU activation in feed-forward layers
- RoPE positional encoding
- RMSNorm pre-normalization

### 4. Pretraining
- **CyberLLM-1B:** 7.0B tokens over 35,603 steps (196,608 tokens per step, sequence length 1,024) with gradient checkpointing, 254 hours on an A40 48GB at about 7,000 tokens/s
- **CyberLLM-350M:** 5B tokens on an A40 48GB, loss 9.2 → 3.8 over 19,073 steps
- BF16 mixed precision training
- Cosine learning rate schedule with warmup

### 5. Supervised Fine-Tuning (SFT)
- 3,750 cybersecurity instruction-response pairs, used for both models
- Topics: incident response, vulnerability analysis, threat detection, security architecture
- Both: 3 epochs at learning rate 2e-5, full fine-tune (not LoRA)
- 350M validation loss: 1.28. The 1B's SFT validation loss wasn't logged

### 6. Live Demo and Web Interfaces
- **SOC dashboard** (`cyberllm-soc/`): a React app for alert triage, MITRE ATT&CK mapping and playbook generation, hosted on Vercel at [omkarthombre.com/cyberllm](https://www.omkarthombre.com/cyberllm/)
- **Inference API** (`space/`): a FastAPI app on a Hugging Face Space (CPU tier) serving the 1B with a KV cache. If the API is asleep or unreachable, the dashboard falls back to answers pre-generated by the 350M
- **Local Flask app** (`web/`): real-time inference on Apple M4 MPS

## Quick Start

### Prerequisites
```bash
python 3.11+
pip install torch sentencepiece pyyaml flask
```

### Download Model
```bash
# Clone repo
git clone https://github.com/Omkarth/CyberLLM.git
cd CyberLLM

# Download the 350M (about 1.2 GB) from Hugging Face
pip install huggingface_hub
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='Omk07/CyberLLM-350M', filename='model.pt', local_dir='checkpoints/350m')
"

# Or download the 1B SFT model (about 4.5 GB)
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='Omk07/CyberLLM-1B', filename='sft_best/model.pt', local_dir='checkpoints/1b')
"
```

Both models share one tokeniser. It isn't committed to the repo, so download it too:

```bash
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='Omk07/CyberLLM-350M', filename='cybersec_tokenizer.model', local_dir='tokenizer')
"
```

### Chat (CLI)
```bash
python training/chat.py --model checkpoints/350m/model.pt --question "What is SQL injection?"

# The 1B
python training/chat.py --model checkpoints/1b/sft_best/model.pt --config configs/model_1b.yaml

# Interactive mode
python training/chat.py --model checkpoints/350m/model.pt
```

### Web Interface
```bash
python web/app.py
# Open http://localhost:5000
```

## Training Pipeline

### Reproduce from Scratch

```bash
# 1. Train tokenizer
python tokenizer/train_tokenizer.py

# 2. Download security data
python data/pipeline/05_security_data_v2.py --all

# 3. Download general data
python data/pipeline/01_download.py --all

# 4. Clean and filter
python data/pipeline/02_clean_filter.py --skip-dedup --security-oversample 2

# 5. Tokenize into shards
python data/pipeline/03_tokenize_shard.py

# 6. Pretrain (requires a GPU; see the model card for times)
python training/pretrain.py --config configs/model_350m.yaml
#    or the 1B: see training/RUNPOD_1B_GUIDE.md and training/train_1b.sh

# 7. SFT
python training/sft.py \
  --model checkpoints/final_model/model.pt \
  --config configs/model_350m.yaml \
  --data data/sft/cybersec_sft_v3.jsonl \
  --checkpoint-dir checkpoints/sft \
  --epochs 3 --lr 2e-5

# 8. Chat
python training/chat.py
```

## Project Structure

```
cyberllm/
├── model/
│   ├── config.py              # Model configuration dataclass
│   ├── layers.py              # RMSNorm, SwiGLU, RoPE, GQA
│   └── transformer.py         # Full transformer + generation
├── tokenizer/
│   ├── train_tokenizer.py     # SentencePiece BPE tokeniser training
│   └── cybersec_tokenizer.model
├── data/
│   ├── pipeline/
│   │   ├── 01_download.py     # General data downloader
│   │   ├── 02_clean_filter.py # Quality filtering + dedup
│   │   ├── 03_tokenize_shard.py # Tokenization + sharding
│   │   └── 05_security_data_v2.py # Security data pipeline
│   ├── dataloader.py          # Training data loader
│   └── sft/
│       └── cybersec_sft_v3.jsonl # SFT instruction pairs
├── training/
│   ├── pretrain.py            # Pretraining loop
│   ├── sft.py                 # Supervised fine-tuning
│   ├── chat.py                # CLI chat interface
│   ├── train_350m.sh          # RunPod script (350M)
│   ├── train_1b.sh            # RunPod script (1B)
│   └── RUNPOD_1B_GUIDE.md     # 1B pretraining guide
├── web/
│   └── app.py                 # Flask web interface
├── space/                     # FastAPI inference API (Hugging Face Space)
├── cyberllm-soc/              # React SOC dashboard (Vercel)
├── configs/
│   ├── model_125m.yaml        # 125M config (v1)
│   ├── model_350m.yaml        # 350M config (v2)
│   └── model_1b.yaml          # 1B config (v3)
└── scripts/
    ├── count_params.py
    ├── count_token_ids.py     # Finds never-seen token IDs to block
    └── verify_environment.py
```

## Training Loss Curve (1B)

```
Step      Training loss
─────────────────────────────
10        9.88
4,000     4.31
5,600     3.95
15,000    ~3.6
22,000    ~3.5–3.7
35,603    ~3.5    Training complete (best batch 3.29)
```

These are single-batch training losses from a different data mix to the 350M's, so the two curves aren't directly comparable.

## Training Loss Curve (350M)

```
Step      Loss    Notes
─────────────────────────────
0         9.24    Training start
500       5.67    Rapid learning
1,000     4.92    
3,000     4.37    
5,000     4.10    Below 125M final loss (4.70)
8,000     3.95    
10,000    3.86    
14,000    3.77    Best low: 3.14
16,000    3.85    Best low: 3.04
19,073    3.80    Training complete
─────────────────────────────
SFT       1.28    After instruction tuning
```

## Limitations

- **Small models** — both handle common security topics but struggle with niche technical details. The 1B is more coherent and repeats itself far less than the 350M
- **Memorisation** — the best answers often echo the SFT data closely
- **Hallucination** — both models can make up plausible but wrong details, including CVE and ATT&CK IDs
- **Capitalised spellings** — the tokeniser splits capitalised security terms into rare pieces, so words like "Penetration" are sometimes misspelt
- **Not a security tool** — this is a research/educational project, not a production security advisor

## What I Learned

1. **Data quality > model size** — Primus-FineWeb's 3B tokens of cyber-filtered data made more difference than model architecture tweaks
2. **SFT transforms base models** — the base model produced semi-coherent text; SFT made it actually useful
3. **Infrastructure matters** — debugging AMP (FP32 vs BF16) was the difference between 16K and 91K tokens/sec
4. **Small models have limits** — 350M can learn domain vocabulary and common patterns but can't reliably recall specific technical procedures

## Tech Stack

- **Framework**: PyTorch
- **Tokeniser**: SentencePiece
- **Training**: RunPod (NVIDIA A40 48GB)
- **Inference**: Hugging Face Spaces (CPU), Apple M4 MPS, CUDA
- **Web**: React + Vite (Vercel), FastAPI, Flask
- **Data**: HuggingFace Datasets, ArXiv API, NIST, MITRE

## Author

**Omkar Thombre**  
Master of Computer Science, University of Adelaide  
[Portfolio](https://www.omkarthombre.com/) · [LinkedIn](https://linkedin.com/in/omkar-thombre/) · [GitHub](https://github.com/Omkarth)

## Licence

This project is for educational and research purposes. The trained model weights, [CyberLLM-1B](https://huggingface.co/Omk07/CyberLLM-1B) and [CyberLLM-350M](https://huggingface.co/Omk07/CyberLLM-350M) on Hugging Face, are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): you can use, share and adapt them for non-commercial purposes, as long as you credit the author. Commercial use isn't permitted.
