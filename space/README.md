---
title: CyberLLM API
emoji: 🛡️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Live inference API for CyberLLM-350M (built from scratch)
---

# CyberLLM API

Live inference backend for [CyberLLM-350M](https://huggingface.co/Omk07/CyberLLM-350M) — a
350M-parameter LLaMA-3-style transformer built **from scratch** in PyTorch (custom GQA attention,
SwiGLU, RoPE, RMSNorm) and trained on cybersecurity corpora with a custom 32K SentencePiece
tokenizer.

Serves the [SOC Analyst Dashboard](https://www.omkarthombre.com/cyberllm/) — a React app for alert
triage, MITRE ATT&CK mapping, and incident-response playbook generation.

**Endpoints:** `POST /api/chat` · `POST /api/analyze` · `POST /api/playbook` · `POST /api/alert-chat` · `GET /api/health`

Runs on the free CPU tier (fp32, 2 threads) — responses take ~30–60 s. Generation uses a custom
top-k/top-p/repetition-penalty sampling loop.

*Research/educational project for defensive security. Model outputs are demonstrations of a
from-scratch training pipeline, not professional security advice.*
