---
title: CyberLLM API
emoji: 🛡️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Live inference API for CyberLLM-1B (built from scratch)
---

# CyberLLM API

Live inference backend for [CyberLLM-1B](https://huggingface.co/Omk07/CyberLLM-1B): a
1.13B-parameter LLaMA-3-style transformer built **from scratch** in PyTorch (custom GQA attention,
SwiGLU, RoPE, RMSNorm), pretrained on 7B tokens of mostly cybersecurity text with a custom 32K
SentencePiece tokeniser, then fine-tuned for Q&A. Set the `CYBERLLM_*` Space variables to serve
[CyberLLM-350M](https://huggingface.co/Omk07/CyberLLM-350M) instead.

Serves the [SOC Analyst Dashboard](https://www.omkarthombre.com/cyberllm/) — a React app for alert
triage, MITRE ATT&CK mapping, and incident-response playbook generation.

**Endpoints:** `POST /api/chat` · `POST /api/analyze` · `POST /api/playbook` · `POST /api/alert-chat` · `GET /api/health`

Runs on the CPU tier (fp32, 2 threads) with a KV cache; responses take about 20–40 s. Generation
uses a custom top-k/top-p/repetition-penalty sampling loop. Outputs are experimental and can include
made-up details such as CVE or ATT&CK IDs.

*Research/educational project for defensive security. Model outputs are demonstrations of a
from-scratch training pipeline, not professional security advice.*
