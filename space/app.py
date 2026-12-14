#!/usr/bin/env python3
"""
CyberLLM — Inference API (HuggingFace Space)

FastAPI backend serving CyberLLM on CPU (fp32): the 1.13B model in production,
chosen with the Space variables below (the code default is the 350M).
Mirrors the local Flask API (web/app.py) so the SOC dashboard works
against either backend unchanged.

Endpoints:
    POST /api/chat          — General Q&A
    POST /api/analyze       — Analyze security alert
    POST /api/playbook      — Generate IR playbook
    POST /api/alert-chat    — Chat about specific alert
    GET  /api/health        — Health check

Model weights are downloaded from huggingface.co/Omk07/CyberLLM-350M at
startup. Generation uses a custom sampling loop (top-k + top-p + repetition
penalty) — model.generate() is intentionally not used.

This model is a research/educational project for defensive security
(SOC triage assistance); it is not a substitute for professional IR.
"""

import json
import os
import sys
import threading
import time
from pathlib import Path

import torch
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

sys.path.insert(0, str(Path(__file__).parent))

from model.config import ModelConfig
from model.layers import KVCache
from model.transformer import CyberLLM

# Which checkpoint to serve. Defaults to the 350M; set these Space variables to
# serve another one, e.g. the 1B:
#   CYBERLLM_MODEL_REPO=Omk07/CyberLLM-1B  CYBERLLM_MODEL_FILE=sft_best/model.pt
#   CYBERLLM_CONFIG=configs/model_1b.yaml   (a file in this folder)
MODEL_REPO = os.environ.get("CYBERLLM_MODEL_REPO", "Omk07/CyberLLM-350M")
MODEL_FILE = os.environ.get("CYBERLLM_MODEL_FILE", "model.pt")
CONFIG_FILE = os.environ.get("CYBERLLM_CONFIG", "")
TOKENIZER_REPO = "Omk07/CyberLLM-350M"  # both models share this tokeniser
NUM_THREADS = int(os.environ.get("TORCH_NUM_THREADS", "2"))
# Stop generating before the Space proxy times the request out.
TIME_BUDGET_S = float(os.environ.get("GEN_TIME_BUDGET_S", "50"))

SYSTEM_PROMPT = (
    "You are CyberLLM, a cybersecurity assistant specialized in threat analysis, "
    "incident response, vulnerability assessment, detection engineering, and security "
    "architecture. You provide accurate, actionable security guidance."
)

app = FastAPI(title="CyberLLM API", docs_url=None, redoc_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
sp = None
token_map = None
load_error = None
model_lock = threading.Lock()

# Token IDs that never occur in the pretraining shards (scripts/count_token_ids.py
# in the main repo). Their embeddings are untrained and produce junk pieces, so
# they are blocked at sampling time. Without the file nothing is blocked.
BAN_FILE = Path(__file__).parent / "unseen_token_ids.json"
BANNED_IDS = json.loads(BAN_FILE.read_text()).get("banned_ids", []) if BAN_FILE.exists() else []


def _resolve_files() -> dict:
    """Fetch model files from the HF Hub, or use a local dir if
    CYBERLLM_LOCAL_DIR is set (local testing without a 1.2 GB download)."""
    local = os.environ.get("CYBERLLM_LOCAL_DIR")
    if local:
        root = Path(local)
        return {
            "model": root / "checkpoints/350m_sft_best.pt",
            "config": root / "configs/model_350m.yaml",
            "tokenizer": root / "tokenizer/cybersec_tokenizer.model",
        }
    from huggingface_hub import hf_hub_download
    return {
        "model": hf_hub_download(MODEL_REPO, MODEL_FILE),
        "config": (Path(__file__).parent / CONFIG_FILE) if CONFIG_FILE
                  else hf_hub_download(MODEL_REPO, "config.yaml"),
        "tokenizer": hf_hub_download(TOKENIZER_REPO, "cybersec_tokenizer.model"),
    }


def load_model() -> None:
    global model, sp, token_map, load_error
    import sentencepiece as spm

    try:
        torch.set_num_threads(NUM_THREADS)
        paths = _resolve_files()

        sp_local = spm.SentencePieceProcessor(model_file=str(paths["tokenizer"]))
        vocab_size = sp_local.get_piece_size()
        tm = {
            "<|system|>": vocab_size - 10, "<|user|>": vocab_size - 9,
            "<|assistant|>": vocab_size - 8, "<|end|>": vocab_size - 7,
        }
        for t in tm:
            tid = sp_local.piece_to_id(t)
            if tid != sp_local.unk_id():
                tm[t] = tid

        config = ModelConfig.from_yaml(str(paths["config"]))
        m = CyberLLM(config)
        m.load_state_dict(torch.load(paths["model"], map_location="cpu", weights_only=False, mmap=True), assign=True)
        if getattr(config, "tie_word_embeddings", True):
            m.lm_head.weight = m.token_embedding.weight  # assign=True unties them
        m.float().eval()

        sp, token_map, model = sp_local, tm, m
        print(f"Model loaded: {sum(p.numel() for p in m.parameters())/1e6:.1f}M params, "
              f"{NUM_THREADS} threads, {len(BANNED_IDS)} blocked token IDs", flush=True)
    except Exception as e:  # surface via /api/health instead of dying silently
        load_error = f"{type(e).__name__}: {e}"
        print(f"Model load FAILED: {load_error}", flush=True)


def generate(prompt: str, system_prompt: str | None = None, max_tokens: int = 200,
             temperature: float = 0.7, top_k: int = 40, top_p: float = 0.9,
             rep_penalty: float = 1.3) -> str:
    """Custom sampling loop (same sampling as web/app.py) using the model's
    KV cache, plus a wall-clock budget so slow CPU generation never exceeds
    the request timeout."""
    sys_p = system_prompt or SYSTEM_PROMPT
    tokens = [token_map["<|system|>"]] + sp.encode(sys_p) + [token_map["<|end|>"]]
    tokens += [token_map["<|user|>"]] + sp.encode(prompt) + [token_map["<|end|>"]]
    tokens += [token_map["<|assistant|>"]]
    end_id, eos_id = token_map["<|end|>"], sp.eos_id()
    special_ids = set(token_map.values())
    deadline = time.time() + TIME_BUDGET_S

    max_ctx = min(2048, model.config.max_position_embeddings)
    tokens = tokens[-(max_ctx - max_tokens):]
    generated = list(tokens)

    with model_lock, torch.inference_mode():
        # KV cache: the prompt is processed once, then each step feeds only
        # the newest token instead of re-running the whole sequence.
        caches = [KVCache(1, len(tokens) + max_tokens, model.config.num_kv_heads,
                          model.config.head_dim, torch.device("cpu"), torch.float32)
                  for _ in range(model.config.num_layers)]
        logits, _ = model(torch.tensor([tokens], dtype=torch.long), kv_caches=caches)
        banned = torch.tensor(BANNED_IDS, dtype=torch.long) if BANNED_IDS else None
        for _ in range(max_tokens):
            if time.time() > deadline:
                break
            nl = logits[0, -1].float().clone()
            if banned is not None:
                nl[banned] = float("-inf")
            if rep_penalty != 1.0:
                for tid in set(generated[-50:]):
                    if nl[tid] > 0: nl[tid] /= rep_penalty
                    else: nl[tid] *= rep_penalty
            nl /= temperature
            topk_vals, topk_idx = torch.topk(nl, min(top_k, nl.size(-1)))
            mask = torch.full_like(nl, float("-inf"))
            mask.scatter_(0, topk_idx, topk_vals)
            probs = torch.softmax(mask, dim=-1)
            sp2, si = torch.sort(probs, descending=True)
            cum = torch.cumsum(sp2, dim=0)
            sp2[(cum - sp2) >= top_p] = 0
            sp2 /= sp2.sum()
            nt = si[torch.multinomial(sp2, 1)].item()
            if nt == end_id or nt == eos_id:
                break
            generated.append(nt)
            logits, _ = model(torch.tensor([[nt]], dtype=torch.long), kv_caches=caches)

    new_tokens = [t for t in generated[len(tokens):] if t not in special_ids]
    return sp.decode(new_tokens).strip().lstrip(":-– ").strip()


def _not_ready() -> JSONResponse:
    detail = load_error or "Model still loading — try again in a minute"
    return JSONResponse({"error": detail}, status_code=503)


@app.post("/api/chat")
async def chat(request: Request):
    body = await request.json()
    msg = (body.get("message") or "").strip()
    if not msg:
        return JSONResponse({"error": "Empty"}, status_code=400)
    if model is None:
        return _not_ready()
    start = time.time()
    max_tokens = min(int(body.get("max_tokens", 200)), 300)
    r = await run_in_threadpool(generate, msg, max_tokens=max_tokens)
    return {"response": r, "time": round(time.time() - start, 2)}


@app.post("/api/analyze")
async def analyze(request: Request):
    body = await request.json()
    a = body.get("alert", {})
    prompt = (
        f"Analyze this security alert:\n"
        f"Alert: {a.get('title','?')}\nSeverity: {a.get('severity','?')}\n"
        f"Source: {a.get('source','?')}\nSource IP: {a.get('src_ip','?')}\n"
        f"Dest IP: {a.get('dst_ip','?')}\nHost: {a.get('hostname','?')}\n"
        f"User: {a.get('user','?')}\nLog: {a.get('raw_log','?')}\n\n"
        f"Explain: what happened, why it is dangerous, and recommended actions."
    )
    sys_p = ("You are CyberLLM, a SOC analyst assistant. Analyze alerts with clear, "
             "actionable threat assessments. Be concise and technical.")
    if model is None:
        return _not_ready()
    start = time.time()
    r = await run_in_threadpool(generate, prompt, system_prompt=sys_p, max_tokens=300, temperature=0.6)
    return {"analysis": r, "time": round(time.time() - start, 2)}


@app.post("/api/playbook")
async def playbook(request: Request):
    body = await request.json()
    a = body.get("alert", {})
    prompt = (
        f"Generate a step-by-step incident response playbook for:\n"
        f"Alert: {a.get('title','?')}\nSeverity: {a.get('severity','?')}\n\n"
        f"Provide numbered steps for containment, investigation, eradication, recovery."
    )
    sys_p = ("You are CyberLLM, a SOC analyst assistant. Generate clear numbered "
             "incident response playbooks with specific, actionable steps.")
    if model is None:
        return _not_ready()
    start = time.time()
    r = await run_in_threadpool(generate, prompt, system_prompt=sys_p, max_tokens=300, temperature=0.6)
    return {"playbook": r, "time": round(time.time() - start, 2)}


@app.post("/api/alert-chat")
async def alert_chat(request: Request):
    body = await request.json()
    msg = (body.get("message") or "").strip()
    a = body.get("alert", {})
    prompt = (
        f"Context — you are helping investigate this alert:\n"
        f"Alert: {a.get('title','?')}\nSource IP: {a.get('src_ip','?')}\n"
        f"Host: {a.get('hostname','?')}\n\nAnalyst asks: {msg}"
    )
    sys_p = ("You are CyberLLM, a SOC analyst assistant. Answer investigation "
             "questions about the current alert. Be specific and actionable.")
    if model is None:
        return _not_ready()
    start = time.time()
    r = await run_in_threadpool(generate, prompt, system_prompt=sys_p, max_tokens=250, temperature=0.7)
    return {"response": r, "time": round(time.time() - start, 2)}


@app.get("/api/health")
async def health():
    return {
        "status": "ok" if model is not None else ("error" if load_error else "loading"),
        "model_loaded": model is not None,
        "model": f"{MODEL_REPO}/{MODEL_FILE}",
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1) if model is not None else None,
        "device": "cpu",
    }


@app.get("/", response_class=HTMLResponse)
async def index():
    state = "✅" if model is not None else ("❌" if load_error else "⏳ loading")
    params = f"{sum(p.numel() for p in model.parameters())/1e6:.1f}" if model else "—"
    return f"""<!DOCTYPE html><html><head><title>CyberLLM API</title>
<style>body{{font-family:system-ui;background:#0a0a0f;color:#e0e0e8;display:flex;align-items:center;justify-content:center;height:100vh;margin:0}}
h1{{color:#00ff88}}p{{color:#666;font-size:14px}}code{{background:#1a1a26;padding:3px 7px;border-radius:4px;color:#00cc6a}}
a{{color:#00cc6a}}</style></head>
<body><div style="text-align:center"><h1>CyberLLM API {state}</h1>
<p>{params}M parameters on CPU (fp32) — trained from scratch</p>
<p style="margin-top:16px"><code>POST /api/chat</code> · <code>POST /api/analyze</code> · <code>POST /api/playbook</code> · <code>POST /api/alert-chat</code></p>
<p style="margin-top:12px"><a href="https://www.omkarthombre.com/cyberllm/">Open the SOC Dashboard →</a></p></div></body></html>"""


threading.Thread(target=load_model, daemon=True).start()
