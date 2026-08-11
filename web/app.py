#!/usr/bin/env python3
"""
CyberLLM — API Server + SOC Assistant Backend

Usage:
    pip install flask flask-cors
    python web/app.py

Endpoints:
    POST /api/chat          — General Q&A
    POST /api/analyze       — Analyze security alert
    POST /api/playbook      — Generate IR playbook
    POST /api/alert-chat    — Chat about specific alert
    GET  /api/health        — Health check
"""

import argparse
import json
import sys
import time
import threading
from pathlib import Path

from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.config import ModelConfig
from model.transformer import CyberLLM

app = Flask(__name__)
CORS(app)

model = None
sp = None
token_map = None
device = None
model_lock = threading.Lock()

SYSTEM_PROMPT = (
    "You are CyberLLM, a cybersecurity assistant specialized in threat analysis, "
    "incident response, vulnerability assessment, detection engineering, and security "
    "architecture. You provide accurate, actionable security guidance."
)

def load_model(model_path, config_path, tokenizer_path):
    global model, sp, token_map, device
    import sentencepiece as spm

    if torch.cuda.is_available(): device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available(): device = "mps"
    else: device = "cpu"
    print(f"  Device: {device}")

    sp = spm.SentencePieceProcessor(model_file=tokenizer_path)
    vocab_size = sp.get_piece_size()
    token_map = {
        "<|system|>": vocab_size - 10, "<|user|>": vocab_size - 9,
        "<|assistant|>": vocab_size - 8, "<|end|>": vocab_size - 7,
    }
    for t in token_map:
        tid = sp.piece_to_id(t)
        if tid != sp.unk_id(): token_map[t] = tid

    config = ModelConfig.from_yaml(config_path)
    model = CyberLLM(config)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=False))
    model.to(device).eval()
    print(f"  Model: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params ✅")


def generate(prompt, system_prompt=None, max_tokens=300, temperature=0.5,
             top_k=40, top_p=0.9, rep_penalty=1.3):
    sys_p = system_prompt or SYSTEM_PROMPT
    tokens = [token_map["<|system|>"]] + sp.encode(sys_p) + [token_map["<|end|>"]]
    tokens += [token_map["<|user|>"]] + sp.encode(prompt) + [token_map["<|end|>"]]
    tokens += [token_map["<|assistant|>"]]
    generated = list(tokens)
    end_id, eos_id = token_map["<|end|>"], sp.eos_id()
    special_ids = set(token_map.values())

    with model_lock:
        for _ in range(max_tokens):
            x = torch.tensor([generated[-2048:]], dtype=torch.long, device=device)
            with torch.no_grad():
                logits, _ = model(x)
            nl = logits[0, -1].float()
            if rep_penalty != 1.0:
                for tid in set(generated[-50:]):
                    if nl[tid] > 0: nl[tid] /= rep_penalty
                    else: nl[tid] *= rep_penalty
            nl /= temperature
            topk_vals, topk_idx = torch.topk(nl, min(top_k, nl.size(-1)))
            mask = torch.full_like(nl, float('-inf'))
            mask.scatter_(0, topk_idx, topk_vals)
            probs = torch.softmax(mask, dim=-1)
            sp2, si = torch.sort(probs, descending=True)
            cum = torch.cumsum(sp2, dim=0)
            sp2[(cum - sp2) >= top_p] = 0
            sp2 /= sp2.sum()
            nt = si[torch.multinomial(sp2, 1)].item()
            if nt == end_id or nt == eos_id: break
            generated.append(nt)

    new_tokens = [t for t in generated[len(tokens):] if t not in special_ids]
    # Render any residual (double-)escaped "\n" text as real newlines.
    return sp.decode(new_tokens).replace("\\\\n", "\n").replace("\\n", "\n").strip()


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route("/api/chat", methods=["POST"])
def chat():
    msg = request.json.get("message", "").strip()
    if not msg: return jsonify({"error": "Empty"})
    if not model: return jsonify({"error": "Model not loaded"})
    start = time.time()
    r = generate(msg, max_tokens=request.json.get("max_tokens", 300))
    return jsonify({"response": r, "time": round(time.time() - start, 2)})


@app.route("/api/analyze", methods=["POST"])
def analyze():
    a = request.json.get("alert", {})
    prompt = (
        f"Analyze this security alert:\n"
        f"Alert: {a.get('title','?')}\nSeverity: {a.get('severity','?')}\n"
        f"Source: {a.get('source','?')}\nSource IP: {a.get('src_ip','?')}\n"
        f"Dest IP: {a.get('dst_ip','?')}\nHost: {a.get('hostname','?')}\n"
        f"User: {a.get('user','?')}\nLog: {a.get('raw_log','?')}\n\n"
        f"Explain: what happened, why it is dangerous, and recommended actions."
    )
    sys = ("You are CyberLLM, a SOC analyst assistant. Analyze alerts with clear, "
           "actionable threat assessments. Be concise and technical.")
    if not model: return jsonify({"error": "Model not loaded"})
    start = time.time()
    r = generate(prompt, system_prompt=sys, max_tokens=400, temperature=0.5)
    return jsonify({"analysis": r, "time": round(time.time() - start, 2)})


@app.route("/api/playbook", methods=["POST"])
def playbook():
    a = request.json.get("alert", {})
    prompt = (
        f"Generate a step-by-step incident response playbook for:\n"
        f"Alert: {a.get('title','?')}\nSeverity: {a.get('severity','?')}\n\n"
        f"Provide numbered steps for containment, investigation, eradication, recovery."
    )
    sys = ("You are CyberLLM, a SOC analyst assistant. Generate clear numbered "
           "incident response playbooks with specific, actionable steps.")
    if not model: return jsonify({"error": "Model not loaded"})
    start = time.time()
    r = generate(prompt, system_prompt=sys, max_tokens=400, temperature=0.5)
    return jsonify({"playbook": r, "time": round(time.time() - start, 2)})


@app.route("/api/alert-chat", methods=["POST"])
def alert_chat():
    msg = request.json.get("message", "").strip()
    a = request.json.get("alert", {})
    prompt = (
        f"Context — you are helping investigate this alert:\n"
        f"Alert: {a.get('title','?')}\nSource IP: {a.get('src_ip','?')}\n"
        f"Host: {a.get('hostname','?')}\n\nAnalyst asks: {msg}"
    )
    sys = ("You are CyberLLM, a SOC analyst assistant. Answer investigation "
           "questions about the current alert. Be specific and actionable.")
    if not model: return jsonify({"error": "Model not loaded"})
    start = time.time()
    r = generate(prompt, system_prompt=sys, max_tokens=300, temperature=0.5)
    return jsonify({"response": r, "time": round(time.time() - start, 2)})


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None, "device": device})


@app.route("/")
def index():
    return render_template_string("""<!DOCTYPE html><html><head><title>CyberLLM API</title>
<style>body{font-family:system-ui;background:#0a0a0f;color:#e0e0e8;display:flex;align-items:center;justify-content:center;height:100vh;margin:0}
h1{color:#00ff88}p{color:#666;font-size:14px}code{background:#1a1a26;padding:3px 7px;border-radius:4px;color:#00cc6a}</style></head>
<body><div style="text-align:center"><h1>CyberLLM API ✅</h1>
<p>{{ params }}M parameters on {{ device }}</p>
<p style="margin-top:16px"><code>POST /api/chat</code> · <code>POST /api/analyze</code> · <code>POST /api/playbook</code> · <code>POST /api/alert-chat</code></p>
<p style="margin-top:12px;color:#333">SOC Dashboard connects automatically</p></div></body></html>""",
    device=device or "—", params=f"{sum(p.numel() for p in model.parameters())/1e6:.1f}" if model else "—")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="checkpoints/350m_sft_best.pt")
    parser.add_argument("--config", default="configs/model_350m.yaml")
    parser.add_argument("--tokenizer", default="tokenizer/cybersec_tokenizer.model")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    mp = args.model
    if not Path(mp).exists():
        for alt in ["checkpoints/350m_sft_best.pt", "checkpoints/sft/best/model.pt", "checkpoints/final_model/model.pt"]:
            if Path(alt).exists(): mp = alt; break
        else: print(f"  ❌ Model not found: {args.model}"); return

    print("\n  CyberLLM API Server\n")
    load_model(mp, args.config, args.tokenizer)
    print(f"\n  🌐 http://localhost:{args.port}")
    print(f"  📡 SOC Dashboard connects here\n")
    app.run(host="127.0.0.1", port=args.port, debug=False)

if __name__ == "__main__":
    main()
