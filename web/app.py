#!/usr/bin/env python3
"""
CyberLLM — Local Web Interface

Runs the CyberLLM model locally on your Mac with a clean web UI.
No cloud, no API keys, no cost.

Usage:
    python web/app.py
    # Open http://localhost:5000

    python web/app.py --port 8080
    python web/app.py --model checkpoints/350m_sft_best.pt
"""

import argparse
import json
import sys
import time
import threading
from pathlib import Path

from flask import Flask, request, jsonify, render_template_string
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.config import ModelConfig
from model.transformer import CyberLLM

# ─── Global State ────────────────────────────────────────────────────────────

app = Flask(__name__)
model = None
sp = None
token_map = None
device = None
model_lock = threading.Lock()

SYSTEM_PROMPT = (
    "You are CyberLLM, a cybersecurity assistant specialized in threat analysis, "
    "incident response, vulnerability assessment, detection engineering, and security "
    "architecture. You provide accurate, actionable security guidance focused on "
    "defensive security. You do not provide working exploit code or offensive tools."
)

# ─── Model Loading ───────────────────────────────────────────────────────────

def load_model(model_path: str, config_path: str, tokenizer_path: str):
    global model, sp, token_map, device
    
    import sentencepiece as spm
    
    # Device
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    
    print(f"  Device: {device}")
    
    # Tokenizer
    sp = spm.SentencePieceProcessor(model_file=tokenizer_path)
    vocab_size = sp.get_piece_size()
    token_map = {
        "<|system|>": vocab_size - 10,
        "<|user|>": vocab_size - 9,
        "<|assistant|>": vocab_size - 8,
        "<|end|>": vocab_size - 7,
    }
    for token in token_map:
        tid = sp.piece_to_id(token)
        if tid != sp.unk_id():
            token_map[token] = tid
    
    print(f"  Tokenizer: {vocab_size:,} vocab")
    
    # Model
    config = ModelConfig.from_yaml(config_path)
    model = CyberLLM(config)
    state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Model: {param_count:.1f}M parameters")
    print(f"  ✅ Ready!")


def generate(prompt: str, max_tokens=300, temperature=0.7, top_k=40, top_p=0.9, rep_penalty=1.3):
    """Generate response using working sampling loop."""
    # Build prompt tokens
    tokens = []
    tokens.append(token_map["<|system|>"])
    tokens.extend(sp.encode(SYSTEM_PROMPT))
    tokens.append(token_map["<|end|>"])
    tokens.append(token_map["<|user|>"])
    tokens.extend(sp.encode(prompt))
    tokens.append(token_map["<|end|>"])
    tokens.append(token_map["<|assistant|>"])
    
    generated = list(tokens)
    end_id = token_map["<|end|>"]
    eos_id = sp.eos_id()
    special_ids = set(token_map.values())
    
    with model_lock:
        for _ in range(max_tokens):
            x = torch.tensor([generated[-2048:]], dtype=torch.long, device=device)
            with torch.no_grad():
                logits, _ = model(x)
            
            nl = logits[0, -1].float()
            
            # Repetition penalty
            if rep_penalty != 1.0:
                for tid in set(generated[-50:]):
                    if nl[tid] > 0:
                        nl[tid] /= rep_penalty
                    else:
                        nl[tid] *= rep_penalty
            
            nl /= temperature
            
            # Top-k
            topk_vals, topk_idx = torch.topk(nl, min(top_k, nl.size(-1)))
            mask = torch.full_like(nl, float('-inf'))
            mask.scatter_(0, topk_idx, topk_vals)
            
            # Top-p
            probs = torch.softmax(mask, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cumsum = torch.cumsum(sorted_probs, dim=0)
            cutoff = (cumsum - sorted_probs) >= top_p
            sorted_probs[cutoff] = 0
            sorted_probs /= sorted_probs.sum()
            
            next_token = sorted_idx[torch.multinomial(sorted_probs, 1)].item()
            
            if next_token == end_id or next_token == eos_id:
                break
            generated.append(next_token)
    
    new_tokens = generated[len(tokens):]
    new_tokens = [t for t in new_tokens if t not in special_ids]
    return sp.decode(new_tokens).strip()


# ─── Web Routes ──────────────────────────────────────────────────────────────

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CyberLLM</title>
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=Space+Grotesk:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg: #0a0a0f;
            --surface: #12121a;
            --surface2: #1a1a26;
            --border: #2a2a3a;
            --text: #e0e0e8;
            --text-dim: #8888a0;
            --accent: #00ff88;
            --accent-dim: #00cc6a;
            --danger: #ff4444;
            --user-bg: #1a1a2e;
            --bot-bg: #0d1a0f;
        }
        
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            font-family: 'Space Grotesk', sans-serif;
            background: var(--bg);
            color: var(--text);
            height: 100vh;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }
        
        /* Header */
        .header {
            padding: 16px 24px;
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: var(--surface);
        }
        
        .logo {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        
        .logo-icon {
            width: 36px;
            height: 36px;
            background: var(--accent);
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 18px;
            color: #000;
            font-weight: 700;
        }
        
        .logo-text {
            font-size: 20px;
            font-weight: 700;
            color: var(--accent);
            letter-spacing: -0.5px;
        }
        
        .logo-sub {
            font-size: 12px;
            color: var(--text-dim);
            font-family: 'JetBrains Mono', monospace;
        }
        
        .status {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 12px;
            color: var(--text-dim);
            font-family: 'JetBrains Mono', monospace;
        }
        
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--accent);
            animation: pulse 2s infinite;
        }
        
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.4; }
        }
        
        /* Chat Area */
        .chat-area {
            flex: 1;
            overflow-y: auto;
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }
        
        .welcome {
            text-align: center;
            padding: 60px 20px;
            max-width: 600px;
            margin: 0 auto;
        }
        
        .welcome h2 {
            font-size: 28px;
            font-weight: 700;
            margin-bottom: 12px;
            color: var(--accent);
        }
        
        .welcome p {
            color: var(--text-dim);
            line-height: 1.6;
            margin-bottom: 24px;
        }
        
        .suggestions {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            max-width: 500px;
            margin: 0 auto;
        }
        
        .suggestion {
            background: var(--surface2);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 14px;
            cursor: pointer;
            font-size: 13px;
            color: var(--text-dim);
            text-align: left;
            transition: all 0.2s;
            font-family: 'Space Grotesk', sans-serif;
        }
        
        .suggestion:hover {
            border-color: var(--accent);
            color: var(--text);
            background: var(--surface);
        }
        
        /* Messages */
        .message {
            max-width: 780px;
            width: 100%;
            margin: 0 auto;
            display: flex;
            gap: 12px;
            animation: fadeIn 0.3s ease;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .message-avatar {
            width: 32px;
            height: 32px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 14px;
            font-weight: 700;
            flex-shrink: 0;
            margin-top: 2px;
        }
        
        .message-user .message-avatar {
            background: #2a2a4a;
            color: #8888cc;
        }
        
        .message-bot .message-avatar {
            background: #0a2a0f;
            color: var(--accent);
            border: 1px solid #1a3a1f;
        }
        
        .message-content {
            flex: 1;
            line-height: 1.7;
            font-size: 15px;
        }
        
        .message-user .message-content {
            color: var(--text);
        }
        
        .message-bot .message-content {
            color: #c0d8c8;
            font-family: 'JetBrains Mono', monospace;
            font-size: 13.5px;
        }
        
        .message-meta {
            font-size: 11px;
            color: var(--text-dim);
            margin-top: 6px;
            font-family: 'JetBrains Mono', monospace;
        }
        
        .typing {
            display: inline-flex;
            gap: 4px;
            padding: 4px 0;
        }
        
        .typing span {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: var(--accent);
            animation: bounce 1.4s infinite;
        }
        
        .typing span:nth-child(2) { animation-delay: 0.2s; }
        .typing span:nth-child(3) { animation-delay: 0.4s; }
        
        @keyframes bounce {
            0%, 80%, 100% { transform: translateY(0); }
            40% { transform: translateY(-8px); }
        }
        
        /* Input Area */
        .input-area {
            padding: 16px 24px 24px;
            border-top: 1px solid var(--border);
            background: var(--surface);
        }
        
        .input-wrapper {
            max-width: 780px;
            margin: 0 auto;
            display: flex;
            gap: 10px;
            align-items: flex-end;
        }
        
        .input-box {
            flex: 1;
            background: var(--surface2);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 14px 18px;
            color: var(--text);
            font-size: 15px;
            font-family: 'Space Grotesk', sans-serif;
            outline: none;
            resize: none;
            min-height: 48px;
            max-height: 120px;
            transition: border-color 0.2s;
        }
        
        .input-box:focus {
            border-color: var(--accent);
        }
        
        .input-box::placeholder {
            color: var(--text-dim);
        }
        
        .send-btn {
            width: 48px;
            height: 48px;
            border-radius: 12px;
            background: var(--accent);
            border: none;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.2s;
            flex-shrink: 0;
        }
        
        .send-btn:hover {
            background: var(--accent-dim);
            transform: scale(1.05);
        }
        
        .send-btn:disabled {
            opacity: 0.3;
            cursor: not-allowed;
            transform: none;
        }
        
        .send-btn svg {
            width: 20px;
            height: 20px;
            fill: #000;
        }
        
        .footer-info {
            max-width: 780px;
            margin: 8px auto 0;
            font-size: 11px;
            color: var(--text-dim);
            font-family: 'JetBrains Mono', monospace;
            text-align: center;
        }
        
        /* Scrollbar */
        .chat-area::-webkit-scrollbar { width: 6px; }
        .chat-area::-webkit-scrollbar-track { background: transparent; }
        .chat-area::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
    </style>
</head>
<body>
    <div class="header">
        <div class="logo">
            <div class="logo-icon">C</div>
            <div>
                <div class="logo-text">CyberLLM</div>
                <div class="logo-sub">350M parameter security model</div>
            </div>
        </div>
        <div class="status">
            <div class="status-dot"></div>
            <span id="statusText">Running locally on {{ device }}</span>
        </div>
    </div>
    
    <div class="chat-area" id="chatArea">
        <div class="welcome" id="welcome">
            <h2>CyberLLM</h2>
            <p>A domain-specific cybersecurity LLM built from scratch.<br>
            Trained on 5B tokens of security data including MITRE ATT&CK,<br>
            NVD CVEs, NIST standards, and security research.</p>
            <div class="suggestions">
                <div class="suggestion" onclick="askQuestion('What is SQL injection and how do I prevent it?')">
                    What is SQL injection and how do I prevent it?
                </div>
                <div class="suggestion" onclick="askQuestion('How do I respond to a ransomware incident?')">
                    How do I respond to a ransomware incident?
                </div>
                <div class="suggestion" onclick="askQuestion('Explain zero trust architecture')">
                    Explain zero trust architecture
                </div>
                <div class="suggestion" onclick="askQuestion('What are the steps in incident response?')">
                    What are the steps in incident response?
                </div>
            </div>
        </div>
    </div>
    
    <div class="input-area">
        <div class="input-wrapper">
            <textarea class="input-box" id="userInput" 
                placeholder="Ask a cybersecurity question..." 
                rows="1"
                onkeydown="handleKey(event)"
                oninput="autoResize(this)"></textarea>
            <button class="send-btn" id="sendBtn" onclick="sendMessage()">
                <svg viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>
            </button>
        </div>
        <div class="footer-info">
            Built from scratch — custom tokenizer, transformer architecture, pretrained on cybersecurity data
        </div>
    </div>

    <script>
        const chatArea = document.getElementById('chatArea');
        const userInput = document.getElementById('userInput');
        const sendBtn = document.getElementById('sendBtn');
        const welcome = document.getElementById('welcome');
        let isGenerating = false;
        
        function autoResize(el) {
            el.style.height = 'auto';
            el.style.height = Math.min(el.scrollHeight, 120) + 'px';
        }
        
        function handleKey(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        }
        
        function askQuestion(q) {
            userInput.value = q;
            sendMessage();
        }
        
        function addMessage(role, content, meta = '') {
            if (welcome) welcome.style.display = 'none';
            
            const div = document.createElement('div');
            div.className = `message message-${role}`;
            
            const avatar = role === 'user' ? 'Y' : 'C';
            
            div.innerHTML = `
                <div class="message-avatar">${avatar}</div>
                <div>
                    <div class="message-content">${content}</div>
                    ${meta ? `<div class="message-meta">${meta}</div>` : ''}
                </div>
            `;
            
            chatArea.appendChild(div);
            chatArea.scrollTop = chatArea.scrollHeight;
            return div;
        }
        
        function addTyping() {
            const div = addMessage('bot', '<div class="typing"><span></span><span></span><span></span></div>');
            div.id = 'typingIndicator';
            return div;
        }
        
        async function sendMessage() {
            const text = userInput.value.trim();
            if (!text || isGenerating) return;
            
            isGenerating = true;
            sendBtn.disabled = true;
            userInput.value = '';
            userInput.style.height = 'auto';
            
            addMessage('user', text);
            const typing = addTyping();
            
            try {
                const start = Date.now();
                const res = await fetch('/api/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: text })
                });
                
                const data = await res.json();
                const elapsed = ((Date.now() - start) / 1000).toFixed(1);
                
                typing.remove();
                
                if (data.error) {
                    addMessage('bot', `Error: ${data.error}`);
                } else {
                    addMessage('bot', data.response, `${elapsed}s`);
                }
            } catch (err) {
                typing.remove();
                addMessage('bot', `Connection error: ${err.message}`);
            }
            
            isGenerating = false;
            sendBtn.disabled = false;
            userInput.focus();
        }
        
        userInput.focus();
    </script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_PAGE, device=device or "cpu")

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.json
    message = data.get("message", "").strip()
    
    if not message:
        return jsonify({"error": "Empty message"})
    
    if model is None:
        return jsonify({"error": "Model not loaded"})
    
    try:
        start = time.time()
        response = generate(
            message,
            max_tokens=data.get("max_tokens", 300),
            temperature=data.get("temperature", 0.7),
        )
        elapsed = time.time() - start
        
        return jsonify({
            "response": response,
            "time": round(elapsed, 2),
        })
    except Exception as e:
        return jsonify({"error": str(e)})

@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "device": device,
    })


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CyberLLM Web Interface")
    parser.add_argument("--model", default="checkpoints/350m_sft_best.pt")
    parser.add_argument("--config", default="configs/model_350m.yaml")
    parser.add_argument("--tokenizer", default="tokenizer/cybersec_tokenizer.model")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    
    # Find model
    model_path = args.model
    if not Path(model_path).exists():
        alternatives = [
            "checkpoints/350m_sft_best.pt",
            "checkpoints/sft/best/model.pt",
            "checkpoints/final_model/model.pt",
            "checkpoints/350m_pretrained.pt",
        ]
        for alt in alternatives:
            if Path(alt).exists():
                model_path = alt
                break
        else:
            print(f"  ❌ Model not found: {args.model}")
            return
    
    print("\n╔════════════════════════════════════════════════════════════╗")
    print("║        CyberLLM — Local Web Interface                   ║")
    print("╚════════════════════════════════════════════════════════════╝\n")
    
    load_model(model_path, args.config, args.tokenizer)
    
    print(f"\n  🌐 Open http://localhost:{args.port}")
    print(f"  Press Ctrl+C to stop\n")
    
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
