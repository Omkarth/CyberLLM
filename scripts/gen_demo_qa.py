#!/usr/bin/env python3
"""Generate pre-computed demo Q&A for the SOC dashboard chat tab.

Runs the real 350M model locally (MPS if available) with the same custom
sampling loop as web/app.py, so demo-mode answers are authentic model outputs.
Writes cyberllm-soc/src/demo_qa.json.
"""

import json
import sys
import time
from pathlib import Path

import torch
import sentencepiece as spm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.config import ModelConfig
from model.transformer import CyberLLM

SYSTEM_PROMPT = (
    "You are CyberLLM, a cybersecurity assistant specialized in threat analysis, "
    "incident response, vulnerability assessment, detection engineering, and security "
    "architecture. You provide accurate, actionable security guidance."
)

# (question, keywords for demo-mode matching)
QUESTIONS = [
    ("What is SQL injection and how do I prevent it?", ["sql", "injection", "sqli"]),
    ("What is cross-site scripting (XSS)?", ["xss", "cross-site", "cross site", "scripting"]),
    ("How does ransomware work and how do organizations defend against it?", ["ransomware", "ransom"]),
    ("What are the phases of incident response?", ["incident response", "incident", " ir ", "phases"]),
    ("What is the MITRE ATT&CK framework?", ["mitre", "att&ck", "attack framework"]),
    ("What is zero trust architecture?", ["zero trust", "zerotrust"]),
    ("How do I detect and prevent phishing attacks?", ["phishing", "phish", "spearphish"]),
    ("What is privilege escalation?", ["privilege", "escalation", "privesc"]),
    ("What is lateral movement and how do I detect it?", ["lateral", "movement"]),
    ("What is DNS tunneling?", ["dns", "tunneling", "tunnel"]),
    ("What is Kerberoasting and how do I detect it?", ["kerberoast", "kerberos", "tgs"]),
    ("What is a buffer overflow attack?", ["buffer", "overflow"]),
    ("What is a DDoS attack and how do I mitigate it?", ["ddos", "denial of service", "dos attack"]),
    ("What is social engineering?", ["social engineering", "pretexting"]),
    ("What is network segmentation and why does it matter?", ["segmentation", "segment", "vlan"]),
    ("What is a SIEM and how is it used in a SOC?", ["siem", "splunk", "log management"]),
    ("What is EDR and how does it differ from antivirus?", ["edr", "endpoint detection", "antivirus"]),
    ("What is vulnerability scanning?", ["vulnerability", "scanning", "scanner", "nessus"]),
    ("Why is patch management important?", ["patch", "patching", "updates"]),
    ("What is penetration testing?", ["penetration", "pentest", "pen test"]),
    ("What is threat hunting?", ["threat hunting", "hunting", "hunt"]),
    ("What is malware analysis?", ["malware analysis", "malware", "reverse engineering"]),
]


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    sp = spm.SentencePieceProcessor(
        model_file=str(PROJECT_ROOT / "tokenizer/cybersec_tokenizer.model"))
    vocab_size = sp.get_piece_size()
    token_map = {
        "<|system|>": vocab_size - 10, "<|user|>": vocab_size - 9,
        "<|assistant|>": vocab_size - 8, "<|end|>": vocab_size - 7,
    }
    config = ModelConfig.from_yaml(str(PROJECT_ROOT / "configs/model_350m.yaml"))
    model = CyberLLM(config)
    model.load_state_dict(torch.load(
        PROJECT_ROOT / "checkpoints/350m_sft_best.pt",
        map_location="cpu", weights_only=False))
    model.to(device).eval()
    print(f"loaded on {device}", flush=True)

    def generate(prompt: str, max_tokens: int = 220, temperature: float = 0.7,
                 top_k: int = 40, top_p: float = 0.9, rep_penalty: float = 1.3) -> str:
        tokens = [token_map["<|system|>"]] + sp.encode(SYSTEM_PROMPT) + [token_map["<|end|>"]]
        tokens += [token_map["<|user|>"]] + sp.encode(prompt) + [token_map["<|end|>"]]
        tokens += [token_map["<|assistant|>"]]
        generated = list(tokens)
        end_id, eos_id = token_map["<|end|>"], sp.eos_id()
        special_ids = set(token_map.values())
        for _ in range(max_tokens):
            x = torch.tensor([generated[-2048:]], dtype=torch.long, device=device)
            with torch.no_grad():
                logits, _ = model(x)
            nl = logits[0, -1].float()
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
        new = [t for t in generated[len(tokens):] if t not in special_ids]
        return sp.decode(new).strip()

    out = []
    for i, (q, kw) in enumerate(QUESTIONS):
        t0 = time.time()
        a = generate(q)
        print(f"[{i+1}/{len(QUESTIONS)}] {q[:50]}... ({time.time()-t0:.0f}s, {len(a)} chars)", flush=True)
        out.append({"question": q, "keywords": kw, "answer": a})

    dest = PROJECT_ROOT / "cyberllm-soc/src/demo_qa.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
