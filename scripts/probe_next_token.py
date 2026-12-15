#!/usr/bin/env python3
"""
Teacher-forced probe: feed a correct answer token by token and show, at each step,
the probability and rank of the correct next token plus the model's top 3 guesses.
Shows whether the model itself prefers 'Pen' -> 'ration' over 'Pen' -> 'et'.

Usage:
    python scripts/probe_next_token.py
    python scripts/probe_next_token.py --model checkpoints/1b/sft_best/model.pt --config configs/model_1b.yaml
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys, argparse
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from model.config import ModelConfig
from model.transformer import CyberLLM
import training.chat as chat
from training.chat import setup_tokenizer, build_prompt

SFT_SYSTEM_PROMPT = (
    "You are CyberLLM, a cybersecurity assistant. You provide accurate, "
    "actionable security guidance focused on defensive security."
)

CASES = [
    ("What is penetration testing?", "Penetration testing is a simulated attack"),
    ("How does ransomware work and how do organizations defend against it?",
     "Ransomware is a type of malware that encrypts files"),
    ("What is vulnerability scanning?", "Vulnerability scanning is the process of"),
]


def load_state(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    return {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in obj.items()}


def probe(model, sp, token_map, question, answer, device, chat_template=True):
    if chat_template:
        prefix = build_prompt(sp, token_map, question)
    else:
        prefix = sp.encode(question)
    target = sp.encode(answer)
    ids = torch.tensor([prefix + target], dtype=torch.long, device=device)
    with torch.no_grad():
        logits, _ = model(ids)
    probs = torch.softmax(logits[0].float(), dim=-1)
    start = len(prefix) - 1
    print(f"  {'token':<14}{'p':>7}{'rank':>6}   top-3 predictions")
    for j, tid in enumerate(target):
        p = probs[start + j]
        rank = int((p > p[tid]).sum().item()) + 1
        top = torch.topk(p, 3)
        guesses = ", ".join(f"{sp.id_to_piece(int(i))!r} {v:.2f}" for v, i in zip(top.values, top.indices))
        flag = "  <--" if rank > 1 else ""
        print(f"  {sp.id_to_piece(tid)!r:<14}{p[tid].item():>7.3f}{rank:>6}   {guesses}{flag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/350m_sft_best.pt")
    ap.add_argument("--config", default="configs/model_350m.yaml")
    ap.add_argument("--tokenizer", default="tokenizer/cybersec_tokenizer.model")
    ap.add_argument("--sft-prompt", action="store_true")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if args.sft_prompt:
        chat.SYSTEM_PROMPT = SFT_SYSTEM_PROMPT
    sp, token_map = setup_tokenizer(str(PROJECT_ROOT / args.tokenizer))
    model = CyberLLM(ModelConfig.from_yaml(str(PROJECT_ROOT / args.config)))
    model.load_state_dict(load_state(PROJECT_ROOT / args.model), strict=False)
    model = model.to(device).eval()

    for q, a in CASES:
        print(f"\n=== Q: {q}\n    chat template, target: {a!r}")
        probe(model, sp, token_map, q, a, device, chat_template=True)
        print(f"\n    raw text (no chat template), same target")
        probe(model, sp, token_map, q + "\n", a, device, chat_template=False)


if __name__ == "__main__":
    main()
