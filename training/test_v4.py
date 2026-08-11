#!/usr/bin/env python3
"""Run the standard evaluation prompts against a CyberLLM checkpoint."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys, time, argparse
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from model.config import ModelConfig
from model.transformer import CyberLLM
from training.chat import setup_tokenizer, generate_response

PROMPTS = [
    "What is SQL injection and how do I prevent it?",
    "Explain the MITRE ATT&CK framework in detail",
    "How do I respond to a ransomware incident step by step?",
    "What is Kerberoasting and how do I detect it?",
    "Compare SIEM vs SOAR vs XDR",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/sft_v4/best/model.pt")
    ap.add_argument("--config", default="configs/model_350m.yaml")
    ap.add_argument("--tokenizer", default="tokenizer/cybersec_tokenizer.model")
    ap.add_argument("--max-tokens", type=int, default=420)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sp, token_map = setup_tokenizer(args.tokenizer)
    config = ModelConfig.from_yaml(args.config)
    model = CyberLLM(config)
    state = torch.load(args.model, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model = model.to(device).eval()
    print(f"Model: {args.model} on {device}\n" + "=" * 70)

    for i, q in enumerate(PROMPTS, 1):
        t0 = time.time()
        resp = generate_response(
            model, sp, token_map, q,
            max_new_tokens=args.max_tokens, temperature=args.temperature, device=device,
        )
        dt = time.time() - t0
        print(f"\n[{i}] Q: {q}")
        print(f"    words: {len(resp.split())} | {dt:.1f}s")
        print("-" * 70)
        print(resp)
        print("=" * 70)

if __name__ == "__main__":
    main()
