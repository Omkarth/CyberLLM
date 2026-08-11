#!/usr/bin/env python3
"""
Regenerate the Vercel demo Q&A answers (cyberllm-soc/src/demo_qa.json) using a
CyberLLM checkpoint. Questions and keywords are preserved; only answers change.

Usage:
    python scripts/gen_demo_qa.py --model checkpoints/sft_v5/best/model.pt
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys, json, argparse, time
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from model.config import ModelConfig
from model.transformer import CyberLLM
from training.chat import setup_tokenizer, generate_response

DEMO_JSON = PROJECT_ROOT / "cyberllm-soc" / "src" / "demo_qa.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/sft_v5/best/model.pt")
    ap.add_argument("--config", default="configs/model_350m.yaml")
    ap.add_argument("--tokenizer", default="tokenizer/cybersec_tokenizer.model")
    ap.add_argument("--max-tokens", type=int, default=260)
    ap.add_argument("--temperature", type=float, default=0.6)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sp, token_map = setup_tokenizer(args.tokenizer)
    config = ModelConfig.from_yaml(args.config)
    model = CyberLLM(config)
    model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=False))
    model = model.to(device).eval()

    data = json.load(open(DEMO_JSON, encoding="utf-8"))
    print(f"Regenerating {len(data)} demo answers with {args.model} on {device}\n")

    for i, item in enumerate(data, 1):
        q = item["question"]
        t0 = time.time()
        ans = generate_response(
            model, sp, token_map, q,
            max_new_tokens=args.max_tokens, temperature=args.temperature, device=device,
        )
        item["answer"] = ans
        print(f"[{i}/{len(data)}] {q}  ({len(ans.split())} words, {time.time()-t0:.1f}s)")

    with open(DEMO_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\nWrote {DEMO_JSON}")


if __name__ == "__main__":
    main()
