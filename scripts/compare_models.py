#!/usr/bin/env python3
"""
Side-by-side comparison of CyberLLM checkpoints on the dashboard demo questions.

Reads questions from cyberllm-soc/src/demo_qa.json (read-only; nothing is overwritten),
runs each model once over all questions, and writes eval/compare.md and eval/compare.json.

Usage:
    python scripts/compare_models.py
    python scripts/compare_models.py --limit 8
    python scripts/compare_models.py --m350 checkpoints/sft_v5/best/model.pt

Generation uses chat.py's KV-cache loop. --no-cache re-runs the full sequence each
step instead; the answers are the same for the same seed, only slower.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys, json, argparse, time, gc
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from model.config import ModelConfig
from model.transformer import CyberLLM
import training.chat as chat
from training.chat import setup_tokenizer, generate_response

# The exact system prompt used in every example of cybersec_sft_v3.jsonl
SFT_SYSTEM_PROMPT = (
    "You are CyberLLM, a cybersecurity assistant. You provide accurate, "
    "actionable security guidance focused on defensive security."
)

DEMO_JSON = PROJECT_ROOT / "cyberllm-soc" / "src" / "demo_qa.json"
OUT_DIR = PROJECT_ROOT / "eval"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_state(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    # strip prefixes left by torch.compile / DDP
    clean = {}
    for k, v in obj.items():
        for p in ("_orig_mod.", "module."):
            if k.startswith(p):
                k = k[len(p):]
        clean[k] = v
    return clean


def run_model(name, ckpt, cfg_path, questions, sp, token_map, args, device):
    print(f"\n=== {name}: {ckpt} ({cfg_path}) on {device} ===")
    config = ModelConfig.from_yaml(str(PROJECT_ROOT / cfg_path))
    model = CyberLLM(config)
    missing, unexpected = model.load_state_dict(load_state(PROJECT_ROOT / ckpt), strict=False)
    if missing or unexpected:
        print(f"  WARNING missing={missing[:5]} unexpected={unexpected[:5]}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params: {n_params/1e6:.0f}M")
    model = model.to(device).eval()

    results = []
    for i, q in enumerate(questions, 1):
        torch.manual_seed(args.seed)
        t0 = time.time()
        with torch.no_grad():
            ans = generate_response(
                model, sp, token_map, q,
                max_new_tokens=args.max_tokens, temperature=args.temperature, device=device,
                repetition_penalty=args.rep_penalty, use_cache=not args.no_cache,
            )
        dt = time.time() - t0
        results.append({"answer": ans, "seconds": round(dt, 1), "words": len(ans.split())})
        print(f"  [{i}/{len(questions)}] {len(ans.split())} words, {dt:.1f}s  {q[:60]}")

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
    return results, n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m350", default="checkpoints/350m_sft_best.pt")
    ap.add_argument("--c350", default="configs/model_350m.yaml")
    ap.add_argument("--m1b", default="checkpoints/1b/sft_best/model.pt")
    ap.add_argument("--c1b", default="configs/model_1b.yaml")
    ap.add_argument("--tokenizer", default="tokenizer/cybersec_tokenizer.model")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rep-penalty", type=float, default=1.3,
                    help="1.3 = chat.py default; try 1.0 and 1.1")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. rp10")
    ap.add_argument("--sft-prompt", action="store_true",
                    help="use the system prompt the models were fine-tuned with, not chat.py's")
    ap.add_argument("--only", choices=["350m", "1b"], default=None, help="run one model only")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-cache", action="store_true",
                    help="re-run the full sequence each step instead of using the KV cache (slow)")
    args = ap.parse_args()

    device = args.device or pick_device()
    if args.sft_prompt:
        chat.SYSTEM_PROMPT = SFT_SYSTEM_PROMPT
    print(f"System prompt: {chat.SYSTEM_PROMPT[:70]}...")
    data = json.load(open(DEMO_JSON, encoding="utf-8"))
    questions = [item["question"] for item in data]
    if args.limit:
        questions = questions[: args.limit]
    print(f"{len(questions)} questions, temp {args.temperature}, "
          f"rep penalty {args.rep_penalty}, max {args.max_tokens} tokens, "
          f"KV cache {'off' if args.no_cache else 'on'}")

    sp, token_map = setup_tokenizer(str(PROJECT_ROOT / args.tokenizer))
    runs = []
    if args.only in (None, "350m"):
        r, p = run_model("350M", args.m350, args.c350, questions, sp, token_map, args, device)
        runs.append(("350m", "350M", args.m350, r, p))
    if args.only in (None, "1b"):
        r, p = run_model("1B", args.m1b, args.c1b, questions, sp, token_map, args, device)
        runs.append(("1b", "1B", args.m1b, r, p))

    OUT_DIR.mkdir(exist_ok=True)
    stem = f"compare_{args.tag}" if args.tag else "compare"
    rows = []
    for i, q in enumerate(questions):
        row = {"question": q}
        for key, _, _, r, _ in runs:
            row[key] = r[i]
        rows.append(row)
    json.dump(
        {"settings": vars(args) | {"device": device}, "results": rows},
        open(OUT_DIR / f"{stem}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2,
    )

    lines = [" vs ".join(label for _, label, _, _, _ in runs), ""]
    lines[0] = "# CyberLLM " + lines[0]
    for _, label, ckpt, _, p in runs:
        lines.append(f"- {label}: `{ckpt}` ({p/1e6:.0f}M params)")
    lines += [
        f"- temperature {args.temperature}, repetition penalty {args.rep_penalty}, "
        f"max {args.max_tokens} tokens, seed {args.seed}, device {device}, "
        f"KV cache {'off' if args.no_cache else 'on'}",
        "",
    ]
    for i, row in enumerate(rows, 1):
        lines += [f"## {i}. {row['question']}", ""]
        for key, label, _, _, _ in runs:
            a = row[key]
            lines += [f"**{label}** ({a['words']} words, {a['seconds']}s)", "", a["answer"].strip(), ""]
        lines += ["---", ""]
    (OUT_DIR / f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUT_DIR / (stem + '.md')} and {OUT_DIR / (stem + '.json')}")


if __name__ == "__main__":
    main()
