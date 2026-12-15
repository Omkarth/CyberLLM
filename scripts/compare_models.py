#!/usr/bin/env python3
"""
Side-by-side comparison of CyberLLM checkpoints on the dashboard demo questions.

Reads questions from cyberllm-soc/src/demo_qa.json (read-only; nothing is overwritten),
runs each model once over all questions, and writes eval/compare.md and eval/compare.json.

Usage:
    python scripts/compare_models.py
    python scripts/compare_models.py --limit 8
    python scripts/compare_models.py --m350 checkpoints/sft_v5/best/model.pt

    # New defaults (SFT prompt, penalty 1.1 on the answer only) over 3 seeds
    python scripts/compare_models.py --seeds 42,1,2 --tag new
    # The old settings, for comparison
    python scripts/compare_models.py --seeds 42,1,2 --legacy-prompt --rep-penalty 1.3 --penalise-prompt --tag old

With several seeds, each seed gets its own eval/compare_<tag>_s<seed>.md/.json, and
eval/compare_<tag>_summary.md counts runaway loops and averages length and time.

Generation uses chat.py's KV-cache loop. --no-cache re-runs the full sequence each
step instead; the answers are the same for the same seed, only slower.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys, json, argparse, time, gc, re
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from model.config import ModelConfig
from model.transformer import CyberLLM
import training.chat as chat
from training.chat import setup_tokenizer, generate_response


def loop_reason(text, n=5, times=3):
    """Return why an answer looks like a runaway loop, or None.

    Checked against hand review of 88 answers (2 settings x 22 questions x 2
    models): it flagged the 4 degenerate answers and nothing else.
    """
    if re.search(r"(.)\1{9,}", text):
        return "character run"                       # "iiiiiiiiii..."
    m = re.search(r"([a-z]{3,6})\1{2,}", text.lower())
    if m:
        return f"piece x3: {m.group(0)}"             # "alomalomalom"
    # Words without case or punctuation, so "intel." and "intel.2" match
    words = [w for w in (re.sub(r"[^a-z0-9]", "", w.lower()) for w in text.split()) if w]
    for i in range(len(words) - 2):
        if words[i] == words[i + 1] == words[i + 2]:
            return f"word x3: {words[i]}"            # "no no no"
    counts = {}
    for i in range(len(words) - n + 1):
        key = tuple(words[i:i + n])
        counts[key] = counts.get(key, 0) + 1
        if counts[key] >= times:
            return "phrase x3: " + " ".join(key)     # the same 5 words 3 times
    return None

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

    results = {}  # seed -> list of answers, one per question
    for seed in args.seed_list:
        results[seed] = []
        for i, q in enumerate(questions, 1):
            torch.manual_seed(seed)
            t0 = time.time()
            with torch.no_grad():
                ans = generate_response(
                    model, sp, token_map, q,
                    max_new_tokens=args.max_tokens, temperature=args.temperature, device=device,
                    repetition_penalty=args.rep_penalty, use_cache=not args.no_cache,
                    penalise_prompt=args.penalise_prompt,
                )
            dt = time.time() - t0
            reason = loop_reason(ans)
            loop = reason is not None
            results[seed].append({"answer": ans, "seconds": round(dt, 1),
                                  "words": len(ans.split()), "loop": loop,
                                  "loop_reason": reason})
            print(f"  [seed {seed} {i}/{len(questions)}] {len(ans.split())} words, {dt:.1f}s"
                  f"{'  LOOP' if loop else ''}  {q[:60]}")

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
    ap.add_argument("--seeds", default=None,
                    help="comma-separated seeds, e.g. 42,1,2 (overrides --seed)")
    ap.add_argument("--rep-penalty", type=float, default=chat.DEFAULT_REP_PENALTY,
                    help="default 1.1 (chat.py); the old default was 1.3")
    ap.add_argument("--penalise-prompt", action="store_true",
                    help="old behaviour: the penalty also covers prompt tokens")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. rp10")
    ap.add_argument("--legacy-prompt", action="store_true",
                    help="use chat.py's old long system prompt instead of the SFT one")
    ap.add_argument("--sft-prompt", action="store_true",
                    help="no effect: the SFT prompt is now the default (kept for old commands)")
    ap.add_argument("--only", choices=["350m", "1b"], default=None, help="run one model only")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions")
    ap.add_argument("--device", default=None)
    ap.add_argument("--rescore", metavar="TAG", default=None,
                    help="re-count loops in eval/compare_<TAG>_s*.json with the current "
                         "detector and rewrite their summary; generates nothing")
    ap.add_argument("--no-cache", action="store_true",
                    help="re-run the full sequence each step instead of using the KV cache (slow)")
    args = ap.parse_args()

    if args.rescore:
        rescore(args.rescore)
        return
    device = args.device or pick_device()
    args.seed_list = [int(x) for x in args.seeds.split(",")] if args.seeds else [args.seed]
    chat.SYSTEM_PROMPT = chat.LEGACY_SYSTEM_PROMPT if args.legacy_prompt else chat.SFT_SYSTEM_PROMPT
    print(f"System prompt: {chat.SYSTEM_PROMPT[:70]}...")
    data = json.load(open(DEMO_JSON, encoding="utf-8"))
    questions = [item["question"] for item in data]
    if args.limit:
        questions = questions[: args.limit]
    print(f"{len(questions)} questions, temp {args.temperature}, "
          f"rep penalty {args.rep_penalty} ({'prompt + answer' if args.penalise_prompt else 'answer only'}), "
          f"max {args.max_tokens} tokens, seeds {args.seed_list}, "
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
    base = f"compare_{args.tag}" if args.tag else "compare"
    settings = vars(args) | {"device": device, "system_prompt": chat.SYSTEM_PROMPT}
    multi = len(args.seed_list) > 1
    for seed in args.seed_list:
        stem = f"{base}_s{seed}" if multi else base
        write_seed(stem, seed, questions, runs, settings, args, device)
    if multi:
        write_summary(base, questions, runs, args, device)


def rescore(tag):
    """Re-count loops in saved results and rewrite the summary (no model needed)."""
    files = sorted(OUT_DIR.glob(f"compare_{tag}_s*.json"))
    if not files:
        sys.exit(f"No eval/compare_{tag}_s*.json files found")
    runs = {}
    seeds = []
    for f in files:
        data = json.load(open(f, encoding="utf-8"))
        seed = data["settings"]["seed"]
        seeds.append(seed)
        settings = data["settings"]
        for row in data["results"]:
            for key in ("350m", "1b"):
                if key in row:
                    a = row[key]
                    a["loop_reason"] = loop_reason(a["answer"])
                    a["loop"] = a["loop_reason"] is not None
                    runs.setdefault(key, {}).setdefault(seed, []).append(a)
                    if a["loop"]:
                        print(f"  {key} seed {seed}: {a['loop_reason']}  ({row['question'][:50]})")
        json.dump(data, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    args = argparse.Namespace(**{k: settings.get(k) for k in
                                 ("temperature", "rep_penalty", "max_tokens", "no_cache")})
    args.penalise_prompt = settings.get("penalise_prompt", False)
    args.legacy_prompt = settings.get("legacy_prompt", False)
    args.seed_list = seeds
    labels = {"350m": "350M", "1b": "1B"}
    n = len(next(iter(next(iter(runs.values())).values())))
    run_list = [(k, labels[k], None, r, None) for k, r in runs.items()]
    write_summary(f"compare_{tag}", [None] * n, run_list, args, settings.get("device", "?"))


def settings_line(args, device, seed_text):
    scope = "prompt + answer" if args.penalise_prompt else "answer only"
    prompt = "legacy" if args.legacy_prompt else "SFT"
    return (f"- {prompt} system prompt, temperature {args.temperature}, repetition penalty "
            f"{args.rep_penalty} ({scope}), max {args.max_tokens} tokens, {seed_text}, "
            f"device {device}, KV cache {'off' if args.no_cache else 'on'}")


def write_seed(stem, seed, questions, runs, settings, args, device):
    rows = []
    for i, q in enumerate(questions):
        row = {"question": q}
        for key, _, _, r, _ in runs:
            row[key] = r[seed][i]
        rows.append(row)
    json.dump(
        {"settings": settings | {"seed": seed}, "results": rows},
        open(OUT_DIR / f"{stem}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2,
    )

    lines = ["# CyberLLM " + " vs ".join(label for _, label, _, _, _ in runs), ""]
    for _, label, ckpt, r, p in runs:
        loops = sum(a["loop"] for a in r[seed])
        lines.append(f"- {label}: `{ckpt}` ({p/1e6:.0f}M params), loops: {loops}/{len(questions)}")
    lines += [settings_line(args, device, f"seed {seed}"), ""]
    for i, row in enumerate(rows, 1):
        lines += [f"## {i}. {row['question']}", ""]
        for key, label, _, _, _ in runs:
            a = row[key]
            flag = f", LOOP ({a.get('loop_reason')})" if a["loop"] else ""
            lines += [f"**{label}** ({a['words']} words, {a['seconds']}s{flag})", "", a["answer"].strip(), ""]
        lines += ["---", ""]
    (OUT_DIR / f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_DIR / (stem + '.md')} and {OUT_DIR / (stem + '.json')}")


def write_summary(base, questions, runs, args, device):
    n = len(questions)
    lines = ["# CyberLLM comparison summary", "",
             settings_line(args, device, f"seeds {', '.join(map(str, args.seed_list))}"),
             "- A loop is a runaway answer: a character repeated 10+ times, a 3-6 letter piece "
             "repeated 3+ times in a row, a word 3 times in a row, or the same 5 words 3+ times.", "",
             "| Model | Seed | Loops | Mean words | Mean seconds |", "|---|---|---|---|---|"]
    for _, label, _, r, _ in runs:
        total = 0
        for seed in args.seed_list:
            ans = r[seed]
            loops = sum(a["loop"] for a in ans)
            total += loops
            lines.append(f"| {label} | {seed} | {loops}/{n} "
                         f"| {sum(a['words'] for a in ans) / n:.0f} "
                         f"| {sum(a['seconds'] for a in ans) / n:.1f} |")
        lines.append(f"| **{label}** | **all** | **{total}/{n * len(args.seed_list)}** | | |")
    (OUT_DIR / f"{base}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / (base + '_summary.md')}")


if __name__ == "__main__":
    main()
