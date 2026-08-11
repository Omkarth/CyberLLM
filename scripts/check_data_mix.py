#!/usr/bin/env python3
"""
Check the pretraining data mix in data/raw/ against the target ratio.

Classifies each source directory as security / general / code, estimates tokens
(bytes/4 — a fast, ASCII-accurate proxy for chars/4 that avoids reading multi-GB
files), and reports the percentage breakdown vs the 60/30/10 target.

Usage:
    python scripts/check_data_mix.py
    python scripts/check_data_mix.py --raw-dir /workspace/cyberllm/data/raw
    python scripts/check_data_mix.py --tok-per-sec 16000 8000
"""
import argparse
import os
import sys
from pathlib import Path

# ── Source classification (directory name under data/raw/ -> category) ──
SECURITY = {
    "primus_fineweb", "primus_seed", "stackexchange", "arxiv", "github_security",
    "nist", "cwe", "capec", "cisa", "nvd", "mitre", "rfcs", "synthetic_security",
    "tool_docs", "hf_security", "wikipedia", "ghsa",
}
GENERAL = {"fineweb", "general"}
CODE = {"code"}

TEXT_EXTS = {".txt", ".jsonl", ".json", ".md", ".csv"}
TARGET = {"security": 0.60, "general": 0.30, "code": 0.10}
SEQ_LEN = 1024


def classify(name: str) -> str:
    if name in SECURITY:
        return "security"
    if name in GENERAL:
        return "general"
    if name in CODE:
        return "code"
    return "unclassified"


def dir_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            if Path(fn).suffix.lower() in TEXT_EXTS:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
    return total


def fmt(n: int) -> str:
    if n >= 1e9:
        return f"{n/1e9:.2f}B"
    if n >= 1e6:
        return f"{n/1e6:.1f}M"
    if n >= 1e3:
        return f"{n/1e3:.1f}K"
    return str(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(Path(__file__).parent.parent / "data" / "raw"))
    ap.add_argument("--tok-per-sec", type=float, nargs="+", default=[16000, 8000],
                    help="tok/s rates to estimate A40 hours for")
    ap.add_argument("--gate", action="store_true",
                    help="exit non-zero (2) if the mix is off target — for CI/pipeline gating")
    ap.add_argument("--tolerance", type=float, default=5.0,
                    help="allowed deviation in percentage points (default 5)")
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    print("=" * 68)
    print(f"  CyberLLM data mix check — {raw}")
    print("=" * 68)

    if not raw.exists():
        print(f"\n  data/raw does not exist at {raw}.")
        print("  Nothing to measure. Run the download pipeline first, e.g. on the")
        print("  RunPod A40:  bash training/train_1b.sh --data-only")
        print("  then re-run this script there (or point --raw-dir at it).")
        return

    sources = []  # (name, category, tokens)
    for sub in sorted(p for p in raw.iterdir() if p.is_dir()):
        b = dir_bytes(sub)
        if b == 0:
            continue
        sources.append((sub.name, classify(sub.name), b // 4))

    if not sources:
        print(f"\n  data/raw exists but contains no text files yet.")
        print("  Run:  bash training/train_1b.sh --data-only   then re-run this.")
        return

    cat_tokens = {"security": 0, "general": 0, "code": 0, "unclassified": 0}
    print(f"\n  {'source':<22}{'category':<14}{'tokens':>12}")
    print("  " + "-" * 48)
    for name, cat, tok in sorted(sources, key=lambda x: -x[2]):
        cat_tokens[cat] += tok
        print(f"  {name:<22}{cat:<14}{fmt(tok):>12}")

    total = sum(cat_tokens.values())
    print("  " + "-" * 48)
    print(f"\n  {'category':<14}{'tokens':>12}{'actual':>10}{'target':>10}")
    print("  " + "-" * 46)
    for cat in ("security", "general", "code"):
        pct = cat_tokens[cat] / total * 100 if total else 0
        print(f"  {cat:<14}{fmt(cat_tokens[cat]):>12}{pct:>9.1f}%{TARGET[cat]*100:>9.0f}%")
    if cat_tokens["unclassified"]:
        pct = cat_tokens["unclassified"] / total * 100
        print(f"  {'unclassified':<14}{fmt(cat_tokens['unclassified']):>12}{pct:>9.1f}%{'--':>10}")
    print("  " + "-" * 46)
    print(f"  {'TOTAL':<14}{fmt(total):>12}")

    # ── Mix verdict ──
    print(f"\n  Mix vs target (60/30/10), tolerance +-{args.tolerance:g}pp:")
    ok = True
    for cat in ("security", "general", "code"):
        pct = cat_tokens[cat] / total * 100 if total else 0
        delta = pct - TARGET[cat] * 100
        status = "OK" if abs(delta) <= args.tolerance else ("HIGH" if delta > 0 else "LOW")
        if status != "OK":
            ok = False
        print(f"    {cat:<10} {pct:5.1f}%  ({delta:+.1f}pp)  {status}")
    if cat_tokens["unclassified"]:
        print(f"    NOTE: {fmt(cat_tokens['unclassified'])} tokens are in unclassified dirs "
              f"({', '.join(sorted(set(n for n,c,_ in sources if c=='unclassified')))}) "
              f"— add them to the lists in this script.")

    if ok:
        print("\n  VERDICT: mix is within tolerance of the 60/30/10 target.")
    else:
        print("\n  VERDICT: mix is OFF target. Suggested adjustments:")
        for cat in ("security", "general", "code"):
            pct = cat_tokens[cat] / total * 100 if total else 0
            target_tok = int(TARGET[cat] * total)
            diff = target_tok - cat_tokens[cat]
            if abs(pct - TARGET[cat] * 100) > 5:
                if diff > 0:
                    print(f"    - {cat}: add ~{fmt(diff)} more tokens (or reduce the others).")
                else:
                    print(f"    - {cat}: reduce by ~{fmt(-diff)} tokens (or add to the others).")
        print("    Levers: --security-oversample N in 02_clean_filter.py raises security;"
              " --general-mb in 01_download.py / FineWeb-Edu supplement raises general.")

    # ── Training-time estimate ──
    print("\n  Training-time estimate (one pass over this data, seq_len %d):" % SEQ_LEN)
    for rate in args.tok_per_sec:
        hrs = total / rate / 3600
        print(f"    at {int(rate):>6,} tok/s : {hrs:6.1f} A40-hours  (~${hrs*0.44:5.0f})")
    print("  NOTE: the config trains 7B tokens (epoching as needed). At 16K tok/s that's")
    print("        ~122h/$54, but a 1.13B model with grad-checkpointing realistically runs")
    print("        ~6-9K tok/s -> ~220-320h/$95-140. The pod's live tok/s readout is the")
    print("        real number — check it in the first few minutes.")

    if args.gate and not ok:
        print("\n  GATE: mix is OFF target — exiting non-zero (2).")
        sys.exit(2)


if __name__ == "__main__":
    main()
