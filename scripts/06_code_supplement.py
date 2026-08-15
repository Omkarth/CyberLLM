#!/usr/bin/env python3
"""
06_code_supplement.py — top up the `code` slice of the pretraining mix.

PHASE 2b's security-repo clones yield only ~60MB (~15M tokens) of code —
nowhere near the ~470M tokens the 60/30/10 mix needs for its 10% code slice.
This streams real code from HuggingFace and APPENDS it to
data/raw/code/security_code.txt (the one file 02_clean_filter.py reads for
the `code` category) until that file reaches --target-mb total.

Sources, in order:
  1. bigcode/starcoderdata (python + shell + c) — GATED: accept the terms at
     https://huggingface.co/datasets/bigcode/starcoderdata (one click) with
     the same HF account as HF_TOKEN. Skipped automatically if not accepted.
  2. codeparrot/codeparrot-clean (Python) — ungated automatic fallback.

Files containing security-relevant keywords are always kept; 1 in 3 others
are kept for diversity. Docs are blank-line separated to match
02_clean_filter.py's parser, which also exempts source "code" from the
ASCII-ratio filter.

Usage (on the pod, from the repo root):
    python scripts/06_code_supplement.py                # to 1900 MB total
    python scripts/06_code_supplement.py --target-mb 1900
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_FILE = ROOT / "data" / "raw" / "code" / "security_code.txt"

# (dataset, config, share of the remaining byte budget)
SOURCES = [
    ("bigcode/starcoderdata", "python", 0.72),
    ("bigcode/starcoderdata", "shell",  0.10),
    ("bigcode/starcoderdata", "c",      0.18),
]
FALLBACK = ("codeparrot/codeparrot-clean", None)

SECURITY_KEYWORDS = {
    "security", "crypto", "encrypt", "decrypt", "hash",
    "auth", "password", "token", "jwt", "oauth",
    "firewall", "scanner", "vulnerability", "exploit",
    "socket", "ssl", "tls", "certificate",
    "nmap", "scapy", "paramiko", "requests",
    "subprocess", "os.system", "popen",
    "logging", "syslog", "audit",
    "yaml", "json", "config",
    "iptables", "ufw", "chmod", "chown",
}


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stream_source(f, ds_name, config, budget_bytes, state) -> int:
    """Stream one HF dataset into f until budget_bytes written. Returns bytes."""
    from datasets import load_dataset
    written = 0
    kept = 0
    try:
        if config:
            ds = load_dataset(ds_name, config, split="train", streaming=True)
        else:
            ds = load_dataset(ds_name, split="train", streaming=True)
        for row in ds:
            text = row.get("content") or row.get("text") or row.get("code") or ""
            if not (50 <= len(text) <= 50000):
                continue
            tl = text.lower()
            if not any(kw in tl for kw in SECURITY_KEYWORDS):
                state["misses"] += 1
                if state["misses"] % 3:      # keep 1 in 3 non-security files
                    continue
            f.write(text.strip() + "\n\n")
            written += len(text) + 2
            kept += 1
            if kept % 5000 == 0:
                log(f"    ... {ds_name}[{config}]: {written/1e6:.0f} / "
                    f"{budget_bytes/1e6:.0f} MB ({kept:,} files)")
            if written >= budget_bytes:
                break
    except Exception as e:
        log(f"  WARN: {ds_name} (config={config}) stopped: {str(e)[:200]}")
    if written:
        log(f"  + {ds_name}[{config}]: {written/1e6:.0f} MB, {kept:,} files")
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-mb", type=int, default=1900,
                    help="target TOTAL size of security_code.txt in MB "
                         "(~4 bytes/token; 1900 MB ≈ 475M tokens)")
    args = ap.parse_args()

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    have = OUT_FILE.stat().st_size if OUT_FILE.exists() else 0
    target = args.target_mb * 1024 * 1024
    need = target - have
    log(f"code slice: {have/1e6:.0f} MB present, target {args.target_mb} MB")
    if need <= target * 0.05:
        log("already at target — nothing to do")
        return

    state = {"misses": 0}
    total = 0
    with open(OUT_FILE, "a", encoding="utf-8", errors="ignore") as f:
        for ds_name, config, frac in SOURCES:
            if total >= need:
                break
            budget = min(int(need * frac), need - total)
            total += stream_source(f, ds_name, config, budget, state)
        if total < need * 0.9:
            log(f"still short ({total/1e6:.0f} / {need/1e6:.0f} MB) — "
                f"falling back to {FALLBACK[0]} (ungated)")
            total += stream_source(f, FALLBACK[0], FALLBACK[1],
                                   need - total, state)

    final = OUT_FILE.stat().st_size
    log(f"done: security_code.txt = {final/1e6:.0f} MB "
        f"(~{final/4/1e6:.0f}M tokens); added {total/1e6:.0f} MB this run")
    if final < target * 0.9:
        log("ERROR: still below 90% of target — check HF auth / gate acceptance")
        sys.exit(1)


if __name__ == "__main__":
    main()
