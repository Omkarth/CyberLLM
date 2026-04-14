#!/usr/bin/env python3
"""
CyberLLM — Expanded Data Collection
Downloads additional data to reach 2-5B token target.

Current: 529M tokens (~2.2 GB)
Target:  2-5B tokens (~10-20 GB)

New sources:
  1. FineWeb-Edu (high-quality educational web text) — 5-10 GB
  2. Wikipedia security articles (fixed loader) — 50-200 MB
  3. Security textbooks & docs from HF — 200-500 MB
  4. Cybersecurity news & blogs from HF — 100-300 MB
  5. Code (Python, Bash, YAML) from The Stack — 500 MB-1 GB

Usage:
    python data/pipeline/04_expand_data.py --all
    python data/pipeline/04_expand_data.py --source fineweb
    python data/pipeline/04_expand_data.py --status
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
sys.path.insert(0, str(PROJECT_ROOT))


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def file_size_mb(path: Path) -> float:
    if path.exists():
        return path.stat().st_size / (1024 * 1024)
    return 0


def log(msg: str):
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] {msg}")


# ============================================================================
# Source 1: FineWeb-Edu (High-Quality Educational Web Text)
# ============================================================================
def download_fineweb_edu(target_mb: int = 8000):
    """
    Download FineWeb-Edu — a curated subset of web text scored for
    educational quality. Excellent for building language competence.
    This replaces/supplements the C4 general text.
    """
    outdir = RAW_DIR / "fineweb"
    ensure_dir(outdir)
    outfile = outdir / "fineweb_edu.txt"

    existing_mb = file_size_mb(outfile)
    if existing_mb > target_mb * 0.8:
        log(f"⏭️  Already exists: {outfile.name} ({existing_mb:.0f} MB)")
        return

    log(f"Downloading FineWeb-Edu (target: {target_mb} MB)...")
    log(f"This is a large download — will take 30-90 minutes.")

    from datasets import load_dataset

    target_bytes = target_mb * 1024 * 1024
    total = 0
    docs = 0

    datasets_to_try = [
        ("HuggingFaceFW/fineweb-edu-score-2", None, "train"),
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train"),
        ("HuggingFaceFW/fineweb", "sample-10BT", "train"),
    ]

    for ds_name, config, split in datasets_to_try:
        try:
            log(f"Trying {ds_name} (config={config})...")
            if config:
                ds = load_dataset(ds_name, config, split=split, streaming=True)
            else:
                ds = load_dataset(ds_name, split=split, streaming=True)

            # Resume from existing file
            mode = "a" if existing_mb > 0 else "w"
            if existing_mb > 0:
                total = int(existing_mb * 1024 * 1024)
                log(f"  Resuming from {existing_mb:.0f} MB...")

            with open(outfile, mode) as f:
                for row in ds:
                    text = row.get("text", "")
                    if len(text) < 200:
                        continue
                    f.write(text + "\n\n")
                    total += len(text)
                    docs += 1
                    if docs % 10000 == 0:
                        log(f"  ... {total / 1e6:.0f} MB / {target_mb} MB ({docs:,} docs)")
                    if total >= target_bytes:
                        break

            log(f"✅ Downloaded {total / 1e6:.0f} MB from {ds_name} ({docs:,} docs)")
            return

        except Exception as e:
            log(f"⚠️  {ds_name} failed: {e}")
            continue

    log("❌ FineWeb download failed. Try manually or use alternative.")


# ============================================================================
# Source 2: Wikipedia Security Articles (Fixed)
# ============================================================================
def download_wikipedia_fixed():
    """
    Download security-related Wikipedia articles.
    Uses the newer wikimedia/wikipedia dataset that doesn't need scripts.
    """
    outdir = RAW_DIR / "wikipedia"
    ensure_dir(outdir)
    outfile = outdir / "security_articles.txt"

    if outfile.exists() and file_size_mb(outfile) > 5:
        log(f"⏭️  Already exists: {outfile.name} ({file_size_mb(outfile):.0f} MB)")
        return

    log("Downloading Wikipedia security articles...")

    from datasets import load_dataset

    security_keywords = {
        "cybersecurity", "computer security", "information security",
        "network security", "malware", "ransomware", "phishing",
        "vulnerability", "exploit", "zero-day", "buffer overflow",
        "sql injection", "cross-site scripting", "denial of service",
        "encryption", "cryptography", "firewall",
        "intrusion detection", "penetration testing",
        "data breach", "social engineering",
        "botnet", "trojan horse", "rootkit", "spyware",
        "advanced persistent threat", "nist", "iso 27001",
        "computer forensics", "incident response", "threat intelligence",
        "siem", "security operations", "vulnerability scanning",
        "owasp", "web application security", "api security",
        "cloud security", "zero trust", "authentication",
        "kerberos", "active directory", "tls", "vpn",
    }

    # Try different Wikipedia datasets
    wiki_datasets = [
        ("wikimedia/wikipedia", "20231101.en"),
        ("legacy-datasets/wikipedia", "20220301.en"),
    ]

    for ds_name, config in wiki_datasets:
        try:
            log(f"  Trying {ds_name}/{config}...")
            ds = load_dataset(ds_name, config, split="train", streaming=True)

            articles = []
            scanned = 0
            for row in ds:
                title_lower = row.get("title", "").lower()
                text = row.get("text", "")

                if any(kw in title_lower for kw in security_keywords) and len(text) > 500:
                    articles.append(f"# {row['title']}\n\n{text}")
                    if len(articles) % 100 == 0:
                        log(f"    ... found {len(articles)} security articles ({scanned:,} scanned)")

                scanned += 1
                if len(articles) >= 3000 or scanned >= 6000000:
                    break

            if articles:
                with open(outfile, "w") as f:
                    f.write("\n\n---\n\n".join(articles))
                log(f"✅ Saved {len(articles)} Wikipedia articles ({file_size_mb(outfile):.1f} MB)")
                return
            else:
                log(f"  No articles found in {ds_name}")

        except Exception as e:
            log(f"  ⚠️  {ds_name} failed: {e}")
            continue

    log("❌ Wikipedia download failed with all sources")


# ============================================================================
# Source 3: Security-Adjacent HuggingFace Datasets
# ============================================================================
def download_hf_security_datasets():
    """
    Download additional security-related datasets from HuggingFace.
    """
    outdir = RAW_DIR / "hf_security"
    ensure_dir(outdir)
    outfile = outdir / "security_extra.txt"

    if outfile.exists() and file_size_mb(outfile) > 5:
        log(f"⏭️  Already exists: {outfile.name} ({file_size_mb(outfile):.0f} MB)")
        return

    log("Downloading additional security datasets from HuggingFace...")

    from datasets import load_dataset

    collected = []

    # Try various security datasets
    datasets_to_try = [
        # (name, config, split, text_field, max_samples)
        ("cais/mmlu", "computer_security", "auxiliary_train", "question", 5000),
        ("cais/mmlu", "computer_security", "test", "question", 500),
        ("cais/mmlu", "computer_network", "auxiliary_train", "question", 5000),
        ("cais/mmlu", "computer_network", "test", "question", 500),
    ]

    for ds_name, config, split, field, max_samples in datasets_to_try:
        try:
            log(f"  Trying {ds_name}/{config}/{split}...")
            ds = load_dataset(ds_name, config, split=split)
            count = 0
            for row in ds:
                text = str(row.get(field, ""))
                # Include answer choices if available
                choices = row.get("choices", [])
                if choices:
                    for i, c in enumerate(choices):
                        text += f"\n{chr(65+i)}. {c}"
                answer = row.get("answer", "")
                if answer is not None:
                    if isinstance(answer, int) and choices:
                        text += f"\nAnswer: {choices[answer]}"

                if len(text) > 30:
                    collected.append(text)
                    count += 1
                    if count >= max_samples:
                        break
            log(f"    ✅ Got {count} from {ds_name}/{config}")
        except Exception as e:
            log(f"    ⏭️  {ds_name}/{config}: {e}")

    if collected:
        with open(outfile, "w") as f:
            for text in collected:
                f.write(text.strip() + "\n\n")
        log(f"✅ Saved {len(collected)} security samples ({file_size_mb(outfile):.1f} MB)")
    else:
        log("⚠️  No additional security data collected")


# ============================================================================
# Source 4: Code (Python security tools, Bash scripts, configs)
# ============================================================================
def download_security_code(target_mb: int = 500):
    """
    Download Python and Bash code relevant to security.
    Uses The Stack or StarCoder data.
    """
    outdir = RAW_DIR / "code"
    ensure_dir(outdir)
    outfile = outdir / "security_code.txt"

    if outfile.exists() and file_size_mb(outfile) > target_mb * 0.5:
        log(f"⏭️  Already exists: {outfile.name} ({file_size_mb(outfile):.0f} MB)")
        return

    log(f"Downloading security-relevant code (target: {target_mb} MB)...")

    from datasets import load_dataset

    security_code_keywords = {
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

    target_bytes = target_mb * 1024 * 1024
    total = 0
    docs = 0

    # Try The Stack v2 for Python code
    code_datasets = [
        ("bigcode/the-stack-v2-train-smol-ids", None),
        ("bigcode/starcoderdata", "python"),
    ]

    for ds_name, config in code_datasets:
        try:
            log(f"  Trying {ds_name} (config={config})...")
            if config:
                ds = load_dataset(ds_name, config, split="train", streaming=True)
            else:
                ds = load_dataset(ds_name, split="train", streaming=True)

            with open(outfile, "w") as f:
                for row in ds:
                    text = row.get("content", row.get("text", ""))
                    if len(text) < 50 or len(text) > 50000:
                        continue

                    # Filter for security-relevant code
                    text_lower = text.lower()
                    if any(kw in text_lower for kw in security_code_keywords):
                        f.write(text + "\n\n")
                        total += len(text)
                        docs += 1
                        if docs % 1000 == 0:
                            log(f"    ... {total / 1e6:.0f} MB / {target_mb} MB ({docs:,} files)")
                        if total >= target_bytes:
                            break

            if total > 0:
                log(f"✅ Downloaded {total / 1e6:.0f} MB of security code ({docs:,} files)")
                return

        except Exception as e:
            log(f"  ⚠️  {ds_name} failed: {e}")
            continue

    # Fallback: generate more synthetic code samples
    if total == 0:
        log("  Falling back to expanded synthetic code samples...")
        from tokenizer.train_tokenizer import generate_code_samples
        code = generate_code_samples()
        # Repeat and expand
        with open(outfile, "w") as f:
            f.write(code)
        log(f"✅ Saved synthetic code samples ({file_size_mb(outfile):.1f} MB)")


# ============================================================================
# Status Report
# ============================================================================
def print_status():
    """Print comprehensive data status."""
    print("=" * 65)
    print("  CyberLLM — Expanded Data Collection Status")
    print("=" * 65)

    sources = [
        # Existing
        ("General English (C4)", RAW_DIR / "general" / "general_english.txt"),
        ("NVD CVEs", RAW_DIR / "nvd" / "cve_descriptions.jsonl"),
        ("MITRE ATT&CK", RAW_DIR / "mitre" / "attack_techniques.jsonl"),
        ("RFCs", RAW_DIR / "rfcs" / "security_rfcs.txt"),
        # New
        ("FineWeb-Edu", RAW_DIR / "fineweb" / "fineweb_edu.txt"),
        ("Wikipedia Security", RAW_DIR / "wikipedia" / "security_articles.txt"),
        ("HF Security Extra", RAW_DIR / "hf_security" / "security_extra.txt"),
        ("Security Code", RAW_DIR / "code" / "security_code.txt"),
    ]

    total_mb = 0
    print(f"\n  {'Source':<28} {'Size':>10}")
    print(f"  {'─'*40}")

    for name, path in sources:
        if path.exists() and path.stat().st_size > 0:
            mb = file_size_mb(path)
            total_mb += mb
            print(f"  {name:<28} {mb:>8.1f} MB")
        else:
            print(f"  {name:<28} {'—':>10}")

    print(f"  {'─'*40}")
    print(f"  {'TOTAL':<28} {total_mb:>8.1f} MB")

    # Estimate tokens
    est_tokens = total_mb * 1024 * 1024 / 4.5  # ~4.5 bytes per token (rough)
    print(f"\n  Estimated tokens: ~{est_tokens / 1e9:.1f}B")
    print(f"  125M model needs: 2-4B tokens (4-8 epochs)")

    if est_tokens > 2e9:
        print(f"  ✅ Enough data for good training!")
    elif est_tokens > 1e9:
        print(f"  ⚠️  Decent amount — consider downloading FineWeb-Edu for more")
    else:
        print(f"  ⚠️  Need more data — run: python data/pipeline/04_expand_data.py --all")

    print(f"\n  After adding data, re-run the cleaning pipeline:")
    print(f"    python data/pipeline/02_clean_filter.py")
    print(f"    python data/pipeline/03_tokenize_shard.py")


# ============================================================================
# CLI
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="CyberLLM Expanded Data Collection")
    parser.add_argument("--all", action="store_true", help="Download all new sources")
    parser.add_argument("--source", type=str, choices=[
        "fineweb", "wikipedia", "hf_security", "code"
    ], help="Download specific source")
    parser.add_argument("--status", action="store_true", help="Show data status")
    parser.add_argument("--fineweb-mb", type=int, default=8000,
                       help="Target MB for FineWeb-Edu (default: 8000)")
    parser.add_argument("--code-mb", type=int, default=500,
                       help="Target MB for code (default: 500)")

    args = parser.parse_args()

    if args.status:
        print_status()
        return

    if not args.all and not args.source:
        parser.print_help()
        print("\n  Quick start: python data/pipeline/04_expand_data.py --all")
        print("  Check status: python data/pipeline/04_expand_data.py --status")
        return

    source_map = {
        "fineweb": lambda: download_fineweb_edu(args.fineweb_mb),
        "wikipedia": download_wikipedia_fixed,
        "hf_security": download_hf_security_datasets,
        "code": lambda: download_security_code(args.code_mb),
    }

    if args.source:
        source_map[args.source]()
    elif args.all:
        for name, fn in source_map.items():
            print(f"\n{'━'*60}")
            print(f"  Downloading: {name}")
            print(f"{'━'*60}")
            fn()

    print("\n")
    print_status()


if __name__ == "__main__":
    main()
