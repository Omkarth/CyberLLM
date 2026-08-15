#!/usr/bin/env python3
"""
CyberLLM — Phase 2B: Data Cleaning & Filtering Pipeline
Processes raw downloaded data into clean text ready for tokenization.

Steps:
  1. Convert all sources to unified plain text format
  2. Quality filtering (length, language, repetition)
  3. Security-specific filtering (remove exploit code, real credentials)
  4. Deduplication (MinHash near-dedup)

Usage:
    python data/pipeline/02_clean_filter.py
    python data/pipeline/02_clean_filter.py --skip-dedup    # Faster, skip dedup
    python data/pipeline/02_clean_filter.py --stats          # Just show stats
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from collections import Counter
from typing import Generator, Tuple

PROJECT_ROOT = Path(__file__).parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "processed" / "clean_text"
sys.path.insert(0, str(PROJECT_ROOT))


def log(msg: str):
    from datetime import datetime
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] {msg}")


# ============================================================================
# Step 1: Convert all sources to unified text format
# ============================================================================
def convert_all_sources() -> Generator[Tuple[str, str], None, None]:
    """
    Yields (source_name, document_text) tuples from all raw data sources.
    Each document is a self-contained text chunk.
    """
    # --- General English text ---
    general_file = RAW_DIR / "general" / "general_english.txt"
    if general_file.exists():
        log("Reading general English text...")
        count = 0
        with open(general_file) as f:
            doc = []
            for line in f:
                if line.strip() == "" and doc:
                    text = "\n".join(doc).strip()
                    if len(text) > 100:
                        yield ("general", text)
                        count += 1
                    doc = []
                else:
                    doc.append(line.rstrip())
            if doc:
                text = "\n".join(doc).strip()
                if len(text) > 100:
                    yield ("general", text)
                    count += 1
        log(f"  ✅ General: {count:,} documents")

    # --- FineWeb-Edu ---
    fineweb_file = RAW_DIR / "fineweb" / "fineweb_edu.txt"
    if fineweb_file.exists():
        log("Reading FineWeb-Edu text...")
        count = 0
        with open(fineweb_file) as f:
            doc = []
            for line in f:
                if line.strip() == "" and doc:
                    text = "\n".join(doc).strip()
                    if len(text) > 100:
                        yield ("general", text)
                        count += 1
                    doc = []
                else:
                    doc.append(line.rstrip())
            if doc:
                text = "\n".join(doc).strip()
                if len(text) > 100:
                    yield ("general", text)
                    count += 1
        log(f"  ✅ FineWeb-Edu: {count:,} documents")

    # --- NVD CVEs ---
    nvd_file = RAW_DIR / "nvd" / "cve_descriptions.jsonl"
    if nvd_file.exists():
        log("Converting NVD CVE data...")
        count = 0
        with open(nvd_file) as f:
            for line in f:
                try:
                    cve = json.loads(line)
                    # Format as a natural language description
                    parts = [f"{cve['id']}"]
                    if cve.get("cvss_score"):
                        parts.append(f"(CVSS: {cve['cvss_score']} {cve.get('cvss_severity', '')})")
                    parts.append(f": {cve['description']}")
                    if cve.get("products"):
                        parts.append(f"Affected products: {', '.join(cve['products'][:5])}")
                    text = " ".join(parts)
                    if len(text) > 80:
                        yield ("nvd", text)
                        count += 1
                except json.JSONDecodeError:
                    continue
        log(f"  ✅ NVD: {count:,} CVEs")

    # --- MITRE ATT&CK ---
    mitre_file = RAW_DIR / "mitre" / "attack_techniques.jsonl"
    if mitre_file.exists():
        log("Converting MITRE ATT&CK data...")
        count = 0
        with open(mitre_file) as f:
            for line in f:
                try:
                    item = json.loads(line)
                    if item.get("type") == "technique":
                        parts = [f"MITRE ATT&CK Technique {item.get('id', '')} - {item['name']}"]
                        parts.append(item["description"])
                        if item.get("detection"):
                            parts.append(f"Detection: {item['detection']}")
                        if item.get("platforms"):
                            parts.append(f"Platforms: {', '.join(item['platforms'])}")
                        if item.get("kill_chain"):
                            parts.append(f"Tactics: {', '.join(item['kill_chain'])}")
                    else:
                        parts = [f"MITRE ATT&CK Mitigation {item.get('id', '')} - {item['name']}"]
                        parts.append(item["description"])

                    text = "\n".join(parts)
                    if len(text) > 100:
                        yield ("mitre", text)
                        count += 1
                except json.JSONDecodeError:
                    continue
        log(f"  ✅ MITRE: {count:,} techniques/mitigations")

    # --- Security StackExchange ---
    se_file = RAW_DIR / "stackexchange" / "security_qa.jsonl"
    if se_file.exists():
        log("Converting StackExchange Q&A...")
        count = 0
        with open(se_file) as f:
            for line in f:
                try:
                    qa = json.loads(line)
                    title = qa.get("title", "")
                    body = qa.get("body", "")
                    answer = qa.get("answer", "")
                    # Format as Q&A
                    text = f"Question: {title}\n{body}\n\nAnswer: {answer}"
                    if len(text) > 200:
                        yield ("stackexchange", text)
                        count += 1
                except json.JSONDecodeError:
                    continue
        log(f"  ✅ StackExchange: {count:,} Q&A pairs")

    # --- RFCs ---
    rfc_file = RAW_DIR / "rfcs" / "security_rfcs.txt"
    if rfc_file.exists():
        log("Converting RFC documents...")
        count = 0
        text = rfc_file.read_text()
        # Split by RFC delimiter
        for chunk in text.split("=== RFC"):
            chunk = chunk.strip()
            if len(chunk) > 500:
                # Split long RFCs into smaller chunks (~2000 chars each)
                words = chunk.split()
                for i in range(0, len(words), 400):
                    segment = " ".join(words[i:i + 400])
                    if len(segment) > 200:
                        yield ("rfc", segment)
                        count += 1
        log(f"  ✅ RFCs: {count:,} segments")

    # --- Wikipedia ---
    wiki_file = RAW_DIR / "wikipedia" / "security_articles.txt"
    if wiki_file.exists():
        log("Converting Wikipedia articles...")
        count = 0
        text = wiki_file.read_text()
        for article in text.split("\n\n---\n\n"):
            article = article.strip()
            if len(article) > 300:
                # Split long articles into chunks
                words = article.split()
                for i in range(0, len(words), 500):
                    segment = " ".join(words[i:i + 500])
                    if len(segment) > 200:
                        yield ("wikipedia", segment)
                        count += 1
        log(f"  ✅ Wikipedia: {count:,} segments")

    # --- Security Code ---
    code_file = RAW_DIR / "code" / "security_code.txt"
    if code_file.exists():
        log("Reading security code samples...")
        count = 0
        with open(code_file) as f:
            doc = []
            for line in f:
                if line.strip() == "" and doc:
                    text = "\n".join(doc).strip()
                    if len(text) > 50:
                        yield ("code", text)
                        count += 1
                    doc = []
                else:
                    doc.append(line.rstrip())
            if doc:
                text = "\n".join(doc).strip()
                if len(text) > 50:
                    yield ("code", text)
                    count += 1
        log(f"  ✅ Security Code: {count:,} files")

    # --- HF Security Extra ---
    hf_sec_file = RAW_DIR / "hf_security" / "security_extra.txt"
    if hf_sec_file.exists():
        log("Reading HF security extra data...")
        count = 0
        with open(hf_sec_file) as f:
            doc = []
            for line in f:
                if line.strip() == "" and doc:
                    text = "\n".join(doc).strip()
                    if len(text) > 50:
                        yield ("security", text)
                        count += 1
                    doc = []
                else:
                    doc.append(line.rstrip())
            if doc:
                text = "\n".join(doc).strip()
                if len(text) > 50:
                    yield ("security", text)
                    count += 1
        log(f"  ✅ HF Security Extra: {count:,} samples")

    # --- CISA Data ---
    cisa_file = RAW_DIR / "cisa" / "cisa_kev.txt"
    if cisa_file.exists():
        log("Reading CISA data...")
        count = 0
        with open(cisa_file) as f:
            doc = []
            for line in f:
                if line.strip() == "" and doc:
                    text = "\n".join(doc).strip()
                    if len(text) > 50:
                        yield ("security", text)
                        count += 1
                    doc = []
                else:
                    doc.append(line.rstrip())
            if doc:
                text = "\n".join(doc).strip()
                if len(text) > 50:
                    yield ("security", text)
                    count += 1
        log(f"  ✅ CISA: {count:,} entries")

    # --- CWE Data ---
    cwe_file = RAW_DIR / "cwe" / "cwe_descriptions.txt"
    if cwe_file.exists():
        log("Reading CWE data...")
        count = 0
        for chunk in cwe_file.read_text().split("\n\n"):
            chunk = chunk.strip()
            if len(chunk) > 100:
                yield ("security", chunk)
                count += 1
        log(f"  ✅ CWE: {count:,} weaknesses")

    # --- CAPEC Data ---
    capec_file = RAW_DIR / "capec" / "capec_patterns.txt"
    if capec_file.exists():
        log("Reading CAPEC data...")
        count = 0
        for chunk in capec_file.read_text().split("\n\n"):
            chunk = chunk.strip()
            if len(chunk) > 100:
                yield ("security", chunk)
                count += 1
        log(f"  ✅ CAPEC: {count:,} attack patterns")

    # --- GitHub Security Advisories ---
    ghsa_file = RAW_DIR / "ghsa" / "github_advisories.txt"
    if ghsa_file.exists():
        log("Reading GitHub Security Advisories...")
        count = 0
        for chunk in ghsa_file.read_text().split("\n\n"):
            chunk = chunk.strip()
            if len(chunk) > 50:
                yield ("security", chunk)
                count += 1
        log(f"  ✅ GHSA: {count:,} advisories")

    # --- Synthetic Security Corpus ---
    synthetic_file = RAW_DIR / "synthetic_security" / "security_corpus.txt"
    if synthetic_file.exists():
        log("Reading synthetic security corpus...")
        count = 0
        with open(synthetic_file) as f:
            doc = []
            for line in f:
                if line.strip() == "" and doc:
                    text = "\n".join(doc).strip()
                    if len(text) > 50:
                        yield ("security", text)
                        count += 1
                    doc = []
                else:
                    doc.append(line.rstrip())
            if doc:
                text = "\n".join(doc).strip()
                if len(text) > 50:
                    yield ("security", text)
                    count += 1
        log(f"  ✅ Synthetic security: {count:,} samples")

    # --- Security Tool Docs ---
    tool_file = RAW_DIR / "tool_docs" / "security_tools.txt"
    if tool_file.exists():
        log("Reading security tool documentation...")
        count = 0
        with open(tool_file) as f:
            doc = []
            for line in f:
                if line.strip() == "" and doc:
                    text = "\n".join(doc).strip()
                    if len(text) > 50:
                        yield ("security", text)
                        count += 1
                    doc = []
                else:
                    doc.append(line.rstrip())
            if doc:
                text = "\n".join(doc).strip()
                if len(text) > 50:
                    yield ("security", text)
                    count += 1
        log(f"  ✅ Tool docs: {count:,} entries")


# ============================================================================
# Step 2: Quality Filtering
# ============================================================================
def quality_filter(text: str, source: str) -> Tuple[bool, str]:
    """
    Filter out low-quality text. Returns (keep, reason).
    Security text has different quality heuristics than general text.
    """
    # --- Basic length ---
    if len(text) < 50:
        return False, "too_short"

    if len(text) > 500000:
        return False, "too_long"

    # --- Language detection (basic) ---
    # Check if mostly ASCII (catches non-English that slipped through)
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
    if ascii_ratio < 0.7 and source != "code":
        return False, "non_ascii"

    # --- Repetition check ---
    words = text.split()
    if len(words) > 20:
        # Check for repetitive text (same word repeated many times)
        word_counts = Counter(words)
        most_common_freq = word_counts.most_common(1)[0][1] / len(words)
        if most_common_freq > 0.3:
            return False, "repetitive"

        # Check for repeated lines
        lines = text.split("\n")
        if len(lines) > 5:
            unique_lines = set(lines)
            if len(unique_lines) / len(lines) < 0.5:
                return False, "repeated_lines"

    # --- Boilerplate detection ---
    boilerplate_patterns = [
        "cookie policy", "terms of service", "privacy policy",
        "accept cookies", "subscribe to our newsletter",
        "click here to", "sign up for free",
        "all rights reserved",
    ]
    text_lower = text.lower()
    boilerplate_hits = sum(1 for p in boilerplate_patterns if p in text_lower)
    if boilerplate_hits >= 3:
        return False, "boilerplate"

    # --- Too many URLs (probably link spam) ---
    url_count = len(re.findall(r'https?://', text))
    if url_count > 20 and url_count / max(len(words), 1) > 0.1:
        return False, "url_spam"

    return True, "ok"


# ============================================================================
# Step 3: Security-Specific Filtering
# ============================================================================
def security_filter(text: str) -> Tuple[bool, str]:
    """
    Remove content that shouldn't be in a defensive security model.
    Returns (keep, reason).
    """
    text_lower = text.lower()

    # --- Remove real credentials/tokens ---
    # AWS keys
    if re.search(r'AKIA[0-9A-Z]{16}', text):
        return False, "aws_key"

    # Private keys
    if "-----BEGIN RSA PRIVATE KEY-----" in text or "-----BEGIN PRIVATE KEY-----" in text:
        return False, "private_key"

    # API tokens (long hex/base64 strings that look like real tokens)
    # Be careful: don't filter example/placeholder tokens
    if re.search(r'(api[_-]?key|token|secret)["\s:=]+[A-Za-z0-9+/]{40,}', text_lower):
        # Check if it's clearly an example
        if "example" not in text_lower and "placeholder" not in text_lower and "your_" not in text_lower:
            return False, "api_token"

    # --- Remove actual exploit code (not descriptions) ---
    # Full shellcode payloads
    if re.search(r'\\x[0-9a-f]{2}(\\x[0-9a-f]{2}){20,}', text_lower):
        return False, "shellcode"

    # Metasploit module code with actual payloads
    if "msf" in text_lower and ("payload" in text_lower or "exploit(" in text_lower):
        if "def exploit" in text_lower or "send_request" in text_lower:
            return False, "exploit_code"

    # --- Remove PII from breach data ---
    # Email + password combos
    if re.search(r'[\w.]+@[\w.]+\s*[:;|]\s*\S{6,}', text):
        email_pass_count = len(re.findall(r'[\w.]+@[\w.]+\s*[:;|]\s*\S{6,}', text))
        if email_pass_count >= 3:
            return False, "breach_data"

    # SSN patterns
    if len(re.findall(r'\b\d{3}-\d{2}-\d{4}\b', text)) >= 3:
        return False, "ssn_pattern"

    return True, "ok"


# ============================================================================
# Step 4: Deduplication (MinHash)
# ============================================================================
class MinHashDeduplicator:
    """Near-duplicate detection using MinHash with LSH."""

    def __init__(self, num_perm: int = 128, threshold: float = 0.8):
        try:
            from datasketch import MinHash, MinHashLSH
            self.MinHash = MinHash
            self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
            self.num_perm = num_perm
            self.seen = 0
            self.dupes = 0
            self.available = True
        except ImportError:
            log("⚠️  datasketch not installed. Falling back to exact hash dedup.")
            log("   Install for better dedup: pip install datasketch")
            self.available = False
            self._exact_hashes = set()

    def is_duplicate(self, text: str, doc_id: str) -> bool:
        if not self.available:
            # Fallback: exact hash
            h = hashlib.md5(text.encode()).hexdigest()
            if h in self._exact_hashes:
                self.dupes += 1
                return True
            self._exact_hashes.add(h)
            self.seen += 1
            return False

        # MinHash dedup
        mh = self.MinHash(num_perm=self.num_perm)
        # Use word-level 3-grams
        words = text.lower().split()
        for i in range(max(len(words) - 2, 1)):
            gram = " ".join(words[i:i + 3])
            mh.update(gram.encode("utf-8"))

        self.seen += 1

        # Check if similar document exists
        try:
            result = self.lsh.query(mh)
            if result:
                self.dupes += 1
                return True
        except Exception:
            pass

        # Insert into LSH index
        try:
            self.lsh.insert(doc_id, mh)
        except Exception:
            pass

        return False


# ============================================================================
# Main Pipeline
# ============================================================================
def run_pipeline(skip_dedup: bool = False, security_oversample: int = 1):
    """Run the full cleaning pipeline."""
    print("=" * 60)
    print("  CyberLLM — Data Cleaning & Filtering Pipeline")
    print("=" * 60)

    if security_oversample > 1:
        print(f"  Security oversampling: {security_oversample}x")

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    # Initialize deduplicator
    if not skip_dedup:
        dedup = MinHashDeduplicator(threshold=0.8)
    else:
        dedup = None
        log("Skipping deduplication (--skip-dedup)")

    # Counters
    stats = {
        "total_input": 0,
        "quality_filtered": Counter(),
        "security_filtered": Counter(),
        "dedup_filtered": 0,
        "kept": 0,
        "kept_by_source": Counter(),
        "total_chars": 0,
    }

    # Process all documents
    log("Processing documents...")
    output_files = {}
    doc_id = 0

    for source, text in convert_all_sources():
        stats["total_input"] += 1

        # Quality filter
        keep, reason = quality_filter(text, source)
        if not keep:
            stats["quality_filtered"][reason] += 1
            continue

        # Security filter
        keep, reason = security_filter(text)
        if not keep:
            stats["security_filtered"][reason] += 1
            continue

        # Deduplication
        if dedup and dedup.is_duplicate(text, str(doc_id)):
            stats["dedup_filtered"] += 1
            doc_id += 1
            continue

        # Keep this document
        if source not in output_files:
            output_files[source] = open(CLEAN_DIR / f"{source}.txt", "w")

        # Oversample security data for better ratio. Code is NOT security:
        # it already tokenizes ~2.5x denser than the bytes/4 estimate, and
        # doubling it pushed the mix to 21.6% code / starved security.
        repeats = security_oversample if source not in ("general", "code") else 1
        for _ in range(repeats):
            output_files[source].write(text + "\n\n")
        stats["kept"] += 1
        stats["kept_by_source"][source] += 1
        stats["total_chars"] += len(text) * repeats
        doc_id += 1

        if stats["kept"] % 10000 == 0:
            log(f"  ... kept {stats['kept']:,} / {stats['total_input']:,} docs "
                f"({stats['total_chars'] / 1e6:.0f} MB)")

    # Close files
    for f in output_files.values():
        f.close()

    # Print report
    print(f"\n{'='*60}")
    print(f"  Pipeline Results")
    print(f"{'='*60}")
    print(f"\n  Input documents:  {stats['total_input']:,}")
    print(f"  Output documents: {stats['kept']:,}")
    print(f"  Total text size:  {stats['total_chars'] / 1e6:.1f} MB")
    print(f"  Keep rate:        {stats['kept'] / max(stats['total_input'], 1) * 100:.1f}%")

    print(f"\n  Documents by source:")
    for source, count in sorted(stats["kept_by_source"].items(), key=lambda x: -x[1]):
        mb = 0
        fpath = CLEAN_DIR / f"{source}.txt"
        if fpath.exists():
            mb = fpath.stat().st_size / (1024 * 1024)
        print(f"    {source:<20} {count:>8,} docs  ({mb:.1f} MB)")

    if stats["quality_filtered"]:
        print(f"\n  Quality filtered:")
        for reason, count in stats["quality_filtered"].most_common():
            print(f"    {reason:<20} {count:>8,}")

    if stats["security_filtered"]:
        print(f"\n  Security filtered:")
        for reason, count in stats["security_filtered"].most_common():
            print(f"    {reason:<20} {count:>8,}")

    if stats["dedup_filtered"]:
        print(f"\n  Duplicates removed: {stats['dedup_filtered']:,}")

    print(f"\n  Output directory: {CLEAN_DIR}")
    print(f"  ✅ Cleaning pipeline complete!")
    print(f"  Next step: python data/pipeline/03_tokenize_shard.py")


def show_stats():
    """Show stats for already-cleaned data."""
    print("=" * 60)
    print("  Clean Data Statistics")
    print("=" * 60)

    if not CLEAN_DIR.exists():
        print("  ❌ No cleaned data found. Run the pipeline first.")
        return

    total_mb = 0
    total_docs = 0
    for f in sorted(CLEAN_DIR.glob("*.txt")):
        mb = f.stat().st_size / (1024 * 1024)
        docs = sum(1 for _ in open(f) if _.strip() == "")
        total_mb += mb
        total_docs += docs
        print(f"  {f.name:<25} {mb:>8.1f} MB  ~{docs:,} docs")

    print(f"  {'─'*45}")
    print(f"  {'TOTAL':<25} {total_mb:>8.1f} MB  ~{total_docs:,} docs")


def main():
    parser = argparse.ArgumentParser(description="CyberLLM Data Cleaning Pipeline")
    parser.add_argument("--skip-dedup", action="store_true", help="Skip deduplication (faster)")
    parser.add_argument("--stats", action="store_true", help="Show stats for cleaned data")
    parser.add_argument("--security-oversample", type=int, default=1,
                       help="Repeat security data N times for better ratio (e.g., 5)")
    args = parser.parse_args()

    if args.stats:
        show_stats()
    else:
        run_pipeline(skip_dedup=args.skip_dedup, security_oversample=args.security_oversample)


if __name__ == "__main__":
    main()
