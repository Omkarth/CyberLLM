#!/usr/bin/env python3
"""
CyberLLM — Phase 2B: Data Collection Pipeline
Downloads and assembles the cybersecurity pretraining corpus.

Sources:
  1. General English text (SlimPajama/C4 subset) — language competence
  2. NVD CVE database — vulnerability knowledge
  3. MITRE ATT&CK STIX data — threat techniques
  4. Security StackExchange — Q&A format
  5. RFC documents — protocol knowledge
  6. Security-focused Wikipedia — broad coverage
  7. Code samples (Python/Bash/YAML) — tool/script understanding

Usage:
    # Download all sources
    python data/pipeline/01_download.py --all

    # Download specific source
    python data/pipeline/01_download.py --source nvd
    python data/pipeline/01_download.py --source general
    python data/pipeline/01_download.py --source mitre

    # Check what's downloaded
    python data/pipeline/01_download.py --status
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
# Source 1: General English Text
# ============================================================================
def download_general_text(target_mb: int = 2000):
    """
    Download general English text for language competence.
    Target: ~2 GB from C4 or SlimPajama.
    """
    outdir = RAW_DIR / "general"
    ensure_dir(outdir)
    outfile = outdir / "general_english.txt"

    if outfile.exists() and file_size_mb(outfile) > target_mb * 0.5:
        log(f"⏭️  Already exists: {outfile.name} ({file_size_mb(outfile):.0f} MB)")
        return

    log(f"Downloading general English text (target: {target_mb} MB)...")

    from datasets import load_dataset

    target_bytes = target_mb * 1024 * 1024
    total = 0
    docs = 0

    # Datasets to try in order (name, config_or_None)
    datasets_to_try = [
        ("HuggingFaceFW/fineweb-edu-score-2", None),  # High-quality web text
        ("allenai/c4", "en"),                           # C4 English subset
    ]

    for ds_name, ds_config in datasets_to_try:
        try:
            log(f"Trying {ds_name} (config={ds_config})...")
            if ds_config:
                ds = load_dataset(ds_name, ds_config, split="train", streaming=True)
            else:
                ds = load_dataset(ds_name, split="train", streaming=True)
            with open(outfile, "w") as f:
                for row in ds:
                    text = row.get("text", "")
                    if len(text) < 100:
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

    log("❌ Could not download general text. Add manually to data/raw/general/")


# ============================================================================
# Source 2: NVD CVE Database
# ============================================================================
def download_nvd_cves():
    """
    Download CVE descriptions from NIST NVD.
    Uses the NVD 2.0 API (public, no key needed but rate-limited).
    """
    outdir = RAW_DIR / "nvd"
    ensure_dir(outdir)
    outfile = outdir / "cve_descriptions.jsonl"

    if outfile.exists() and file_size_mb(outfile) > 50:
        log(f"⏭️  Already exists: {outfile.name} ({file_size_mb(outfile):.0f} MB)")
        return

    log("Downloading CVE data from NVD API...")
    log("Note: NVD API is rate-limited (5 req/30s without key). This takes ~2-4 hours.")
    log("Get a free API key at https://nvd.nist.gov/developers/request-an-api-key for 50 req/30s")

    import urllib.request
    import urllib.parse

    base_url = "https://services.nvd.nist.gov/rest/json/cves/2.0"
    results_per_page = 2000
    start_index = 0
    total_results = None
    all_cves = []

    api_key = os.environ.get("NVD_API_KEY", "")
    headers = {}
    if api_key:
        headers["apiKey"] = api_key
        delay = 0.6  # 50 req/30s with key
        log("Using NVD API key (faster downloads)")
    else:
        delay = 6.0  # 5 req/30s without key
        log("No NVD_API_KEY set — using slow rate limit (set key for 10x speed)")

    try:
        while True:
            params = urllib.parse.urlencode({
                "startIndex": start_index,
                "resultsPerPage": results_per_page,
            })
            url = f"{base_url}?{params}"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode())

            if total_results is None:
                total_results = data.get("totalResults", 0)
                log(f"Total CVEs in NVD: {total_results:,}")

            vulnerabilities = data.get("vulnerabilities", [])
            if not vulnerabilities:
                break

            for vuln in vulnerabilities:
                cve = vuln.get("cve", {})
                cve_id = cve.get("id", "")
                descriptions = cve.get("descriptions", [])
                en_desc = ""
                for d in descriptions:
                    if d.get("lang") == "en":
                        en_desc = d.get("value", "")
                        break

                # Extract CVSS if available
                metrics = cve.get("metrics", {})
                cvss_score = ""
                cvss_severity = ""
                for version in ["cvssMetricV31", "cvssMetricV30", "cvssMetricV2"]:
                    if version in metrics and metrics[version]:
                        cvss_data = metrics[version][0].get("cvssData", {})
                        cvss_score = str(cvss_data.get("baseScore", ""))
                        cvss_severity = cvss_data.get("baseSeverity", "")
                        break

                # Extract affected products
                configurations = cve.get("configurations", [])
                products = []
                for config in configurations:
                    for node in config.get("nodes", []):
                        for match in node.get("cpeMatch", []):
                            criteria = match.get("criteria", "")
                            if criteria:
                                parts = criteria.split(":")
                                if len(parts) >= 5:
                                    products.append(f"{parts[3]}:{parts[4]}")

                if en_desc:
                    record = {
                        "id": cve_id,
                        "description": en_desc,
                        "cvss_score": cvss_score,
                        "cvss_severity": cvss_severity,
                        "products": products[:10],  # Top 10
                        "published": cve.get("published", ""),
                    }
                    all_cves.append(record)

            start_index += results_per_page
            log(f"  ... {len(all_cves):,} / {total_results:,} CVEs")

            if start_index >= total_results:
                break

            time.sleep(delay)

    except KeyboardInterrupt:
        log(f"⚠️  Interrupted at {len(all_cves):,} CVEs. Saving partial data...")
    except Exception as e:
        log(f"⚠️  NVD API error: {e}. Saving {len(all_cves):,} CVEs collected so far...")

    # Save
    with open(outfile, "w") as f:
        for cve in all_cves:
            f.write(json.dumps(cve) + "\n")

    log(f"✅ Saved {len(all_cves):,} CVEs to {outfile.name} ({file_size_mb(outfile):.1f} MB)")


# ============================================================================
# Source 3: MITRE ATT&CK
# ============================================================================
def download_mitre_attack():
    """Download MITRE ATT&CK STIX data and extract technique descriptions."""
    outdir = RAW_DIR / "mitre"
    ensure_dir(outdir)
    outfile = outdir / "attack_techniques.jsonl"

    if outfile.exists() and file_size_mb(outfile) > 0.1:
        log(f"⏭️  Already exists: {outfile.name}")
        return

    log("Downloading MITRE ATT&CK enterprise data...")

    import urllib.request

    stix_url = "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"

    try:
        req = urllib.request.Request(stix_url)
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode())

        objects = data.get("objects", [])
        techniques = []

        for obj in objects:
            if obj.get("type") == "attack-pattern":
                technique = {
                    "id": "",
                    "name": obj.get("name", ""),
                    "description": obj.get("description", ""),
                    "platforms": obj.get("x_mitre_platforms", []),
                    "detection": obj.get("x_mitre_detection", ""),
                    "kill_chain": [],
                }

                # Extract technique ID (e.g., T1059)
                for ref in obj.get("external_references", []):
                    if ref.get("source_name") == "mitre-attack":
                        technique["id"] = ref.get("external_id", "")
                        break

                # Extract kill chain phases
                for phase in obj.get("kill_chain_phases", []):
                    technique["kill_chain"].append(phase.get("phase_name", ""))

                if technique["description"]:
                    techniques.append(technique)

        # Also extract mitigations
        mitigations = []
        for obj in objects:
            if obj.get("type") == "course-of-action":
                mit = {
                    "id": "",
                    "name": obj.get("name", ""),
                    "description": obj.get("description", ""),
                }
                for ref in obj.get("external_references", []):
                    if ref.get("source_name") == "mitre-attack":
                        mit["id"] = ref.get("external_id", "")
                        break
                if mit["description"]:
                    mitigations.append(mit)

        # Save
        with open(outfile, "w") as f:
            for t in techniques:
                f.write(json.dumps({"type": "technique", **t}) + "\n")
            for m in mitigations:
                f.write(json.dumps({"type": "mitigation", **m}) + "\n")

        log(f"✅ Saved {len(techniques)} techniques + {len(mitigations)} mitigations")

    except Exception as e:
        log(f"❌ MITRE download failed: {e}")


# ============================================================================
# Source 4: Security StackExchange
# ============================================================================
def download_security_stackexchange():
    """
    Download security Q&A from StackExchange data dump.
    Note: Full dump requires separate download from archive.org.
    This uses the HuggingFace hosted version if available.
    """
    outdir = RAW_DIR / "stackexchange"
    ensure_dir(outdir)
    outfile = outdir / "security_qa.jsonl"

    if outfile.exists() and file_size_mb(outfile) > 1:
        log(f"⏭️  Already exists: {outfile.name}")
        return

    log("Downloading Security StackExchange data...")

    try:
        from datasets import load_dataset

        # Try HF hosted version
        ds = load_dataset(
            "flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl",
            split="train",
            streaming=True,
        )

        security_keywords = {
            "security", "vulnerability", "exploit", "encryption", "malware",
            "firewall", "password", "authentication", "ssl", "tls", "ssh",
            "injection", "xss", "csrf", "penetration", "hacking", "phishing",
            "ransomware", "antivirus", "certificate", "oauth", "token",
            "privilege", "backdoor", "forensic", "incident", "compliance",
        }

        records = []
        checked = 0
        for row in ds:
            title = row.get("title_body", row.get("title", "")).lower()
            if any(kw in title for kw in security_keywords):
                record = {
                    "title": row.get("title_body", row.get("title", "")),
                    "body": row.get("body", ""),
                    "answer": row.get("best_answer", row.get("answer", "")),
                    "score": row.get("score", 0),
                }
                if len(record.get("answer", "")) > 50:
                    records.append(record)

            checked += 1
            if checked % 50000 == 0:
                log(f"  ... scanned {checked:,} posts, found {len(records):,} security-related")
            if len(records) >= 20000 or checked >= 2000000:
                break

        with open(outfile, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        log(f"✅ Saved {len(records):,} security Q&A pairs")

    except Exception as e:
        log(f"⚠️  StackExchange download failed: {e}")
        log(f"   You can manually download from: https://archive.org/details/stackexchange")
        outfile.write_text("")


# ============================================================================
# Source 5: RFC Documents
# ============================================================================
def download_rfcs():
    """Download security-relevant RFC documents."""
    outdir = RAW_DIR / "rfcs"
    ensure_dir(outdir)
    outfile = outdir / "security_rfcs.txt"

    if outfile.exists() and file_size_mb(outfile) > 1:
        log(f"⏭️  Already exists: {outfile.name}")
        return

    log("Downloading security-relevant RFCs...")

    import urllib.request

    # Key security and networking RFCs
    rfc_numbers = [
        # TLS / Crypto
        8446,  # TLS 1.3
        5246,  # TLS 1.2
        7519,  # JWT
        7518,  # JWA (JSON Web Algorithms)
        6749,  # OAuth 2.0
        7617,  # HTTP Basic Auth
        # Network Security
        4301,  # IPsec Architecture
        4251,  # SSH Protocol
        7489,  # DMARC
        7208,  # SPF
        6376,  # DKIM
        # HTTP
        9110,  # HTTP Semantics
        9113,  # HTTP/2
        9114,  # HTTP/3
        # DNS
        1035,  # DNS
        8484,  # DNS over HTTPS
        7858,  # DNS over TLS
        # Core Protocols
        793,   # TCP
        768,   # UDP
        791,   # IP
        826,   # ARP
        2131,  # DHCP
        # Security Concepts
        4949,  # Internet Security Glossary
        2828,  # Security Glossary
        3552,  # Security Considerations Guidelines
        6961,  # TLS Multiple Certificate Status
    ]

    collected = []
    for rfc_num in rfc_numbers:
        url = f"https://www.rfc-editor.org/rfc/rfc{rfc_num}.txt"
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=15) as resp:
                text = resp.read().decode("utf-8", errors="replace")
                collected.append(f"=== RFC {rfc_num} ===\n{text}\n\n")
                log(f"  ✅ RFC {rfc_num}")
        except Exception as e:
            log(f"  ⏭️  RFC {rfc_num}: {e}")
        time.sleep(0.5)  # Be polite

    with open(outfile, "w") as f:
        f.write("\n".join(collected))

    log(f"✅ Saved {len(collected)} RFCs ({file_size_mb(outfile):.1f} MB)")


# ============================================================================
# Source 6: Security Wikipedia Articles
# ============================================================================
def download_security_wikipedia():
    """Download cybersecurity-related Wikipedia articles."""
    outdir = RAW_DIR / "wikipedia"
    ensure_dir(outdir)
    outfile = outdir / "security_articles.txt"

    if outfile.exists() and file_size_mb(outfile) > 1:
        log(f"⏭️  Already exists: {outfile.name}")
        return

    log("Downloading security-related Wikipedia articles...")

    try:
        from datasets import load_dataset

        ds = load_dataset("wikipedia", "20220301.en", split="train",
                         streaming=True)

        security_keywords = {
            "cybersecurity", "computer security", "information security",
            "network security", "malware", "ransomware", "phishing",
            "vulnerability", "exploit", "zero-day", "buffer overflow",
            "sql injection", "cross-site scripting", "denial of service",
            "man-in-the-middle", "encryption", "cryptography", "aes",
            "rsa", "public key", "digital signature", "firewall",
            "intrusion detection", "penetration testing", "security audit",
            "data breach", "identity theft", "social engineering",
            "botnet", "trojan horse", "rootkit", "spyware", "keylogger",
            "advanced persistent threat", "cert", "nist", "iso 27001",
            "computer forensics", "incident response", "threat intelligence",
            "siem", "security operations center", "vulnerability scanning",
            "common vulnerabilities", "owasp", "web application security",
            "api security", "cloud security", "container security",
            "zero trust", "authentication", "authorization", "oauth",
            "kerberos", "ldap", "active directory", "ssl", "tls",
            "vpn", "ipsec", "wireguard",
        }

        articles = []
        scanned = 0
        for row in ds:
            title_lower = row.get("title", "").lower()
            text = row.get("text", "")

            if any(kw in title_lower for kw in security_keywords) and len(text) > 500:
                articles.append(f"# {row['title']}\n\n{text}")
                if len(articles) % 100 == 0:
                    log(f"  ... found {len(articles)} security articles")

            scanned += 1
            if len(articles) >= 2000 or scanned >= 5000000:
                break

        with open(outfile, "w") as f:
            f.write("\n\n---\n\n".join(articles))

        log(f"✅ Saved {len(articles)} Wikipedia articles ({file_size_mb(outfile):.1f} MB)")

    except Exception as e:
        log(f"⚠️  Wikipedia download failed: {e}")
        outfile.write_text("")


# ============================================================================
# Status Report
# ============================================================================
def print_status():
    """Print status of all downloaded data sources."""
    print("=" * 60)
    print("  CyberLLM Data Collection Status")
    print("=" * 60)

    sources = [
        ("General English", RAW_DIR / "general" / "general_english.txt", "2000 MB"),
        ("NVD CVEs", RAW_DIR / "nvd" / "cve_descriptions.jsonl", "200+ MB"),
        ("MITRE ATT&CK", RAW_DIR / "mitre" / "attack_techniques.jsonl", "5+ MB"),
        ("StackExchange", RAW_DIR / "stackexchange" / "security_qa.jsonl", "10+ MB"),
        ("RFCs", RAW_DIR / "rfcs" / "security_rfcs.txt", "20+ MB"),
        ("Wikipedia", RAW_DIR / "wikipedia" / "security_articles.txt", "50+ MB"),
    ]

    total_mb = 0
    print(f"\n  {'Source':<22} {'Status':>8} {'Size':>10} {'Target':>10}")
    print(f"  {'─'*55}")

    for name, path, target in sources:
        if path.exists() and path.stat().st_size > 0:
            mb = file_size_mb(path)
            total_mb += mb
            print(f"  {name:<22} {'✅':>8} {mb:>8.1f} MB {target:>10}")
        else:
            print(f"  {name:<22} {'❌':>8} {'—':>10} {target:>10}")

    print(f"  {'─'*55}")
    print(f"  {'TOTAL':<22} {'':>8} {total_mb:>8.1f} MB")

    if total_mb > 100:
        print(f"\n  ✅ Enough data to proceed to cleaning pipeline")
    else:
        print(f"\n  ⚠️  Need more data. Run: python data/pipeline/01_download.py --all")


# ============================================================================
# CLI
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="CyberLLM Data Collection")
    parser.add_argument("--all", action="store_true", help="Download all sources")
    parser.add_argument("--source", type=str, choices=[
        "general", "nvd", "mitre", "stackexchange", "rfcs", "wikipedia"
    ], help="Download a specific source")
    parser.add_argument("--status", action="store_true", help="Show download status")
    parser.add_argument("--general-mb", type=int, default=2000,
                       help="Target size for general text in MB (default: 2000)")

    args = parser.parse_args()

    if args.status:
        print_status()
        return

    if not args.all and not args.source:
        parser.print_help()
        print("\n  Example: python data/pipeline/01_download.py --all")
        return

    ensure_dir(RAW_DIR)

    source_map = {
        "general": lambda: download_general_text(args.general_mb),
        "nvd": download_nvd_cves,
        "mitre": download_mitre_attack,
        "stackexchange": download_security_stackexchange,
        "rfcs": download_rfcs,
        "wikipedia": download_security_wikipedia,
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
