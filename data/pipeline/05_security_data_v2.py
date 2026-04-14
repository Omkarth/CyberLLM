#!/usr/bin/env python3
"""
CyberLLM Security Data Pipeline v2
===================================
Downloads cybersecurity training data from multiple sources.
Drops into data/raw/<source>/ matching the existing project layout.

NEW Sources:
  1. HuggingFace Primus-FineWeb  → data/raw/primus_fineweb/primus_fineweb.txt
  2. HuggingFace Primus-Seed     → data/raw/primus_seed/primus_seed.txt
  3. Stack Exchange (4 sites)     → data/raw/stackexchange/<site>_qa.txt
  4. ArXiv cs.CR abstracts        → data/raw/arxiv/cs_cr_abstracts.txt
  5. GitHub awesome repos         → data/raw/github_security/github_docs.txt
  6. NIST SP 800 series           → data/raw/nist/nist_sp800.txt

EXISTING Sources (v1):
  7. CWE database                 → data/raw/cwe/cwe_weaknesses.txt
  8. Synthetic security corpus    → data/raw/synthetic_security/synthetic.txt
  9. Tool documentation           → data/raw/tool_docs/tool_docs.txt
  (CAPEC + CISA already populated from your earlier runs)

Usage:
  python data/pipeline/05_security_data_v2.py --all
  python data/pipeline/05_security_data_v2.py --hf
  python data/pipeline/05_security_data_v2.py --stackexchange
  python data/pipeline/05_security_data_v2.py --arxiv
  python data/pipeline/05_security_data_v2.py --github
  python data/pipeline/05_security_data_v2.py --nist
  python data/pipeline/05_security_data_v2.py --existing
  python data/pipeline/05_security_data_v2.py --stats
"""

import argparse
import json
import os
import subprocess
import sys
import time
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from html import unescape

# ─── Configuration ───────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # data/pipeline/../../
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# New source directories
PRIMUS_FW_DIR   = RAW_DIR / "primus_fineweb"
PRIMUS_SEED_DIR = RAW_DIR / "primus_seed"
SE_DIR          = RAW_DIR / "stackexchange"
ARXIV_DIR       = RAW_DIR / "arxiv"
GITHUB_DIR      = RAW_DIR / "github_security"
NIST_DIR        = RAW_DIR / "nist"

# Existing source directories
CWE_DIR   = RAW_DIR / "cwe"
CAPEC_DIR = RAW_DIR / "capec"
CISA_DIR  = RAW_DIR / "cisa"
SYNTH_DIR = RAW_DIR / "synthetic_security"
TOOL_DIR  = RAW_DIR / "tool_docs"

CHARS_PER_TOKEN = 4.0

# ─── Utilities ───────────────────────────────────────────────────────────────

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def count_dir_tokens(d: Path) -> int:
    if not d.exists():
        return 0
    total = 0
    for f in d.rglob("*"):
        if f.is_file() and f.suffix in (".txt", ".jsonl", ".json", ".md", ".csv"):
            total += int(f.stat().st_size / CHARS_PER_TOKEN)
    return total

def strip_html(text: str) -> str:
    text = unescape(text)
    text = re.sub(r'<code>(.*?)</code>', r'\1', text, flags=re.DOTALL)
    text = re.sub(r'<pre>(.*?)</pre>', r'\1', text, flags=re.DOTALL)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def install_if_missing(pkg: str, pip_name: str = None):
    try:
        __import__(pkg)
    except ImportError:
        pip_name = pip_name or pkg
        print(f"  Installing {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name, "--break-system-packages", "-q"])


# ═══════════════════════════════════════════════════════════════════════════════
# SOURCE 1 & 2: HuggingFace Primus-FineWeb (~2.57B tokens) + Primus-Seed (~190M)
# ═══════════════════════════════════════════════════════════════════════════════

def download_hf_primus():
    """Stream Primus datasets to .txt files (double-newline separated docs)."""
    install_if_missing("datasets")
    from datasets import load_dataset

    targets = [
        ("Primus-FineWeb", "trendmicro-ailab/Primus-FineWeb", PRIMUS_FW_DIR, "primus_fineweb.txt", "2.57B"),
        ("Primus-Seed",    "trendmicro-ailab/Primus-Seed",    PRIMUS_SEED_DIR, "primus_seed.txt",   "190M"),
    ]

    for name, hf_id, out_dir, out_name, est in targets:
        ensure_dir(out_dir)
        out_path = out_dir / out_name

        if out_path.exists() and out_path.stat().st_size > 1_000_000:
            print(f"  ✓ {name} already downloaded ({out_path.stat().st_size/1e9:.2f} GB)")
            continue

        print(f"\n  Downloading {name} (~{est} tokens) — streaming to disk...")

        try:
            ds = load_dataset(hf_id, split="train", streaming=True)
            count = 0
            total_chars = 0

            with open(out_path, "w", encoding="utf-8") as f:
                for ex in ds:
                    text = None
                    for field in ["text", "content", "document", "passage"]:
                        if field in ex and ex[field]:
                            text = ex[field]
                            break
                    if not text or len(text.strip()) < 50:
                        continue

                    clean = text.strip().replace("\n\n", "\n")
                    f.write(clean + "\n\n")
                    count += 1
                    total_chars += len(clean)

                    if count % 100_000 == 0:
                        print(f"    ... {count:,} docs, ~{int(total_chars/CHARS_PER_TOKEN):,} tokens")

            print(f"  ✓ {name}: {count:,} docs, ~{int(total_chars/CHARS_PER_TOKEN):,} tokens")
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            print(f"    Try manually: pip install datasets")


# ═══════════════════════════════════════════════════════════════════════════════
# SOURCE 3: Stack Exchange Security Sites
# ═══════════════════════════════════════════════════════════════════════════════

SE_SITES = {
    "security":           ("Information Security",
                           "https://archive.org/download/stackexchange/security.stackexchange.com.7z"),
    "crypto":             ("Cryptography",
                           "https://archive.org/download/stackexchange/crypto.stackexchange.com.7z"),
    "reverseengineering": ("Reverse Engineering",
                           "https://archive.org/download/stackexchange/reverseengineering.stackexchange.com.7z"),
    "networkengineering": ("Network Engineering",
                           "https://archive.org/download/stackexchange/networkengineering.stackexchange.com.7z"),
}

def download_stackexchange():
    """Download SE dumps → parse Posts.xml → write Q&A .txt. Needs wget + p7zip-full."""
    ensure_dir(SE_DIR)
    print("\n  Stack Exchange — needs: wget, 7z (p7zip-full)\n")

    for slug, (name, url) in SE_SITES.items():
        out_file    = SE_DIR / f"{slug}_qa.txt"
        archive     = SE_DIR / f"{slug}.7z"
        extract_dir = SE_DIR / f"_tmp_{slug}"

        if out_file.exists() and out_file.stat().st_size > 10_000:
            print(f"  ✓ {name} ({out_file.stat().st_size/1e6:.1f} MB)")
            continue

        print(f"  [{slug}] {name}...", end=" ", flush=True)

        # Download
        if not archive.exists():
            try:
                subprocess.run(["wget", "-q", "--show-progress", "-O", str(archive), url],
                               check=True, timeout=600)
            except Exception as e:
                print(f"DOWNLOAD FAILED: {e}")
                continue

        # Extract
        ensure_dir(extract_dir)
        try:
            subprocess.run(["7z", "x", "-y", f"-o{extract_dir}", str(archive), "Posts.xml"],
                           check=True, capture_output=True, timeout=300)
        except Exception as e:
            print(f"7z FAILED (install p7zip-full): {e}")
            continue

        posts_xml = extract_dir / "Posts.xml"
        if not posts_xml.exists():
            print("Posts.xml not found")
            continue

        # Parse
        questions, answers = {}, {}
        for _, elem in ET.iterparse(str(posts_xml), events=("end",)):
            if elem.tag != "row":
                continue
            pt    = elem.attrib.get("PostTypeId", "")
            body  = strip_html(elem.attrib.get("Body", ""))
            score = int(elem.attrib.get("Score", "0"))
            if pt == "1" and score >= 1 and len(body) > 50:
                questions[elem.attrib.get("Id", "")] = {
                    "title": elem.attrib.get("Title", ""), "body": body, "score": score}
            elif pt == "2" and score >= 1 and len(body) > 50:
                answers.setdefault(elem.attrib.get("ParentId", ""), []).append(
                    {"body": body, "score": score})
            elem.clear()

        # Write
        count, chars = 0, 0
        with open(out_file, "w", encoding="utf-8") as f:
            for qid, q in questions.items():
                if qid not in answers:
                    continue
                best = sorted(answers[qid], key=lambda a: a["score"], reverse=True)[0]
                text = f"Question: {q['title']}\n{q['body']}\n\nAnswer:\n{best['body']}"
                f.write(text + "\n\n")
                count += 1
                chars += len(text)

        print(f"{count:,} Q&A, ~{int(chars/CHARS_PER_TOKEN):,} tokens")

        # Cleanup
        archive.unlink(missing_ok=True)
        import shutil; shutil.rmtree(extract_dir, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SOURCE 4: ArXiv cs.CR Abstracts
# ═══════════════════════════════════════════════════════════════════════════════

def download_arxiv():
    """Fetch cs.CR abstracts via ArXiv API. Rate limited, resumable."""
    ensure_dir(ARXIV_DIR)
    out_file  = ARXIV_DIR / "cs_cr_abstracts.txt"
    prog_file = ARXIV_DIR / ".progress.json"

    if out_file.exists() and out_file.stat().st_size > 5_000_000:
        print(f"  ✓ ArXiv cs.CR ({out_file.stat().st_size/1e6:.1f} MB)")
        return

    print("\n  ArXiv cs.CR abstracts — rate limited (1 req / 3s). Ctrl+C safe.\n")

    import urllib.request, urllib.parse

    base = "http://export.arxiv.org/api/query"
    batch = 200
    start = 0

    if prog_file.exists():
        try:
            start = json.load(open(prog_file)).get("offset", 0)
            print(f"  Resuming from offset {start}")
        except: pass

    mode = "a" if start > 0 else "w"
    fetched, chars = start, 0

    try:
        with open(out_file, mode, encoding="utf-8") as f:
            while True:
                params = urllib.parse.urlencode({
                    "search_query": "cat:cs.CR", "start": start,
                    "max_results": batch, "sortBy": "submittedDate", "sortOrder": "descending"})

                try:
                    with urllib.request.urlopen(f"{base}?{params}", timeout=30) as resp:
                        xml = resp.read().decode("utf-8")
                except Exception as e:
                    print(f"  ✗ Failed at {start}: {e}. Retry in 10s...")
                    time.sleep(10); continue

                xml = re.sub(r'xmlns="[^"]*"', '', xml)
                try:
                    root = ET.fromstring(xml)
                except ET.ParseError:
                    break

                entries = root.findall(".//entry")
                if not entries:
                    break

                for e in entries:
                    title    = (e.findtext("title") or "").strip()
                    abstract = (e.findtext("summary") or "").strip()
                    date     = (e.findtext("published") or "")[:10]
                    cats     = [c.attrib.get("term", "") for c in e.findall("category")]
                    if not abstract or len(abstract) < 100:
                        continue
                    text = f"Title: {title}\nCategories: {', '.join(cats)}\nDate: {date}\n\n{abstract}"
                    f.write(text + "\n\n")
                    fetched += 1; chars += len(text)

                start += batch
                if fetched % 1000 == 0:
                    print(f"    ... {fetched:,} papers, ~{int(chars/CHARS_PER_TOKEN):,} tokens")
                    json.dump({"offset": start}, open(prog_file, "w"))

                time.sleep(3)
    except KeyboardInterrupt:
        json.dump({"offset": start}, open(prog_file, "w"))
        print(f"\n  Interrupted at offset {start}. Resume later.")

    print(f"  ✓ ArXiv: {fetched:,} papers, ~{int(chars/CHARS_PER_TOKEN):,} tokens")


# ═══════════════════════════════════════════════════════════════════════════════
# SOURCE 5: GitHub Awesome Security Repos
# ═══════════════════════════════════════════════════════════════════════════════

GITHUB_REPOS = [
    "meirwah/awesome-incident-response", "fabacab/awesome-cybersecurity-blueteam",
    "enaqx/awesome-pentest", "yeyintminthuhtut/Awesome-Red-Teaming",
    "hslatman/awesome-threat-intelligence",
    "OWASP/wstg", "OWASP/ASVS", "OWASP/CheatSheetSeries", "OWASP/Top10",
    "rshipp/awesome-malware-analysis", "tylerha97/awesome-reversing",
    "toniblyx/my-arsenal-of-aws-security-tools",
    "sbilly/awesome-security", "paragonie/awesome-appsec",
    "Hack-with-Github/Awesome-Hacking", "nixawk/pentest-wiki", "The-Art-of-Hacking/h4cker",
    "cugu/awesome-forensics", "apsdehal/awesome-ctf",
    "decalage2/awesome-security-hardening",
    "hslatman/awesome-industrial-control-system-security",
    "djadmin/awesome-bug-bounty", "ngalongc/bug-bounty-reference",
]

def download_github_repos():
    """Shallow-clone repos, extract markdown, write single .txt file."""
    ensure_dir(GITHUB_DIR)
    out_file = GITHUB_DIR / "github_docs.txt"

    if out_file.exists() and out_file.stat().st_size > 500_000:
        print(f"  ✓ GitHub repos ({out_file.stat().st_size/1e6:.1f} MB)")
        return

    print(f"\n  Cloning {len(GITHUB_REPOS)} repos (shallow)...")
    clone_dir = GITHUB_DIR / "_clones"
    ensure_dir(clone_dir)
    import shutil

    count, chars = 0, 0
    with open(out_file, "w", encoding="utf-8") as f:
        for i, repo in enumerate(GITHUB_REPOS):
            rname = repo.split("/")[-1]
            rdir  = clone_dir / rname
            print(f"  [{i+1}/{len(GITHUB_REPOS)}] {repo}...", end=" ", flush=True)

            if not rdir.exists():
                try:
                    subprocess.run(
                        ["git", "clone", "--depth", "1", "--quiet",
                         f"https://github.com/{repo}.git", str(rdir)],
                        check=True, timeout=120, capture_output=True)
                except Exception as e:
                    print(f"FAILED ({e})"); continue

            skip = {"license.md", "licence.md", "changelog.md",
                    "contributing.md", "code_of_conduct.md"}
            md_files = list(rdir.rglob("*.md")) + list(rdir.rglob("*.rst"))
            dc = 0
            for mf in md_files:
                try:
                    text = mf.read_text(encoding="utf-8", errors="ignore")
                except: continue
                if len(text) < 200 or mf.name.lower() in skip:
                    continue
                f.write(f"--- {repo}/{mf.relative_to(rdir)} ---\n{text.strip()}\n\n")
                count += 1; chars += len(text); dc += 1

            print(f"{dc} docs")
            shutil.rmtree(rdir, ignore_errors=True)

    shutil.rmtree(clone_dir, ignore_errors=True)
    print(f"  ✓ GitHub: {count:,} docs, ~{int(chars/CHARS_PER_TOKEN):,} tokens")


# ═══════════════════════════════════════════════════════════════════════════════
# SOURCE 6: NIST SP 800 Series
# ═══════════════════════════════════════════════════════════════════════════════

NIST_PUBS = [
    ("800-61r2",  "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r2.pdf",
     "Computer Security Incident Handling Guide"),
    ("800-53r5",  "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-53r5.pdf",
     "Security and Privacy Controls"),
    ("800-207",   "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-207.pdf",
     "Zero Trust Architecture"),
    ("800-30r1",  "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-30r1.pdf",
     "Guide for Conducting Risk Assessments"),
    ("csf-2.0",   "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf",
     "Cybersecurity Framework 2.0"),
    ("800-92",    "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-92.pdf",
     "Guide to Computer Security Log Management"),
    ("800-94",    "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-94.pdf",
     "Guide to Intrusion Detection and Prevention Systems"),
    ("800-83r1",  "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-83r1.pdf",
     "Guide to Malware Incident Prevention and Handling"),
    ("800-34r1",  "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-34r1.pdf",
     "Contingency Planning Guide"),
    ("800-40r4",  "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-40r4.pdf",
     "Guide to Enterprise Patch Management"),
    ("800-41r1",  "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-41r1.pdf",
     "Guidelines on Firewalls and Firewall Policy"),
    ("800-144",   "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-144.pdf",
     "Security and Privacy in Public Cloud"),
    ("800-162",   "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-162.pdf",
     "Attribute Based Access Control"),
    ("800-57p1r5","https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-57pt1r5.pdf",
     "Key Management Recommendations"),
    ("800-124r2", "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-124r2.pdf",
     "Mobile Device Security"),
]

def download_nist():
    """Download NIST PDFs, extract text with pdfplumber → single .txt."""
    ensure_dir(NIST_DIR)
    pdf_dir  = NIST_DIR / "pdfs"
    ensure_dir(pdf_dir)
    out_file = NIST_DIR / "nist_sp800.txt"

    if out_file.exists() and out_file.stat().st_size > 500_000:
        print(f"  ✓ NIST SP 800 ({out_file.stat().st_size/1e6:.1f} MB)")
        return

    install_if_missing("pdfplumber")
    import pdfplumber

    print(f"\n  Downloading {len(NIST_PUBS)} NIST publications...")

    count, chars = 0, 0
    with open(out_file, "w", encoding="utf-8") as f:
        for pub_id, url, title in NIST_PUBS:
            pdf = pdf_dir / f"SP_{pub_id}.pdf"
            print(f"  [{pub_id}] {title}...", end=" ", flush=True)

            if not pdf.exists():
                try:
                    subprocess.run(["wget", "-q", "-O", str(pdf), url],
                                   check=True, timeout=120)
                except Exception as e:
                    print(f"DOWNLOAD FAILED ({e})"); continue

            try:
                parts = []
                with pdfplumber.open(str(pdf)) as p:
                    for page in p.pages:
                        t = page.extract_text()
                        if t: parts.append(t)
                full = "\n\n".join(parts)
                if len(full) < 1000:
                    print(f"too short"); continue
                full = re.sub(r'\n{3,}', '\n\n', full)
                full = re.sub(r'[ \t]{2,}', ' ', full)
                f.write(f"NIST SP {pub_id}: {title}\n\n{full}\n\n")
                count += 1; chars += len(full)
                print(f"OK ({len(full):,} chars)")
            except Exception as e:
                print(f"EXTRACT FAILED ({e})")

    print(f"  ✓ NIST: {count} pubs, ~{int(chars/CHARS_PER_TOKEN):,} tokens")


# ═══════════════════════════════════════════════════════════════════════════════
# SOURCE 7: Existing v1 Sources (CWE, Synthetic, Tool Docs)
# ═══════════════════════════════════════════════════════════════════════════════

def download_existing():
    """Fill gaps: CWE (empty dir), synthetic corpus, tool docs."""
    import urllib.request

    # ── CWE (data/raw/cwe/ is empty in your tree) ──
    ensure_dir(CWE_DIR)
    cwe_file = CWE_DIR / "cwe_weaknesses.txt"

    if not cwe_file.exists() or cwe_file.stat().st_size < 10_000:
        print("  Downloading CWE database...")
        try:
            zip_path = CWE_DIR / "cwe.zip"
            urllib.request.urlretrieve(
                "https://cwe.mitre.org/data/xml/cwec_latest.xml.zip", str(zip_path))
            import zipfile
            with zipfile.ZipFile(str(zip_path), 'r') as z:
                z.extractall(str(CWE_DIR))

            xml_files = list(CWE_DIR.glob("cwec_*.xml"))
            if xml_files:
                count = 0
                with open(cwe_file, "w", encoding="utf-8") as f:
                    tree = ET.parse(str(xml_files[0]))
                    root = tree.getroot()
                    ns = {"cwe": "http://cwe.mitre.org/cwe-7"}
                    for w in root.findall(".//cwe:Weakness", ns):
                        cid  = w.attrib.get("ID", "")
                        name = w.attrib.get("Name", "")
                        d_el = w.find("cwe:Description", ns)
                        desc = d_el.text if d_el is not None else ""
                        e_el = w.find("cwe:Extended_Description", ns)
                        ext  = ET.tostring(e_el, encoding="unicode", method="text") if e_el is not None else ""
                        if desc:
                            f.write(f"CWE-{cid}: {name}\n{desc}")
                            if ext: f.write(f"\n{ext}")
                            f.write("\n\n")
                            count += 1
                print(f"  ✓ CWE: {count} weaknesses")

            zip_path.unlink(missing_ok=True)
            for xf in xml_files: xf.unlink(missing_ok=True)
        except Exception as e:
            print(f"  ✗ CWE failed: {e}")
    else:
        print("  ✓ CWE already exists")

    # ── CAPEC / CISA (already populated) ──
    if (CAPEC_DIR / "capec_patterns.txt").exists():
        print("  ✓ CAPEC already exists")
    else:
        print("  ⚠ CAPEC empty — run original 05_security_data.py --all")

    if (CISA_DIR / "cisa_kev.txt").exists():
        print("  ✓ CISA KEV already exists")
    else:
        print("  ⚠ CISA empty — run original 05_security_data.py --all")

    # ── Synthetic Corpus ──
    ensure_dir(SYNTH_DIR)
    synth_file = SYNTH_DIR / "synthetic.txt"
    if not synth_file.exists() or synth_file.stat().st_size < 5_000:
        print("  Generating synthetic security corpus...")
        _write_synthetic(synth_file)
    else:
        print("  ✓ Synthetic corpus already exists")

    # ── Tool Docs ──
    ensure_dir(TOOL_DIR)
    tool_file = TOOL_DIR / "tool_docs.txt"
    if not tool_file.exists() or tool_file.stat().st_size < 3_000:
        print("  Generating tool documentation...")
        _write_tool_docs(tool_file)
    else:
        print("  ✓ Tool docs already exist")


def _write_synthetic(path: Path):
    """Expanded synthetic security training documents."""
    docs = [
        # IR Playbooks
        "Ransomware Incident Response Playbook\n\n"
        "Upon detection through EDR alerts or user reports, immediately isolate affected systems by disabling network interfaces. "
        "Preserve forensic evidence by capturing memory dumps before remediation. "
        "Identify the ransomware variant using file hashes and ransom note analysis. "
        "Check for lateral movement: unusual SMB traffic, PsExec usage, WMI remote execution. "
        "Verify backup integrity before restoration. Never pay ransom without executive and legal approval. "
        "Document all actions with precise timestamps in the incident tracking system.",

        "Phishing Incident Response Playbook\n\n"
        "Examine email headers to identify the true sending IP and domain. "
        "Check for lookalike domains using homoglyph techniques. Detonate URLs in sandboxed environment. "
        "Search mail gateway for all recipients of the same campaign. "
        "If credentials entered, force password resets and revoke active sessions immediately. "
        "Check auth logs for logins from unusual IPs following the phishing timeframe. "
        "Block sending domain and phishing URL at email gateway and web proxy.",

        "Data Exfiltration Response Playbook\n\n"
        "Monitor DNS logs for long subdomain queries indicating tunneling. "
        "Review DLP alerts for large transfers to personal cloud storage. Check proxy logs for paste sites. "
        "Analyze NetFlow data for sustained outbound connections with high data volumes. "
        "Identify data classification level. Preserve logs with chain of custody documentation. "
        "Determine notification obligations under GDPR, HIPAA, or breach notification laws.",

        "Insider Threat Response Playbook\n\n"
        "Coordinate with HR and Legal before monitoring specific employees. "
        "Review access logs for after-hours activity on sensitive systems. "
        "Check for mass downloads or access outside normal job scope. Monitor unauthorized USB or cloud storage. "
        "Analyze badge logs for physical access anomalies. Document findings with timestamps. "
        "Restrict access incrementally to avoid alerting the subject.",

        "Supply Chain Compromise Response Playbook\n\n"
        "Inventory all systems running affected software. Check SBOMs for affected library versions. "
        "Review update mechanisms for tampering and unexpected code signing certs. "
        "Analyze network connections from affected software for C2. Coordinate with vendor for IOCs. "
        "Implement application allowlisting. Consider reverting to known-good version.",

        # Architecture
        "Zero Trust Network Architecture\n\n"
        "Every access request is continuously verified against identity, device health, and context. "
        "Implement micro-segmentation to limit lateral movement. Deploy identity-aware proxies. "
        "Use MFA for all sensitive resources. Monitor inter-segment traffic. "
        "Implement JIT/JEA provisioning. Encrypt all data in transit regardless of location.",

        "SOC Architecture and Tooling\n\n"
        "SIEM as central correlation engine ingesting logs from endpoints, network, cloud, identity. "
        "EDR on all endpoints for deep telemetry. SOAR for automated triage. TIP for alert enrichment. "
        "Tiered roles: T1 triage, T2 investigation, T3 threat hunting and malware analysis.",

        "Cloud Security Architecture\n\n"
        "Shared responsibility model. CSPM for misconfiguration detection. CWPP for containers and serverless. "
        "Cloud-native logging to SIEM. Identity federation with on-prem directory. "
        "IaC for baseline enforcement and drift detection. CASB for cloud data movement monitoring.",

        # Pentest
        "External Penetration Testing Methodology\n\n"
        "Passive recon: OSINT, DNS enumeration, cert transparency, LinkedIn enumeration. "
        "Active scanning with Nmap. Check CVE databases for known vulns. "
        "Test OWASP Top 10: SQLi, XSS, broken auth, insecure deserialization. "
        "Credential stuffing against exposed portals. Document with CVSS-scored findings.",

        "Internal Network Penetration Testing\n\n"
        "Capture broadcast protocols (LLMNR, NBT-NS, mDNS) with Responder. "
        "Enumerate AD with BloodHound. Extract hashes from memory. "
        "Test Kerberoasting and AS-REP roasting. Lateral movement: PTH, PTT, overpass-the-hash. "
        "Privesc: unquoted service paths, DLL hijacking, token impersonation.",

        "Web Application Security Testing\n\n"
        "Map attack surface: endpoints, parameters, input fields. "
        "Test auth: password policy, lockout, session mgmt, MFA bypass. "
        "Check authz: horizontal and vertical privesc. Test injection: SQL, OS, LDAP, template. "
        "File uploads: unrestricted types, path traversal. Business logic: race conditions, parameter tampering. "
        "APIs: mass assignment, BOLA, excessive data exposure.",

        # Forensics
        "Memory Forensics Analysis\n\n"
        "Acquire with WinPmem or LiME. Analyze with Volatility: processes, connections, modules, injected code. "
        "Look for process hollowing and mismatched image paths. Check MBR and kernel hooks for rootkits. "
        "Extract encryption keys, passwords, clipboard. Analyze registry hives for execution and USB history.",

        "Disk Forensics and Evidence Collection\n\n"
        "Create forensic images with write-blockers. Verify hashes. "
        "Analyze deleted files, ADS, slack space. Browser artifacts: history, cache, cookies, saved creds. "
        "Windows Event Logs: logon events, privesc, process creation. "
        "Prefetch and shimcache for execution history. Detect timestomping and log clearing.",

        "Network Forensics and Traffic Analysis\n\n"
        "Full packet capture at egress with Zeek, Suricata, or tcpdump. "
        "NetFlow analysis for patterns, volumes, timing. HTTP beaconing detection for C2. "
        "DNS analysis for DGA patterns and tunneling. Correlate network with host evidence.",

        # Threat Hunting
        "Threat Hunting with MITRE ATT&CK\n\n"
        "Initial Access: unusual attachments, ISO mounts, HTML smuggling. "
        "Execution: encoded PowerShell, download cradles, AMSI bypass. "
        "Persistence: scheduled tasks, registry run keys, WMI subscriptions. "
        "Defense Evasion: process injection, LSASS manipulation, ETW patching. "
        "Lateral Movement: remote service creation, WinRM, RDP logs.",

        "Hunting Living-off-the-Land Techniques\n\n"
        "Monitor certutil for downloads/encoding. Track mshta.exe and msiexec.exe with remote payloads. "
        "Alert on bitsadmin file transfers. Watch wmic.exe remote calls. "
        "Monitor rundll32 with unusual DLLs. Track regsvr32 squiblydoo AppLocker bypass. "
        "Analyze schtasks creating tasks with scripts from temp directories.",
    ]

    with open(path, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(doc + "\n\n")
    print(f"  ✓ Synthetic: {len(docs)} docs, ~{int(sum(len(d) for d in docs)/CHARS_PER_TOKEN):,} tokens")


def _write_tool_docs(path: Path):
    """Security tool documentation corpus."""
    tools = [
        "Nmap Network Scanner\n\n"
        "Host discovery: nmap -sn 192.168.1.0/24 (ping sweep). SYN scan: nmap -sS target (stealth). "
        "Version detection: nmap -sV. OS detection: nmap -O. Script scan: nmap --script=vuln. "
        "Aggressive: nmap -A. Timing: -T0 paranoid to -T5 insane.",

        "Wireshark Packet Analysis\n\n"
        "Capture filters (BPF): 'tcp port 80'. Display filters: 'http.request.method == POST'. "
        "Follow TCP streams. Statistics > Conversations for top talkers. Export HTTP objects. "
        "tshark for CLI. Look for cleartext creds in HTTP, FTP, Telnet, SMTP.",

        "YARA Rules for Malware Detection\n\n"
        "Rules: name, metadata, strings, condition. Text strings match ASCII/wide. "
        "Hex strings with wildcards. Regex for variable content. "
        "PE module for headers, imports, sections. Deploy via EDR for real-time detection.",

        "Splunk SPL for Security\n\n"
        "Failed logins: index=security EventCode=4625. "
        "Brute force: stats count by src_ip | where count>10. "
        "Lateral movement: EventCode=4624 LogonType=3 | stats dc(host) by src_ip. "
        "PowerShell: index=sysmon EventCode=1 Image=*powershell* | table CommandLine.",

        "Volatility Memory Forensics\n\n"
        "List processes: pslist. Process tree: pstree. Network: netscan. "
        "DLLs: dlllist -p PID. Injected code: malfind. Registry: hivelist + printkey. "
        "Command history: cmdline, consoles. Files: filescan + dumpfiles.",

        "Suricata IDS/IPS\n\n"
        "Rules: alert http any any -> any any (msg; content; sid). "
        "Multi-threaded for high-speed networks. EVE JSON for SIEM. "
        "Protocol parsing: HTTP, TLS, DNS, SMB, SSH. File extraction + MD5 logging. "
        "Lua scripting for custom detection.",
    ]

    with open(path, "w", encoding="utf-8") as f:
        for t in tools:
            f.write(t + "\n\n")
    print(f"  ✓ Tool docs: {len(tools)} tools")


# ═══════════════════════════════════════════════════════════════════════════════
# STATS
# ═══════════════════════════════════════════════════════════════════════════════

def show_stats():
    print("\n" + "=" * 70)
    print("  CyberLLM Data Pipeline v2 — Token Estimates")
    print("=" * 70)

    sources = [
        ("Primus-FineWeb (HuggingFace)",     PRIMUS_FW_DIR),
        ("Primus-Seed (HuggingFace)",        PRIMUS_SEED_DIR),
        ("Stack Exchange (4 sites)",          SE_DIR),
        ("ArXiv cs.CR",                       ARXIV_DIR),
        ("GitHub Security Repos",             GITHUB_DIR),
        ("NIST SP 800 Series",                NIST_DIR),
        ("CWE Database",                      CWE_DIR),
        ("CAPEC Patterns",                    CAPEC_DIR),
        ("CISA KEV Catalog",                  CISA_DIR),
        ("Synthetic Corpus",                  SYNTH_DIR),
        ("Tool Documentation",                TOOL_DIR),
        ("HF Security Extra",                RAW_DIR / "hf_security"),
        ("NVD/CVE Descriptions",              RAW_DIR / "nvd"),
        ("MITRE ATT&CK",                     RAW_DIR / "mitre"),
        ("Security RFCs",                     RAW_DIR / "rfcs"),
        ("Security Wikipedia",                RAW_DIR / "wikipedia"),
        ("Security Code",                     RAW_DIR / "code"),
    ]

    sec_total = 0
    print(f"\n  {'Source':<40} {'Tokens':>15} {'Size':>8}")
    print("  " + "-" * 65)

    for name, d in sources:
        tok = count_dir_tokens(d)
        sec_total += tok
        if tok > 0:
            sz = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6
            print(f"  ✓ {name:<38} {tok:>15,}  {sz:>6.1f}MB")
        else:
            print(f"  ✗ {name:<38} {'—':>15}")

    print("  " + "-" * 65)
    print(f"    {'SECURITY TOTAL':<38} {sec_total:>15,}")

    gen = count_dir_tokens(RAW_DIR/"fineweb") + count_dir_tokens(RAW_DIR/"general")
    print(f"\n    {'FineWeb-Edu + General':<38} {gen:>15,}")
    grand = sec_total + gen
    print(f"    {'GRAND TOTAL':<38} {grand:>15,}")
    print(f"    {'Target':<38} {'5,000,000,000':>15}")
    print(f"    {'Coverage':<38} {(grand/5e9)*100:>14.1f}%")

    if sec_total > 2_000_000_000:
        print(f"\n  💡 {sec_total/1e9:.1f}B security tokens — reduce --security-oversample to 2 or 1")
    print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="CyberLLM Security Data Pipeline v2")
    parser.add_argument("--all",           action="store_true")
    parser.add_argument("--hf",            action="store_true", help="HuggingFace Primus")
    parser.add_argument("--stackexchange", action="store_true", help="Stack Exchange dumps")
    parser.add_argument("--arxiv",         action="store_true", help="ArXiv cs.CR")
    parser.add_argument("--github",        action="store_true", help="GitHub repos")
    parser.add_argument("--nist",          action="store_true", help="NIST SP 800")
    parser.add_argument("--existing",      action="store_true", help="CWE/Synthetic/Tools")
    parser.add_argument("--stats",         action="store_true", help="Token estimates")
    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help(); return

    print("\n" + "=" * 50)
    print("  CyberLLM Security Data Pipeline v2")
    print("=" * 50)

    if args.all or args.hf:            print("\n[1/6] HuggingFace Primus"); download_hf_primus()
    if args.all or args.stackexchange: print("\n[2/6] Stack Exchange");     download_stackexchange()
    if args.all or args.arxiv:         print("\n[3/6] ArXiv cs.CR");        download_arxiv()
    if args.all or args.github:        print("\n[4/6] GitHub Repos");       download_github_repos()
    if args.all or args.nist:          print("\n[5/6] NIST SP 800");        download_nist()
    if args.all or args.existing:      print("\n[6/6] Existing Sources");   download_existing()
    if args.all or args.stats:         show_stats()

    print("\n✅ Done! Next: python data/pipeline/02_clean_filter.py\n")

if __name__ == "__main__":
    main()
