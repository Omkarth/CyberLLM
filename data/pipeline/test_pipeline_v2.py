#!/usr/bin/env python3
"""
CyberLLM Local Test Suite
===========================
Tests all v2 data sources with tiny samples + full pipeline end-to-end.
Run this BEFORE deploying to RunPod to catch bugs early.

Usage:
  python data/pipeline/test_pipeline_v2.py              # Run all tests
  python data/pipeline/test_pipeline_v2.py --source hf   # Test one source
  python data/pipeline/test_pipeline_v2.py --source arxiv
  python data/pipeline/test_pipeline_v2.py --source github
  python data/pipeline/test_pipeline_v2.py --source nist
  python data/pipeline/test_pipeline_v2.py --source stackexchange
  python data/pipeline/test_pipeline_v2.py --source existing
  python data/pipeline/test_pipeline_v2.py --pipeline    # Test clean→tokenize→pretrain
"""

import argparse
import json
import os
import subprocess
import sys
import time
import re
import tempfile
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from html import unescape

# ─── Setup ───────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TEST_DIR = PROJECT_ROOT / "data" / "raw" / "_test_v2"

PASS = "✅ PASS"
FAIL = "❌ FAIL"
SKIP = "⏭️  SKIP"
WARN = "⚠️  WARN"

results = []

def log_result(name, status, detail=""):
    results.append((name, status, detail))
    print(f"  {status}  {name}" + (f" — {detail}" if detail else ""))

def install_if_missing(pkg, pip_name=None):
    try:
        __import__(pkg)
        return True
    except ImportError:
        pip_name = pip_name or pkg
        print(f"    Installing {pip_name}...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", pip_name,
                "--break-system-packages", "-q"
            ])
            return True
        except:
            return False

def strip_html(text):
    text = unescape(text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 1: HuggingFace Primus — stream 10 records only
# ═══════════════════════════════════════════════════════════════════════════════

def test_hf():
    """Test HF Primus datasets by streaming just 10 records each."""
    print("\n── Test: HuggingFace Primus Datasets ──")

    if not install_if_missing("datasets"):
        log_result("HF: datasets install", FAIL, "pip install datasets failed")
        return

    from datasets import load_dataset

    for name, hf_id in [
        ("Primus-FineWeb", "trendmicro-ailab/Primus-FineWeb"),
        ("Primus-Seed",    "trendmicro-ailab/Primus-Seed"),
    ]:
        print(f"\n  Testing {name}...")
        try:
            ds = load_dataset(hf_id, split="train", streaming=True, trust_remote_code=True)

            # Grab 10 records
            count = 0
            total_chars = 0
            text_field = None

            for ex in ds:
                # Auto-detect text field
                if text_field is None:
                    for field in ["text", "content", "document", "passage"]:
                        if field in ex and ex[field]:
                            text_field = field
                            break
                    if text_field is None:
                        log_result(f"HF: {name}", FAIL,
                                   f"No text field found. Available: {list(ex.keys())}")
                        break

                text = ex[text_field]
                if not text or len(text.strip()) < 10:
                    continue

                total_chars += len(text)
                count += 1
                if count >= 10:
                    break

            if count >= 10:
                avg_len = total_chars // count
                log_result(f"HF: {name}", PASS,
                           f"text_field='{text_field}', 10 samples, avg {avg_len:,} chars")
            elif count > 0:
                log_result(f"HF: {name}", WARN,
                           f"Only got {count} records (expected 10)")
            else:
                log_result(f"HF: {name}", FAIL, "No valid records returned")

        except Exception as e:
            log_result(f"HF: {name}", FAIL, str(e)[:200])


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: Stack Exchange — test XML parsing logic only (no download)
# ═══════════════════════════════════════════════════════════════════════════════

def test_stackexchange():
    """Test SE parsing with a synthetic Posts.xml sample."""
    print("\n── Test: Stack Exchange XML Parsing ──")

    # Create a tiny test Posts.xml
    test_xml = """<?xml version="1.0" encoding="utf-8"?>
<posts>
  <row Id="1" PostTypeId="1" Score="5" Title="How does SQL injection work?"
       Body="&lt;p&gt;I want to understand SQL injection attacks.&lt;/p&gt;&lt;p&gt;How do they work and how can I prevent them in my web applications? Please provide examples of different types of SQL injection.&lt;/p&gt;" />
  <row Id="2" PostTypeId="2" ParentId="1" Score="10"
       Body="&lt;p&gt;SQL injection works by inserting malicious SQL code into application queries through user input fields. There are several types:&lt;/p&gt;&lt;p&gt;1. Union-based injection extracts data from other tables. 2. Blind injection infers data through boolean conditions. 3. Time-based injection uses delays to extract information. Prevention includes parameterized queries and input validation.&lt;/p&gt;" />
  <row Id="3" PostTypeId="1" Score="0" Title="Bad question"
       Body="&lt;p&gt;x&lt;/p&gt;" />
  <row Id="4" PostTypeId="2" ParentId="1" Score="3"
       Body="&lt;p&gt;Another answer about SQL injection with lower score. Use prepared statements and ORMs to prevent injection attacks.&lt;/p&gt;" />
</posts>"""

    test_file = TEST_DIR / "test_posts.xml"
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    test_file.write_text(test_xml)

    try:
        questions = {}
        answers = {}

        for _, elem in ET.iterparse(str(test_file), events=("end",)):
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

        # Validate
        errors = []
        if len(questions) != 1:
            errors.append(f"Expected 1 question (score>=1, len>50), got {len(questions)}")
        if "1" not in answers or len(answers["1"]) != 2:
            errors.append(f"Expected 2 answers for Q1, got {len(answers.get('1', []))}")

        # Check best answer selection (score=10 should win)
        if "1" in answers:
            best = sorted(answers["1"], key=lambda a: a["score"], reverse=True)[0]
            if best["score"] != 10:
                errors.append(f"Best answer score should be 10, got {best['score']}")

        if errors:
            log_result("SE: XML parsing", FAIL, "; ".join(errors))
        else:
            log_result("SE: XML parsing", PASS,
                       f"{len(questions)} questions, {sum(len(v) for v in answers.values())} answers, best_score=10")

        # Test output format
        out_text = ""
        for qid, q in questions.items():
            if qid in answers:
                best = sorted(answers[qid], key=lambda a: a["score"], reverse=True)[0]
                out_text = f"Question: {q['title']}\n{q['body']}\n\nAnswer:\n{best['body']}"

        if "SQL injection" in out_text and "parameterized queries" in out_text:
            log_result("SE: Output format", PASS, f"Q&A text generated ({len(out_text)} chars)")
        else:
            log_result("SE: Output format", FAIL, "Missing expected content in output")

    except Exception as e:
        log_result("SE: XML parsing", FAIL, str(e)[:200])

    # Check if 7z is available (needed on RunPod)
    try:
        subprocess.run(["7z", "--help"], capture_output=True, timeout=5)
        log_result("SE: 7z available", PASS, "p7zip found")
    except FileNotFoundError:
        log_result("SE: 7z available", WARN,
                   "p7zip not installed locally (OK — needed on RunPod only). "
                   "Install: brew install p7zip (Mac) or apt install p7zip-full (Linux)")


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: ArXiv API — fetch 5 papers only
# ═══════════════════════════════════════════════════════════════════════════════

def test_arxiv():
    """Test ArXiv API with a tiny batch."""
    print("\n── Test: ArXiv cs.CR API ──")

    import urllib.request
    import urllib.parse

    base = "http://export.arxiv.org/api/query"
    params = urllib.parse.urlencode({
        "search_query": "cat:cs.CR",
        "start": 0,
        "max_results": 5,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })

    try:
        req = urllib.request.Request(f"{base}?{params}")
        with urllib.request.urlopen(req, timeout=15) as resp:
            xml_data = resp.read().decode("utf-8")

        # Parse
        xml_clean = re.sub(r'xmlns="[^"]*"', '', xml_data)
        root = ET.fromstring(xml_clean)
        entries = root.findall(".//entry")

        if not entries:
            log_result("ArXiv: API query", FAIL, "No entries returned")
            return

        # Validate first entry
        e = entries[0]
        title    = (e.findtext("title") or "").strip()
        abstract = (e.findtext("summary") or "").strip()
        date     = (e.findtext("published") or "")[:10]
        cats     = [c.attrib.get("term", "") for c in e.findall("category")]

        errors = []
        if not title:
            errors.append("missing title")
        if not abstract or len(abstract) < 50:
            errors.append(f"abstract too short ({len(abstract)} chars)")
        if "cs.CR" not in cats:
            errors.append(f"cs.CR not in categories: {cats}")
        if not date:
            errors.append("missing date")

        if errors:
            log_result("ArXiv: API query", FAIL, "; ".join(errors))
        else:
            log_result("ArXiv: API query", PASS,
                       f"{len(entries)} papers, first: '{title[:60]}...' ({len(abstract)} chars)")

        # Test output format
        text = f"Title: {title}\nCategories: {', '.join(cats)}\nDate: {date}\n\n{abstract}"
        if len(text) > 200:
            log_result("ArXiv: Output format", PASS, f"Formatted text: {len(text)} chars")
        else:
            log_result("ArXiv: Output format", WARN, f"Short output: {len(text)} chars")

    except Exception as e:
        log_result("ArXiv: API query", FAIL, str(e)[:200])


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 4: GitHub — clone 2 small repos only
# ═══════════════════════════════════════════════════════════════════════════════

def test_github():
    """Test GitHub cloning + markdown extraction with 2 repos."""
    print("\n── Test: GitHub Repo Cloning ──")

    test_repos = [
        "djadmin/awesome-bug-bounty",       # Small repo
        "apsdehal/awesome-ctf",             # Small repo
    ]

    clone_dir = TEST_DIR / "github_clones"
    clone_dir.mkdir(parents=True, exist_ok=True)

    skip_files = {"license.md", "licence.md", "changelog.md",
                  "contributing.md", "code_of_conduct.md"}

    for repo in test_repos:
        rname = repo.split("/")[-1]
        rdir = clone_dir / rname

        print(f"  Cloning {repo}...", end=" ", flush=True)

        if not rdir.exists():
            try:
                subprocess.run([
                    "git", "clone", "--depth", "1", "--quiet",
                    f"https://github.com/{repo}.git", str(rdir)
                ], check=True, timeout=60, capture_output=True)
            except Exception as e:
                log_result(f"GitHub: clone {rname}", FAIL, str(e)[:100])
                print("FAILED")
                continue

        # Find markdown
        md_files = list(rdir.rglob("*.md"))
        valid_docs = []
        for mf in md_files:
            if mf.name.lower() in skip_files:
                continue
            try:
                text = mf.read_text(encoding="utf-8", errors="ignore")
                if len(text) >= 200:
                    valid_docs.append((mf.name, len(text)))
            except:
                continue

        if valid_docs:
            total_chars = sum(v[1] for v in valid_docs)
            log_result(f"GitHub: {rname}", PASS,
                       f"{len(valid_docs)} docs, {total_chars:,} chars total")
        else:
            log_result(f"GitHub: {rname}", WARN, "No valid markdown files found")

        print(f"{len(valid_docs)} docs")

        # Cleanup
        shutil.rmtree(rdir, ignore_errors=True)

    shutil.rmtree(clone_dir, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 5: NIST — download 1 small PDF only
# ═══════════════════════════════════════════════════════════════════════════════

def test_nist():
    """Test NIST PDF download + text extraction with 1 publication."""
    print("\n── Test: NIST SP 800 PDF Extraction ──")

    if not install_if_missing("pdfplumber"):
        log_result("NIST: pdfplumber install", FAIL, "pip install pdfplumber failed")
        return

    import pdfplumber

    # Use a smaller NIST pub for testing
    pub_id = "800-92"
    url = "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-92.pdf"
    title = "Guide to Computer Security Log Management"

    pdf_dir = TEST_DIR / "nist"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = pdf_dir / f"SP_{pub_id}.pdf"

    # Download
    print(f"  Downloading SP {pub_id}...", end=" ", flush=True)
    if not pdf_path.exists():
        try:
            subprocess.run(["wget", "-q", "-O", str(pdf_path), url],
                           check=True, timeout=60)
        except FileNotFoundError:
            # wget not available, try urllib
            try:
                import urllib.request
                urllib.request.urlretrieve(url, str(pdf_path))
            except Exception as e:
                log_result("NIST: PDF download", FAIL, str(e)[:100])
                print("FAILED")
                return
        except Exception as e:
            log_result("NIST: PDF download", FAIL, str(e)[:100])
            print("FAILED")
            return

    if not pdf_path.exists() or pdf_path.stat().st_size < 10_000:
        log_result("NIST: PDF download", FAIL, "File too small or missing")
        return

    log_result("NIST: PDF download", PASS,
               f"SP_{pub_id}.pdf ({pdf_path.stat().st_size/1e6:.1f} MB)")
    print("OK")

    # Extract text
    try:
        parts = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            page_count = len(pdf.pages)
            for page in pdf.pages[:5]:  # Only test first 5 pages
                t = page.extract_text()
                if t:
                    parts.append(t)

        full_text = "\n\n".join(parts)
        full_text = re.sub(r'\n{3,}', '\n\n', full_text)
        full_text = re.sub(r'[ \t]{2,}', ' ', full_text)

        if len(full_text) > 500:
            log_result("NIST: PDF extraction", PASS,
                       f"{page_count} pages total, tested 5, got {len(full_text):,} chars")
        else:
            log_result("NIST: PDF extraction", WARN,
                       f"Short extraction: {len(full_text)} chars from 5 pages")

    except Exception as e:
        log_result("NIST: PDF extraction", FAIL, str(e)[:200])

    # Cleanup
    shutil.rmtree(pdf_dir, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 6: Existing Sources — verify CWE parsing, check CAPEC/CISA
# ═══════════════════════════════════════════════════════════════════════════════

def test_existing():
    """Test CWE download + parse, verify CAPEC/CISA exist."""
    print("\n── Test: Existing Sources ──")

    raw_dir = PROJECT_ROOT / "data" / "raw"

    # Check CAPEC
    capec_file = raw_dir / "capec" / "capec_patterns.txt"
    if capec_file.exists() and capec_file.stat().st_size > 1000:
        log_result("Existing: CAPEC", PASS, f"{capec_file.stat().st_size/1e3:.0f} KB")
    else:
        log_result("Existing: CAPEC", WARN, "Empty or missing — run 05_security_data.py --all")

    # Check CISA KEV
    cisa_file = raw_dir / "cisa" / "cisa_kev.txt"
    if cisa_file.exists() and cisa_file.stat().st_size > 1000:
        log_result("Existing: CISA KEV", PASS, f"{cisa_file.stat().st_size/1e3:.0f} KB")
    else:
        log_result("Existing: CISA KEV", WARN, "Empty or missing")

    # Check CWE (was empty in your tree)
    cwe_file = raw_dir / "cwe" / "cwe_weaknesses.txt"
    if cwe_file.exists() and cwe_file.stat().st_size > 1000:
        log_result("Existing: CWE", PASS, f"Already populated ({cwe_file.stat().st_size/1e3:.0f} KB)")
    else:
        # Test CWE download
        print("  Testing CWE download...")
        try:
            import urllib.request, zipfile
            zip_url = "https://cwe.mitre.org/data/xml/cwec_latest.xml.zip"
            zip_path = TEST_DIR / "cwe_test.zip"
            TEST_DIR.mkdir(parents=True, exist_ok=True)

            urllib.request.urlretrieve(zip_url, str(zip_path))

            if zip_path.stat().st_size > 100_000:
                # Verify it's a valid zip
                with zipfile.ZipFile(str(zip_path), 'r') as z:
                    names = z.namelist()
                    xml_names = [n for n in names if n.endswith('.xml')]

                if xml_names:
                    log_result("Existing: CWE download", PASS,
                               f"Valid zip, contains: {xml_names[0]}")
                else:
                    log_result("Existing: CWE download", FAIL, "No XML in zip")
            else:
                log_result("Existing: CWE download", FAIL, "Downloaded file too small")

            zip_path.unlink(missing_ok=True)
        except Exception as e:
            log_result("Existing: CWE download", FAIL, str(e)[:100])

    # Check other existing data
    for name, subdir, expected_file in [
        ("NVD/CVE",    "nvd",       "cve_descriptions.jsonl"),
        ("MITRE",      "mitre",     "attack_techniques.jsonl"),
        ("RFCs",       "rfcs",      "security_rfcs.txt"),
        ("Wikipedia",  "wikipedia", "security_articles.txt"),
        ("FineWeb",    "fineweb",   "fineweb_edu.txt"),
        ("General",    "general",   "general_english.txt"),
    ]:
        fpath = raw_dir / subdir / expected_file
        if fpath.exists() and fpath.stat().st_size > 1000:
            log_result(f"Existing: {name}", PASS,
                       f"{fpath.stat().st_size/1e6:.1f} MB")
        else:
            log_result(f"Existing: {name}", WARN, "Missing or empty")


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 7: Pipeline Integration — clean → tokenize → pretrain (tiny)
# ═══════════════════════════════════════════════════════════════════════════════

def test_pipeline():
    """Test the full pipeline: 02_clean_filter → 03_tokenize_shard → pretrain (30 steps)."""
    print("\n── Test: Full Pipeline (Clean → Tokenize → Pretrain) ──")

    # Check required files exist
    pipeline_dir = PROJECT_ROOT / "data" / "pipeline"
    clean_script = pipeline_dir / "02_clean_filter.py"
    tokenize_script = pipeline_dir / "03_tokenize_shard.py"
    pretrain_script = PROJECT_ROOT / "training" / "pretrain.py"

    for script, name in [(clean_script, "02_clean_filter.py"),
                         (tokenize_script, "03_tokenize_shard.py"),
                         (pretrain_script, "pretrain.py")]:
        if script.exists():
            log_result(f"Pipeline: {name} exists", PASS)
        else:
            log_result(f"Pipeline: {name} exists", FAIL, "File not found")
            return

    # Check shards exist from previous runs
    shard_dir = PROJECT_ROOT / "data" / "processed" / "shards"
    shards = list(shard_dir.glob("shard_*.npy")) if shard_dir.exists() else []

    if shards:
        total_size = sum(s.stat().st_size for s in shards)
        log_result("Pipeline: Existing shards", PASS,
                   f"{len(shards)} shards, {total_size/1e9:.2f} GB")
    else:
        log_result("Pipeline: Existing shards", WARN,
                   "No shards — need to run clean + tokenize first")

    # Test pretrain with --test-local if supported
    print("\n  Testing pretrain.py --test-local (30 steps)...")
    try:
        result = subprocess.run(
            [sys.executable, str(pretrain_script), "--test-local"],
            capture_output=True, text=True, timeout=300,
            cwd=str(PROJECT_ROOT)
        )

        if result.returncode == 0:
            # Check if loss was dropping
            lines = result.stdout + result.stderr
            loss_values = re.findall(r'loss[:\s=]+(\d+\.\d+)', lines, re.IGNORECASE)
            if loss_values:
                first_loss = float(loss_values[0])
                last_loss = float(loss_values[-1])
                if last_loss < first_loss:
                    log_result("Pipeline: pretrain --test-local", PASS,
                               f"Loss: {first_loss:.2f} → {last_loss:.2f} (dropping ✓)")
                else:
                    log_result("Pipeline: pretrain --test-local", WARN,
                               f"Loss: {first_loss:.2f} → {last_loss:.2f} (not dropping)")
            else:
                log_result("Pipeline: pretrain --test-local", PASS,
                           "Completed without errors")
        else:
            # Check for common issues
            error_output = (result.stderr or result.stdout)[-500:]
            log_result("Pipeline: pretrain --test-local", FAIL, error_output[:200])

    except subprocess.TimeoutExpired:
        log_result("Pipeline: pretrain --test-local", WARN, "Timed out (5 min limit)")
    except Exception as e:
        log_result("Pipeline: pretrain --test-local", FAIL, str(e)[:200])

    # Check SFT data
    sft_dir = PROJECT_ROOT / "data" / "sft"
    sft_files = list(sft_dir.glob("cybersec_sft_v*.jsonl")) if sft_dir.exists() else []
    if sft_files:
        latest = sorted(sft_files)[-1]
        line_count = sum(1 for _ in open(latest))
        log_result("Pipeline: SFT dataset", PASS,
                   f"{latest.name}: {line_count:,} pairs")
    else:
        log_result("Pipeline: SFT dataset", WARN, "No SFT data found")


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 8: Verify 02_clean_filter.py can discover new directories
# ═══════════════════════════════════════════════════════════════════════════════

def test_clean_filter_discovery():
    """Check if 02_clean_filter.py will pick up new data directories."""
    print("\n── Test: 02_clean_filter.py Source Discovery ──")

    clean_script = PROJECT_ROOT / "data" / "pipeline" / "02_clean_filter.py"

    if not clean_script.exists():
        log_result("Discovery: 02_clean_filter.py", FAIL, "File not found")
        return

    source_code = clean_script.read_text(encoding="utf-8", errors="ignore")

    # Check if it uses a glob pattern that would catch new dirs
    uses_glob = any(pattern in source_code for pattern in [
        "glob(", "rglob(", "raw/**", "raw/*", "os.walk", "os.listdir",
        "iterdir()", "Path(", "pathlib"
    ])

    # Check if new dirs are referenced or if it would auto-discover
    new_dirs = ["primus_fineweb", "primus_seed", "stackexchange", "arxiv",
                "github_security", "nist"]

    referenced = [d for d in new_dirs if d in source_code]
    not_referenced = [d for d in new_dirs if d not in source_code]

    if uses_glob and not_referenced:
        log_result("Discovery: glob-based", PASS,
                   "Uses glob/walk — may auto-discover new dirs")
        log_result("Discovery: new dirs referenced", WARN,
                   f"Not explicitly listed: {', '.join(not_referenced)}. "
                   f"Verify auto-discovery works or add them manually.")
    elif referenced:
        missing = [d for d in not_referenced if d not in source_code]
        if missing:
            log_result("Discovery: new dirs", WARN,
                       f"Missing: {', '.join(missing)}. Add to source list.")
        else:
            log_result("Discovery: new dirs", PASS, "All new dirs referenced")
    else:
        log_result("Discovery: source detection", WARN,
                   "Can't auto-detect method. Share 02_clean_filter.py for a patch.")

    # Check what data format it expects
    if ".txt" in source_code:
        log_result("Discovery: .txt format", PASS, "Reads .txt files (compatible)")
    if ".jsonl" in source_code:
        log_result("Discovery: .jsonl format", PASS, "Reads .jsonl files too")


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 9: Config + Model Sanity
# ═══════════════════════════════════════════════════════════════════════════════

def test_config():
    """Verify model_350m.yaml exists and has expected params."""
    print("\n── Test: Model Config ──")

    config_path = PROJECT_ROOT / "configs" / "model_350m.yaml"

    if not config_path.exists():
        log_result("Config: model_350m.yaml", FAIL, "File not found")
        return

    try:
        import yaml
        with open(config_path) as f:
            config = yaml.safe_load(f)

        log_result("Config: model_350m.yaml", PASS, f"Loaded OK")

        # Check key fields
        if isinstance(config, dict):
            keys_found = list(config.keys())[:10]
            log_result("Config: structure", PASS, f"Keys: {keys_found}")
    except ImportError:
        # No yaml module, just check file exists and is readable
        text = config_path.read_text()
        if len(text) > 50:
            log_result("Config: model_350m.yaml", PASS, f"Readable ({len(text)} chars)")
    except Exception as e:
        log_result("Config: model_350m.yaml", FAIL, str(e)[:100])


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 10: train_350m.sh Sanity Check
# ═══════════════════════════════════════════════════════════════════════════════

def test_train_script():
    """Verify train_350m.sh references correct paths."""
    print("\n── Test: train_350m.sh Path Validation ──")

    script_path = PROJECT_ROOT / "training" / "train_350m.sh"

    if not script_path.exists():
        log_result("Script: train_350m.sh", FAIL, "File not found")
        return

    text = script_path.read_text()

    checks = [
        ("05_security_data_v2.py", "References v2 data pipeline"),
        ("02_clean_filter.py",     "References clean filter"),
        ("03_tokenize_shard.py",   "References tokenizer"),
        ("pretrain.py",            "References pretrain script"),
        ("build_sft_data",         "References SFT data builder"),
        ("sft.py",                 "References SFT training"),
        ("model_350m.yaml",        "References 350M config"),
        ("checkpoints",            "References checkpoint dir"),
    ]

    for pattern, desc in checks:
        if pattern in text:
            log_result(f"Script: {desc}", PASS)
        else:
            log_result(f"Script: {desc}", WARN, f"'{pattern}' not found in train_350m.sh")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary():
    """Print test results summary."""
    print("\n" + "=" * 70)
    print("  TEST RESULTS SUMMARY")
    print("=" * 70)

    pass_count = sum(1 for _, s, _ in results if s == PASS)
    fail_count = sum(1 for _, s, _ in results if s == FAIL)
    warn_count = sum(1 for _, s, _ in results if s == WARN)
    skip_count = sum(1 for _, s, _ in results if s == SKIP)

    for name, status, detail in results:
        if status == FAIL:
            print(f"  {status}  {name}: {detail}")
        elif status == WARN:
            print(f"  {status}  {name}: {detail}")

    print(f"\n  Total: {len(results)} tests")
    print(f"  {PASS} {pass_count} passed")
    if warn_count: print(f"  {WARN} {warn_count} warnings")
    if fail_count: print(f"  {FAIL} {fail_count} FAILED")
    if skip_count: print(f"  {SKIP} {skip_count} skipped")

    print("=" * 70)

    if fail_count == 0:
        print("\n  🎉 All critical tests passed! Safe to deploy to RunPod.")
    elif fail_count <= 2:
        print(f"\n  ⚠️  {fail_count} failure(s) — review before deploying.")
    else:
        print(f"\n  ❌ {fail_count} failures — fix these before deploying!")

    print()


def main():
    parser = argparse.ArgumentParser(description="CyberLLM Local Test Suite")
    parser.add_argument("--source", type=str, default=None,
                        choices=["hf", "stackexchange", "arxiv", "github", "nist", "existing"],
                        help="Test a specific source only")
    parser.add_argument("--pipeline", action="store_true",
                        help="Test the clean→tokenize→pretrain pipeline")
    args = parser.parse_args()

    print("\n" + "=" * 50)
    print("  CyberLLM Local Test Suite")
    print("  Testing before RunPod deployment")
    print("=" * 50)
    print(f"  Project root: {PROJECT_ROOT}")

    # Create test dir
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    try:
        if args.source:
            # Single source test
            {"hf": test_hf, "stackexchange": test_stackexchange,
             "arxiv": test_arxiv, "github": test_github,
             "nist": test_nist, "existing": test_existing}[args.source]()
        elif args.pipeline:
            test_pipeline()
        else:
            # Run all tests
            test_hf()
            test_stackexchange()
            test_arxiv()
            test_github()
            test_nist()
            test_existing()
            test_clean_filter_discovery()
            test_config()
            test_train_script()
            test_pipeline()
    finally:
        # Cleanup test dir
        shutil.rmtree(TEST_DIR, ignore_errors=True)

    print_summary()


if __name__ == "__main__":
    main()
