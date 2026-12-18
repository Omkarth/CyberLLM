#!/usr/bin/env python3
"""
CyberLLM: tokeniser round-trip regression tests.

Checks that text -> token IDs -> text gives back the exact input, for plain
security prose and for raw tool output (nmap, curl, pretty-printed JSON).

The shipped tokeniser (cybersec_tokenizer.model, nmt_nfkc normaliser with
remove_extra_whitespaces) maps every newline, tab and run of spaces to one
space, so the tool-output cases fail with it. They are listed in
KNOWN_FAILURES under that file's SHA-256 and marked xfail(strict=True):
the suite passes today, and once a case starts passing the strict xfail
turns into a failure, so the entry has to be removed. Any other tokeniser
(for example the option A variant from tokenizer/variants.py) has no known
failures and must pass every case.

Usage:
    pytest tests/test_tokenizer_roundtrip.py -v
    CYBERLLM_TOKENIZER=/path/to/other.model pytest tests/test_tokenizer_roundtrip.py -v
"""

import hashlib
import json
import os
from pathlib import Path

import pytest

spm = pytest.importorskip("sentencepiece")

PROJECT_ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures" / "recon"
TOKENIZER = Path(os.environ.get(
    "CYBERLLM_TOKENIZER", PROJECT_ROOT / "tokenizer" / "cybersec_tokenizer.model"))

SHIPPED_SHA256 = "b8a680d1665564aab20a17e3886e310241c23e28a4831175536748383dceaa67"

PLAIN = {
    "prose": "SQL injection lets an attacker change the queries an application sends to its database.",
    "prose_caps": "Penetration testing found a Remote Code Execution vulnerability in the Apache server.",
    "ids": "CVE-2021-44228 (Log4Shell) maps to CWE-502 and MITRE ATT&CK T1190.",
    "paths": "The attacker read /etc/passwd and wrote a web shell to /var/www/html/shell.php.",
    "single_spaced_nmap": "22/tcp open ssh OpenSSH 8.9p1 Ubuntu 3ubuntu0.6 (Ubuntu Linux; protocol 2.0)",
    "compact_json": json.dumps(
        {"service": "ssh", "port": 22, "version": "OpenSSH 8.9p1",
         "notable_headers": ["X-Powered-By: PHP/7.2.24"], "weaknesses": []},
        separators=(",", ":")),
}

FORMATTED = {
    "newline": "line one\nline two",
    "crlf": "HTTP/1.1 200 OK\r\nServer: nginx",
    "tab": "22/tcp\topen\tssh",
    "space_run": "PORT     STATE SERVICE",
    "trailing_newline": "Nmap done: 1 IP address (1 host up)\n",
    "blank_line": "para one\n\npara two",
    "indented_code": "def f():\n    return 1\n",
}
FORMATTED.update({p.stem: p.read_text(encoding="utf-8", newline="")
                  for p in sorted(FIXTURES.glob("*")) if p.is_file()})

# Title-case security words that should not shatter into rare pieces.
# Ceiling: no more pieces than the lower-case form.
CAPITALISED = ["Penetration", "Remediate", "Vulnerability", "Exploitation",
               "Reconnaissance", "Authentication", "Mitigation", "Escalation"]

KNOWN_FAILURES = {
    SHIPPED_SHA256: (
        {f"test_roundtrip[{k}]" for k in FORMATTED}
        | {"test_no_chat_marker_collision"}
        | {f"test_capitalised[{w}]" for w in ["Penetration", "Remediate", "Vulnerability",
                                                  "Reconnaissance", "Mitigation", "Escalation"]}
    ),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def sp():
    if not TOKENIZER.exists():
        pytest.skip(f"tokeniser not found at {TOKENIZER}; download it from "
                    "Omk07/CyberLLM-350M or set CYBERLLM_TOKENIZER")
    return spm.SentencePieceProcessor(model_file=str(TOKENIZER))


def _known(request) -> bool:
    if not TOKENIZER.exists():
        return False
    return request.node.name in KNOWN_FAILURES.get(_sha256(TOKENIZER), set())


@pytest.fixture(autouse=True)
def _mark_known_failures(request):
    if _known(request):
        request.applymarker(pytest.mark.xfail(
            strict=True, reason="known defect of this tokeniser"))


@pytest.mark.parametrize("name", list(PLAIN))
def test_plain(sp, name):
    text = PLAIN[name]
    assert sp.decode(sp.encode(text)) == text


@pytest.mark.parametrize("name", list(FORMATTED))
def test_roundtrip(sp, name):
    text = FORMATTED[name]
    out = sp.decode(sp.encode(text))
    assert out == text, f"lost formatting:\n  in : {text[:160]!r}\n  out: {out[:160]!r}"


@pytest.mark.parametrize("word", CAPITALISED)
def test_capitalised(sp, word):
    upper = sp.encode(word, out_type=str)
    lower = sp.encode(word.lower(), out_type=str)
    assert len(upper) <= len(lower), f"{word}: {upper} vs {word.lower()}: {lower}"


def test_byte_pieces_exist(sp):
    """Option A relies on byte fallback for \\n, \\r and \\t."""
    for piece in ["<0x0A>", "<0x0D>", "<0x09>"]:
        assert sp.piece_to_id(piece) != sp.unk_id(), piece


def test_no_chat_marker_collision(sp):
    """chat.py, sft.py and space/app.py use IDs vocab_size-10..-7 as
    <|system|> <|user|> <|assistant|> <|end|>. In the shipped tokeniser those
    are ordinary pieces ('~', 'ü', 'ö', '£'), so text containing them is
    read as chat markers."""
    n = sp.get_piece_size()
    markers = set(range(n - 10, n - 6))
    texts = ["a~b", "Müller", "Köln", "~user", "costs £20", "C:\\PROGRA~1\\"]
    hits = {t: [i for i in sp.encode(t) if i in markers] for t in texts}
    assert not any(hits.values()), {t: h for t, h in hits.items() if h}
