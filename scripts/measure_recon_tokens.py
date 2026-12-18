#!/usr/bin/env python3
"""
CyberLLM: measure how many tokens recon tool output takes.

For each file in tests/fixtures/recon (or the files given), reports for one or
more tokenisers:
  * input tokens, and whether the input round-trips exactly;
  * a full triage prompt: chat markers + SFT system prompt + instruction +
    tool output + a findings JSON answer of realistic size;
  * whether that fits in 1,024 (pretraining length) and 2,048 (context) tokens;
  * how much of the input is whitespace overhead (byte pieces for \\n \\r \\t,
    and lone "▁" pieces from runs of spaces).

The answer JSON is built from the fixture by a rough parser (one entry per
open port or notable header, one short weakness line each). It is a size
estimate, not a gold label.

Usage:
    python scripts/measure_recon_tokens.py --tok shipped=tokenizer/cybersec_tokenizer.model \\
        --tok optionA=tokenizer/cybersec_tokenizer_optA.model \\
        --tok optionA+=tokenizer/cybersec_tokenizer_optA.model+nl

A "+nl" suffix on the path applies the option A+ newline convention.
"""

import argparse
import ast
import json
import re
from pathlib import Path

import sentencepiece as spm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from tokenizer.variants import decode_nl, encode_nl  # noqa: E402

PROJECT_ROOT = Path(__file__).parent.parent
FIXTURES = PROJECT_ROOT / "tests" / "fixtures" / "recon"
INSTRUCTION = ("Triage the following tool output. Reply with one JSON object "
               "listing services, versions, notable headers and candidate weaknesses.")
CHAT_MARKERS = 7  # <|system|> <|end|> <|user|> <|end|> <|assistant|> ... <|end|>, bos


def sft_system_prompt() -> str:
    """Read SFT_SYSTEM_PROMPT from training/chat.py without importing torch."""
    tree = ast.parse((PROJECT_ROOT / "training" / "chat.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "SFT_SYSTEM_PROMPT" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("SFT_SYSTEM_PROMPT not found")


PORT_RE = re.compile(r"^(\d+)/(tcp|udp)\s+open\s+(\S+)\s*(.*)$")
HEADER_RE = re.compile(r"^(?:< )?(server|x-powered-by|x-aspnet-version|set-cookie|"
                       r"access-control-allow-origin|strict-transport-security|"
                       r"content-security-policy|x-frame-options|location):\s*(.*)$", re.I)


def mock_answer(text: str) -> str:
    services, headers = [], []
    for line in text.splitlines():
        line = line.rstrip("\r")
        m = PORT_RE.match(line)
        if m:
            port, proto, svc, rest = m.groups()
            product, _, version = rest.partition(" ")
            services.append({"port": int(port), "protocol": proto, "service": svc,
                             "product": product, "version": version[:40]})
            continue
        h = HEADER_RE.match(line)
        if h:
            headers.append({"name": h.group(1), "value": h.group(2)[:60]})
    weaknesses = [f"Review {s['product'] or s['service']} {s['version'][:20]} on port {s['port']} "
                  "for known vulnerabilities and exposure" for s in services]
    weaknesses += [f"Header {h['name']} discloses or weakens: {h['value'][:30]}" for h in headers]
    return json.dumps({"services": services, "notable_headers": headers,
                       "candidate_weaknesses": weaknesses}, separators=(",", ":"))


def overhead(sp, ids):
    pieces = [sp.id_to_piece(i) for i in ids]
    byte_ws = sum(p in ("<0x0A>", "<0x0D>", "<0x09>") for p in pieces)
    lone_space = sum(p == "\u2581" for p in pieces)
    return byte_ws, lone_space


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--json", type=Path, help="also write results here")
    args = ap.parse_args()

    toks = {}
    for spec in args.tok:
        name, _, path = spec.partition("=")
        nl = path.endswith("+nl")
        sp = spm.SentencePieceProcessor(model_file=path[:-3] if nl else path)
        if nl:
            enc, dec = (lambda t, sp=sp: encode_nl(sp, t)), (lambda i, sp=sp: decode_nl(sp, i))
        else:
            enc, dec = sp.encode, sp.decode
        toks[name] = (sp, enc, dec)
    files = args.files or sorted(p for p in FIXTURES.glob("*") if p.is_file())
    system = sft_system_prompt()

    rows = []
    for name, (sp, enc, dec) in toks.items():
        fixed = CHAT_MARKERS + len(enc(system)) + len(enc(INSTRUCTION))
        print(f"\n== {name}  (fixed prompt overhead {fixed} tokens)")
        print(f"{'file':22} {'bytes':>6} {'in':>5} {'rt':>3} {'ws%':>5} {'ans':>5} "
              f"{'total':>6} {'<=1024':>7} {'<=2048':>7}")
        for f in files:
            text = f.read_text(encoding="utf-8", newline="")
            ids = enc(text)
            rt = dec(ids) == text
            ans = len(enc(mock_answer(text)))
            total = fixed + len(ids) + ans
            bw, ls = overhead(sp, ids)
            ws = 100 * (bw + ls) / max(len(ids), 1)
            print(f"{f.name:22} {len(text.encode()):6} {len(ids):5} {'yes' if rt else 'NO':>3} "
                  f"{ws:5.1f} {ans:5} {total:6} {'yes' if total <= 1024 else 'NO':>7} "
                  f"{'yes' if total <= 2048 else 'NO':>7}")
            rows.append({"tokeniser": name, "file": f.name, "bytes": len(text.encode()),
                         "input_tokens": len(ids), "roundtrip": rt,
                         "whitespace_byte_tokens": bw, "lone_space_tokens": ls,
                         "answer_tokens": ans, "fixed_tokens": fixed, "total": total})
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
