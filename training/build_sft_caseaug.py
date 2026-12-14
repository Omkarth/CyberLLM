#!/usr/bin/env python3
"""
Add case-augmentation rows to an SFT file, so the model learns how key terms
are spelt when they start a line or a sentence.

Why: the tokeniser gives many lowercase words a single token
("penetration" -> ▁penetration) but splits the capitalised form into rare
pieces ("Penetration" -> ▁Pen|et|ration). The models learnt the lowercase
symbol and never learnt to spell the capitalised one, so answers that start
with the word come out as "Penration", "Remiate", "Analyate".

Each new row is a copy task on a real passage from the same file:
    "List the key security terms in this passage..." ->
    "- Penetration testing\n- Remediation\n- Ransomware"
so no new facts are introduced. Only terms whose capitalised form needs
more tokens than the lowercase form are used.

Usage:
    python training/build_sft_caseaug.py
    python training/build_sft_caseaug.py --data data/sft/cybersec_sft_v3.jsonl \
        --out data/sft/cybersec_sft_v3_caseaug.jsonl --max-rows 1200
"""
import argparse
import collections
import json
import random
import re
from pathlib import Path

import sentencepiece as spm

PROJECT_ROOT = Path(__file__).parent.parent

INSTRUCTIONS = [
    "List the key security terms used in this passage, one per line, each starting with a capital letter.\n\n{p}",
    "Extract the main cybersecurity concepts from the text below as a bulleted list.\n\n{p}",
    "Which security terms does this passage mention? Give them as a list.\n\n{p}",
]
# Security terms and phrases that often start a sentence, heading or list item.
# Only those whose capitalised form needs more tokens than the lowercase form
# are used (checked against the tokeniser at run time).
TERMS = """
penetration testing; penetration test; remediation; remediate; mitigation; ransomware;
phishing; spear phishing; malware; authentication; authorisation; authorization;
encryption; decryption; vulnerability; vulnerability scanning; exploitation; exploit;
privilege escalation; lateral movement; persistence; exfiltration; data exfiltration;
reconnaissance; credential dumping; credential access; credential stuffing; kerberoasting;
pass-the-hash; brute force; password spraying; command injection; code injection;
sql injection; cross-site scripting; cross-site request forgery; server-side request forgery;
deserialization; buffer overflow; heap overflow; integer overflow; use-after-free;
race condition; directory traversal; path traversal; denial of service; remote code execution;
arbitrary code execution; command and control; threat hunting; threat intelligence;
threat modelling; threat modeling; incident response; containment; eradication; recovery;
forensics; memory forensics; malware analysis; reverse engineering; sandboxing;
segmentation; network segmentation; zero trust; least privilege; defence in depth;
defense in depth; hardening; patching; patch management; logging; monitoring; detection;
anomaly detection; endpoint detection; firewall; intrusion detection; intrusion prevention;
multi-factor authentication; single sign-on; access control; key management; certificate pinning;
supply chain compromise; social engineering; impersonation; spoofing; tampering;
obfuscation; evasion; defence evasion; defense evasion; discovery; collection; execution;
initial access; impact; backdoor; rootkit; keylogger; botnet; trojan; worm; spyware;
cryptojacking; typosquatting; watering hole; drive-by compromise; misconfiguration;
""".replace("\n", " ")
TERM_LIST = sorted({t.strip() for t in TERMS.split(";") if t.strip()}, key=len, reverse=True)


def capitalise(term: str) -> str:
    return term[0].upper() + term[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(PROJECT_ROOT / "data/sft/cybersec_sft_v3.jsonl"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data/sft/cybersec_sft_v3_caseaug.jsonl"))
    ap.add_argument("--tokenizer", default=str(PROJECT_ROOT / "tokenizer/cybersec_tokenizer.model"))
    ap.add_argument("--max-rows", type=int, default=1200)
    ap.add_argument("--max-per-term", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    system = re.search(r"<\|system\|>(.*?)<\|end\|>", rows[0]["text"], re.S).group(1)

    # Keep terms whose capitalised form costs more tokens than the lowercase form.
    terms = [t for t in TERM_LIST if len(sp.encode(capitalise(t))) > len(sp.encode(t))]
    patterns = {t: re.compile(r"(?<![\w-])" + re.escape(t) + r"(?![\w-])", re.I) for t in terms}
    print(f"{len(rows)} rows; {len(terms)} of {len(TERM_LIST)} terms split into more pieces when capitalised")

    rng = random.Random(args.seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    used = collections.Counter()
    seen_passages, new_rows = set(), []
    for i in order:
        passage = rows[i]["response"].strip()
        if len(passage) < 120 or passage in seen_passages:
            continue
        found, taken = [], passage.lower()
        for t in terms:  # longest first, so "penetration testing" wins over "penetration test"
            if used[t] < args.max_per_term and patterns[t].search(taken):
                found.append(t)
                taken = patterns[t].sub(" ", taken)
        if not found:
            continue
        found = sorted(found[:6], key=lambda t: passage.lower().find(t.split()[0]))
        seen_passages.add(passage)
        used.update(found)
        instr = rng.choice(INSTRUCTIONS).format(p=passage)
        resp = "\n".join(f"- {capitalise(w)}" for w in found)
        new_rows.append({
            "text": f"<|system|>{system}<|end|><|user|>{instr}<|end|><|assistant|>{resp}<|end|>",
            "instruction": instr, "response": resp, "category": "case_aug",
        })
        if len(new_rows) >= args.max_rows:
            break

    out = rows + new_rows
    rng.shuffle(out)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Added {len(new_rows)} case-augmentation rows covering {len(used)} terms")
    print("Most used:", ", ".join(capitalise(w) for w, _ in used.most_common(25)))
    print(f"Wrote {len(out)} rows to {args.out}")


if __name__ == "__main__":
    main()
