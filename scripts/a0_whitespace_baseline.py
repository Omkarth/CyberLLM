#!/usr/bin/env python3
"""
CyberLLM: Phase 1, experiment A0 (CPU, no training).

How does the pretrained 1B base model cope with text encoded by the option A+
tokeniser (same vocabulary; newlines, tabs and runs of spaces kept as byte
and "\u2581" pieces), compared with the shipped tokeniser (whitespace collapsed)?

For each document, scored in one window of up to --window tokens:
  * shipped: mean loss per token and bits per original byte;
  * A+: mean loss on whitespace tokens (<0x0A> <0x09> <0x0D>), on the
    other tokens, and bits per original byte;
  * at each newline position, the rank and probability the model gives
    <0x0A>, and how often it is the top prediction;
  * "aligned" loss: tokens that are identical under both tokenisers and follow
    the same text, compared directly, to see whether the unseen bytes in the
    context disturb the model's other predictions.

Then greedy continuations of an nmap prefix under both tokenisers.

--offset 2 scores logits at position t against token t+2. The 1B base was
pretrained that way by mistake: data/dataloader.py already shifts the labels
and CyberLLM.forward() shifts them again. Greedy generation only makes sense
at offset 1, so it is skipped otherwise.

Usage:
    python scripts/a0_whitespace_baseline.py --model /path/pretrained_1b.pt \\
        --out eval/phase1/a0_baseline.json
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.config import ModelConfig  # noqa: E402
from model.transformer import CyberLLM  # noqa: E402
from tokenizer.variants import encode_nl, make_option_a  # noqa: E402

WS_PIECES = ("<0x0A>", "<0x09>", "<0x0D>")


def load_state(path):
    obj = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if isinstance(obj, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    return {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in obj.items()}


def documents():
    docs = {}
    rec = PROJECT_ROOT / "tests" / "fixtures" / "recon"
    for p in sorted(rec.glob("*")):
        docs[f"recon/{p.name}"] = ("recon", p.read_text(encoding="utf-8", newline=""))
    # Standard-library files of the running Python. Their text differs between
    # Python versions, so compare code/* rows only across runs on the same one.
    import sysconfig
    pylib = Path(sysconfig.get_paths()["stdlib"])
    for name in ["textwrap.py", "shlex.py", "ipaddress.py", "base64.py"]:
        p = pylib / name
        if p.exists():
            docs[f"code/{name}"] = ("code", p.read_text(encoding="utf-8")[:6000])
    for rel in ["training/RUNPOD_1B_GUIDE.md", "README.md"]:
        docs[f"markdown/{Path(rel).name}"] = ("markdown", (PROJECT_ROOT / rel).read_text(encoding="utf-8")[:6000])
    docs["config/model_1b.yaml"] = ("config", (PROJECT_ROOT / "configs/model_1b.yaml").read_text())
    return docs


@torch.no_grad()
def token_losses(model, ids, offset=1):
    """NLL of each token in ids. With offset k, the logits at position j score
    the token k places later, so the first k-1 tokens of ids get no score; the
    returned vectors are aligned with ids[k-1:]."""
    x = torch.tensor([[2] + ids], dtype=torch.long)  # bos
    logits, _ = model(x)
    logits = logits[0, : len(ids) + 1 - offset].float()
    tgt = torch.tensor(ids[offset - 1:])
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp[torch.arange(len(tgt)), tgt]
    return nll, logp


def truncate_to_window(sp_enc, text, window):
    """Largest prefix of text (by lines) whose encoding fits the window."""
    ids = sp_enc(text)
    if len(ids) <= window:
        return text
    lines = text.split("\n")
    lo, hi = 1, len(lines)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(sp_enc("\n".join(lines[:mid]))) <= window:
            lo = mid
        else:
            hi = mid - 1
    return "\n".join(lines[:lo])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs/model_1b.yaml"))
    ap.add_argument("--tokenizer", default=str(PROJECT_ROOT / "tokenizer/cybersec_tokenizer.model"))
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--gen-tokens", type=int, default=48)
    ap.add_argument("--offset", type=int, default=1, choices=[1, 2])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    torch.manual_seed(0)
    opt_a = Path(args.tokenizer).with_name("cybersec_tokenizer_optA.model")
    if not opt_a.exists():
        make_option_a(args.tokenizer, str(opt_a))
    sp0 = spm.SentencePieceProcessor(model_file=args.tokenizer)
    spa = spm.SentencePieceProcessor(model_file=str(opt_a))
    enc0, enca = sp0.encode, (lambda t: encode_nl(spa, t))
    ws_ids = {spa.piece_to_id(p) for p in WS_PIECES}
    nl_id = spa.piece_to_id("<0x0A>")

    t0 = time.time()
    model = CyberLLM(ModelConfig.from_yaml(args.config))
    missing, unexpected = model.load_state_dict(load_state(args.model), strict=False)
    print(f"loaded in {time.time()-t0:.0f}s; missing={missing} unexpected={unexpected}")
    model.eval()

    rows = []
    for name, (kind, full) in documents().items():
        text = truncate_to_window(enca, full, args.window)
        nbytes = len(text.encode("utf-8"))
        ids0, idsa = enc0(text), enca(text)
        t = time.time()
        off = args.offset - 1
        nll0, _ = token_losses(model, ids0, args.offset)
        nlla, logpa = token_losses(model, idsa, args.offset)
        ids0_s, idsa_s = ids0[off:], idsa[off:]
        is_ws = torch.tensor([i in ws_ids for i in idsa_s])
        nl_pos = [k for k, i in enumerate(idsa_s) if i == nl_id]
        ranks = [int((logpa[k] > logpa[k, nl_id]).sum()) + 1 for k in nl_pos]
        top1 = [int(logpa[k].argmax()) for k in nl_pos]

        # Aligned comparison: drop whitespace tokens from A+ and lone "\u2581"
        # from both; the remaining sequences usually match token for token.
        def content(ids, sp):
            return [(k, i) for k, i in enumerate(ids)
                    if i not in ws_ids and sp.id_to_piece(i) != "\u2581"]
        c0, ca = content(ids0_s, sp0), content(idsa_s, spa)
        pairs = [(k0, ka) for (k0, i0), (ka, ia) in zip(c0, ca) if i0 == ia]
        same_seq = [i for _, i in c0] == [i for _, i in ca]
        al0 = float(nll0[[k for k, _ in pairs]].mean()) if pairs else float("nan")
        ala = float(nlla[[k for _, k in pairs]].mean()) if pairs else float("nan")

        row = {
            "doc": name, "kind": kind, "offset": args.offset, "bytes": nbytes,
            "shipped_tokens": len(ids0), "aplus_tokens": len(idsa),
            "shipped_loss": float(nll0.mean()),
            "shipped_bits_per_byte": float(nll0.sum()) / math.log(2) / nbytes,
            "aplus_loss_all": float(nlla.mean()),
            "aplus_loss_ws": float(nlla[is_ws].mean()) if is_ws.any() else None,
            "aplus_loss_other": float(nlla[~is_ws].mean()),
            "aplus_ws_token_share": float(is_ws.float().mean()),
            "aplus_ws_share_of_total_nll": float(nlla[is_ws].sum() / nlla.sum()) if is_ws.any() else 0.0,
            "aplus_bits_per_byte": float(nlla.sum()) / math.log(2) / nbytes,
            "newlines": len(nl_pos),
            "newline_top1_rate": (sum(t_ == nl_id for t_ in top1) / len(nl_pos)) if nl_pos else None,
            "newline_median_rank": (sorted(ranks)[len(ranks) // 2]) if ranks else None,
            "newline_mean_prob": (float(torch.stack([logpa[k, nl_id] for k in nl_pos]).exp().mean())
                                  if nl_pos else None),
            "newline_top1_predictions": [spa.id_to_piece(t_) for t_ in top1[:8]],
            "aligned_tokens": len(pairs), "aligned_same_sequence": same_seq,
            "aligned_loss_shipped": al0, "aligned_loss_aplus": ala,
            "seconds": round(time.time() - t, 1),
        }
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}))

    # Greedy continuations
    prefix = ("Starting Nmap 7.94SVN ( https://nmap.org ) at 2026-12-18 10:42 AEDT\n"
              "Nmap scan report for 192.0.2.10\nHost is up (0.00041s latency).\n"
              "Not shown: 997 closed tcp ports (reset)\nPORT    STATE SERVICE VERSION\n"
              "22/tcp  open  ssh     OpenSSH 8.9p1 Ubuntu 3ubuntu0.6\n")
    gens = {}
    for label, sp, enc in [] if args.offset != 1 else (("shipped", sp0, enc0), ("aplus", spa, enca)):
        ids = [2] + enc(prefix)
        out = []
        with torch.no_grad():
            for _ in range(args.gen_tokens):
                logits, _ = model(torch.tensor([ids + out]))
                out.append(int(logits[0, -1].argmax()))
        pieces = [sp.id_to_piece(i) for i in out]
        text = sp.decode(out)
        if label == "aplus":
            text = text.replace("\n ", "\n")
        gens[label] = {"text": text, "pieces": pieces,
                       "newlines_emitted": sum(p == "<0x0A>" for p in pieces)}
        print(f"\n--- greedy continuation, {label} ---\n{text!r}")

    if args.out:
        args.out.write_text(json.dumps({"docs": rows, "generations": gens,
                                        "python": sys.version.split()[0]}, indent=2) + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
