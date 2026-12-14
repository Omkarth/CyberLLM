#!/usr/bin/env python3
"""
Count how often every token ID occurs in the pretraining shards and write the
IDs that (almost) never occur to a JSON file.

Those IDs barely receive gradient during pretraining, so their (tied)
embeddings stay close to initialisation and can win the softmax at random,
which shows up as junk pieces such as "gether" or "foc" in answers.
training/chat.py and space/app.py read the file and block those IDs.

Usage:
    python scripts/count_token_ids.py
    python scripts/count_token_ids.py --shards "data/processed/shards/*.npy" --max-count 0
"""
import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import sentencepiece as spm

PROJECT_ROOT = Path(__file__).parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default=str(PROJECT_ROOT / "data/processed/shards/*.npy"))
    ap.add_argument("--tokenizer", default=str(PROJECT_ROOT / "tokenizer/cybersec_tokenizer.model"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "tokenizer/unseen_token_ids.json"))
    ap.add_argument("--max-count", type=int, default=0,
                    help="block IDs seen at most this many times (default 0: never seen)")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.shards))
    if not paths:
        raise SystemExit(f"No shards match {args.shards}")

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    vocab = sp.get_piece_size()
    counts = np.zeros(vocab, dtype=np.int64)
    for p in paths:
        shard = np.load(p, mmap_mode="r")
        counts += np.bincount(np.asarray(shard, dtype=np.int64), minlength=vocab)[:vocab]
        print(f"  {Path(p).name}: {len(shard):,} tokens")

    # Never block control tokens or the IDs used as chat tokens (the last 10 IDs)
    # — blocking <|end|> would stop generation from ever ending.
    keep = {sp.pad_id(), sp.unk_id(), sp.bos_id(), sp.eos_id(), *range(vocab - 10, vocab)}
    banned = [i for i in range(vocab) if counts[i] <= args.max_count and i not in keep]

    sha = hashlib.sha256(Path(args.tokenizer).read_bytes()).hexdigest()
    out = {
        "tokenizer_sha256": sha,
        "total_tokens": int(counts.sum()),
        "shards": [Path(p).name for p in paths],
        "max_count": args.max_count,
        "banned_ids": banned,
        "banned_pieces_sample": [sp.id_to_piece(i) for i in banned[:60]],
    }
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"\n{counts.sum():,} tokens counted; {len(banned):,} IDs seen <= {args.max_count} times")
    print("Sample:", out["banned_pieces_sample"][:30])
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
