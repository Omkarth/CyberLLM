#!/usr/bin/env python3
"""
CyberLLM: build token shards for experiment A1 (continued pretraining with
the option A+ tokeniser, formatting kept).

Streams text from Hugging Face with newlines, tabs and indentation intact,
encodes it with the option A+ convention (tokenizer/variants.py: nfkc
normaliser, whitespace kept, a space after each newline) and writes uint16
shards in the layout data/dataloader.py reads:

    OUT/train/shard_0000.npy ... metadata.json
    OUT/val/shard_0000.npy       metadata.json

Each document ends with </s> (id 3), as in data/pipeline/03_tokenize_shard.py.
Validation documents are taken first from each stream, so train and val never
share a document. Stream shard order is shuffled to make it less likely that
A1 reuses the documents of the original pretraining run (that run took the
start of the codeparrot stream and fineweb-edu-score-2).

Primus-FineWeb and Primus-Seed are gated: accept their terms on Hugging Face
and export HF_TOKEN first.

Usage:
    python data/pipeline/a1_build_shards.py --out data/a1_shards
    python data/pipeline/a1_build_shards.py --out /tmp/a1_test --train-tokens 200000 --val-tokens 20000
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.variants import make_option_a  # noqa: E402

EOS_ID = 3
MAX_DOC_CHARS = 100_000
WS_PIECES = ("<0x0A>", "<0x09>", "<0x0D>")

# name: (hf id, config, text field). Other common field names are tried if
# the named one is missing (see stream_texts).
SOURCES = {
    "primus_fineweb": ("trendmicro-ailab/Primus-FineWeb", None, "content"),
    "primus_seed": ("trendmicro-ailab/Primus-Seed", None, "content"),
    "fineweb_edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
    "codeparrot": ("codeparrot/codeparrot-clean", None, "content"),
}
# Code is kept to 15%: with the A+ tokeniser each indentation space is its own
# token (36.6% of codeparrot tokens in a 400-document sample), so at 30% code
# about 11% of the budget would go on single spaces.
DEFAULT_MIX = "primus_fineweb=0.50,primus_seed=0.10,fineweb_edu=0.25,codeparrot=0.15"


def parse_mix(spec):
    mix = {}
    for part in spec.split(","):
        name, _, frac = part.partition("=")
        if name not in SOURCES:
            raise SystemExit(f"unknown source {name!r}; choose from {list(SOURCES)}")
        mix[name] = float(frac)
    total = sum(mix.values())
    return {k: v / total for k, v in mix.items()}


FALLBACK_FIELDS = ("text", "content", "document", "passage")
FAIL_FAST_ROWS = 500


def stream_texts(name, seed):
    """Yield document texts. Stops with an error if the first FAIL_FAST_ROWS
    rows have no usable text, instead of reading the whole dataset for nothing
    (a wrong field name would otherwise stall a paid run)."""
    from datasets import load_dataset

    hf_id, config, field = SOURCES[name]
    fields = (field,) + tuple(f for f in FALLBACK_FIELDS if f != field)
    ds = load_dataset(hf_id, config, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10_000)
    seen = found = 0
    for row in ds:
        seen += 1
        text = next((row[f] for f in fields if isinstance(row.get(f), str)), None)
        if text is not None and text.strip():
            found += 1
            yield text[:MAX_DOC_CHARS]
        elif found == 0 and seen >= FAIL_FAST_ROWS:
            raise SystemExit(f"[{name}] no text in the first {seen} rows of {hf_id}; "
                             f"tried fields {fields}, row has {list(row)}")


class ShardWriter:
    def __init__(self, out_dir, shard_tokens):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_tokens = shard_tokens
        self.buf = []
        self.n_buf = 0
        self.n_shards = 0
        self.total = 0

    def add(self, ids):
        self.buf.append(np.asarray(ids, dtype=np.uint16))
        self.n_buf += len(ids)
        self.total += len(ids)
        if self.n_buf >= self.shard_tokens:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        np.save(self.out_dir / f"shard_{self.n_shards:04d}.npy", np.concatenate(self.buf))
        self.n_shards += 1
        self.buf, self.n_buf = [], 0


def encode_docs(sp, docs):
    # Option A+ convention: a space after every newline (see tokenizer/variants.py).
    return sp.encode([d.replace("\n", "\n ") for d in docs], num_threads=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", default=str(PROJECT_ROOT / "tokenizer/cybersec_tokenizer.model"),
                    help="shipped tokeniser; the option A model is built next to it if missing")
    ap.add_argument("--train-tokens", type=int, default=100_000_000)
    ap.add_argument("--val-tokens", type=int, default=2_000_000)
    ap.add_argument("--mix", default=DEFAULT_MIX)
    ap.add_argument("--shard-tokens", type=int, default=10_000_000)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--batch-docs", type=int, default=256)
    args = ap.parse_args()

    opt_a = Path(args.tokenizer).with_name("cybersec_tokenizer_optA.model")
    if not opt_a.exists():
        make_option_a(args.tokenizer, str(opt_a))
    sp = spm.SentencePieceProcessor(model_file=str(opt_a))
    assert sp.get_piece_size() < 65536, "uint16 shards need a vocabulary under 65,536"
    ws_ids = {sp.piece_to_id(p) for p in WS_PIECES}
    mix = parse_mix(args.mix)

    train = ShardWriter(args.out / "train", args.shard_tokens)
    val = ShardWriter(args.out / "val", args.shard_tokens)
    stats = {}
    t0 = time.time()

    for i, (name, frac) in enumerate(mix.items()):
        want_val = int(args.val_tokens * frac)
        want_train = int(args.train_tokens * frac)
        st = {"docs": 0, "chars": 0, "newlines": 0, "val_tokens": 0, "train_tokens": 0, "ws_tokens": 0}
        print(f"[{name}] target val {want_val:,} + train {want_train:,} tokens", flush=True)
        it = stream_texts(name, args.seed + i)
        while st["val_tokens"] + st["train_tokens"] < want_val + want_train:
            docs = list(itertools.islice(it, args.batch_docs))
            if not docs:
                print(f"[{name}] stream ended early", flush=True)
                break
            for doc, ids in zip(docs, encode_docs(sp, docs)):
                ids = ids + [EOS_ID]
                st["docs"] += 1
                st["chars"] += len(doc)
                st["newlines"] += doc.count("\n")
                st["ws_tokens"] += sum(1 for t in ids if t in ws_ids)
                if st["val_tokens"] < want_val:
                    val.add(ids)
                    st["val_tokens"] += len(ids)
                elif st["train_tokens"] < want_train:
                    train.add(ids)
                    st["train_tokens"] += len(ids)
                else:
                    break
            done = st["val_tokens"] + st["train_tokens"]
            print(f"[{name}] {done:,}/{want_val + want_train:,} tokens, {st['docs']:,} docs, "
                  f"{time.time() - t0:.0f}s", flush=True)
        st["newlines_per_1k_chars"] = round(1000 * st["newlines"] / max(st["chars"], 1), 2)
        st["ws_token_share"] = round(st["ws_tokens"] / max(st["val_tokens"] + st["train_tokens"], 1), 4)
        st["chars_per_token"] = round(st["chars"] / max(st["val_tokens"] + st["train_tokens"], 1), 3)
        stats[name] = st
        print(f"[{name}] {json.dumps(st)}", flush=True)

    train.flush()
    val.flush()
    for w, split in ((train, "train"), (val, "val")):
        meta = {
            "total_tokens": w.total, "num_shards": w.n_shards, "vocab_size": sp.get_piece_size(),
            "eos_id": EOS_ID, "tokenizer": opt_a.name, "convention": "option A+ (space after newline)",
            "mix": mix, "seed": args.seed, "split": split, "sources": stats,
            "source_order": list(mix), "ws_token_ids": sorted(ws_ids),
        }
        (w.out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"done in {time.time() - t0:.0f}s: train {train.total:,} tokens in {train.n_shards} shards, "
          f"val {val.total:,} tokens in {val.n_shards} shards")


if __name__ == "__main__":
    main()
