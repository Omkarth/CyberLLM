#!/usr/bin/env python3
"""
CyberLLM: tokeniser variants for the whitespace experiments (Phase 1).

Option A keeps the vocabulary and merges of cybersec_tokenizer.model and
changes only the normaliser:

  * nmt_nfkc  ->  nfkc   (nmt_nfkc maps \\n, \\r, \\t and other control
                          characters to a space; plain NFKC leaves them alone)
  * remove_extra_whitespaces: True -> False

Characters with no vocabulary piece (\\n, \\t, \\r) then fall back to byte
pieces such as <0x0A>. Text without newlines, tabs or runs of spaces should
tokenise exactly as before; check_compatible() tests that.

Option A+ is option A plus a reversible text convention (encode_nl /
decode_nl): a space is inserted after every newline before encoding and
removed after decoding. Without it the first word of each line loses its
"\u2581" prefix and is split into word-internal pieces (N|map instead of
\u2581Nmap), which the model rarely saw at the start of a word.

Usage:
    python tokenizer/variants.py option-a IN.model OUT.model
"""

import argparse
import tempfile
from pathlib import Path


def _nfkc_charsmap() -> bytes:
    """Return SentencePiece's precompiled 'nfkc' charsmap.

    The charsmap is only stored inside a trained model, so train a throwaway
    model on a few lines and copy it out.
    """
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as pb

    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "c.txt"
        corpus.write_text("\n".join(f"line {i} of tiny corpus abc xyz" for i in range(200)))
        prefix = str(Path(tmp) / "t")
        spm.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=prefix, vocab_size=40,
            model_type="bpe", normalization_rule_name="nfkc", minloglevel=2,
        )
        proto = pb.ModelProto()
        proto.ParseFromString(Path(prefix + ".model").read_bytes())
        return proto.normalizer_spec.precompiled_charsmap


def make_option_a(in_path: str, out_path: str) -> None:
    from sentencepiece import sentencepiece_model_pb2 as pb

    proto = pb.ModelProto()
    proto.ParseFromString(Path(in_path).read_bytes())
    ns = proto.normalizer_spec
    if ns.name != "nmt_nfkc":
        raise SystemExit(f"expected an nmt_nfkc normaliser, found {ns.name!r}")
    ns.name = "nfkc"
    ns.precompiled_charsmap = _nfkc_charsmap()
    ns.remove_extra_whitespaces = False
    # Decoding uses the denormaliser only if one is set; make sure none is.
    proto.denormalizer_spec.Clear()
    Path(out_path).write_bytes(proto.SerializeToString())


def encode_nl(sp, text: str) -> list:
    """Option A+ encode: a space after every newline, so line-initial words
    keep their word-start pieces."""
    return sp.encode(text.replace("\n", "\n "))


def decode_nl(sp, ids) -> str:
    """Inverse of encode_nl."""
    return sp.decode(ids).replace("\n ", "\n")


def check_compatible(orig_path: str, new_path: str, texts) -> list:
    """Return the texts whose token IDs differ between the two tokenisers."""
    import sentencepiece as spm

    a = spm.SentencePieceProcessor(model_file=orig_path)
    b = spm.SentencePieceProcessor(model_file=new_path)
    return [t for t in texts if a.encode(t) != b.encode(t)]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("option-a", help="normaliser-only variant (same vocab)")
    p.add_argument("inp")
    p.add_argument("out")
    args = ap.parse_args()
    if args.cmd == "option-a":
        make_option_a(args.inp, args.out)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
