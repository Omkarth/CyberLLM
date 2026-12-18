#!/usr/bin/env python3
"""
CyberLLM: held-out next-token loss for continued pretraining (experiment A1).

Reads a val shard directory written by data/pipeline/a1_build_shards.py,
cuts the token stream into windows of seq_len, and scores evenly spaced
windows so every source in the mix is represented (the build script writes
sources one after another). Reports:

  * overall mean next-token loss (logits at t against token t+1);
  * loss per source (from the token counts in metadata.json);
  * loss on whitespace byte tokens (<0x0A> <0x09> <0x0D>) and on the rest.

Usage (standalone, any state_dict):
    python training/val_eval.py --model final_model/model.pt --val-dir data/a1_shards/val
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class ValSet:
    def __init__(self, val_dir, seq_len, max_windows=None):
        val_dir = Path(val_dir)
        self.meta = json.loads((val_dir / "metadata.json").read_text())
        shards = sorted(val_dir.glob("shard_*.npy"))
        tokens = np.concatenate([np.load(p) for p in shards]).astype(np.int64)
        n = len(tokens) // seq_len
        starts = np.arange(n) * seq_len
        if max_windows and n > max_windows:
            starts = starts[np.linspace(0, n - 1, max_windows).round().astype(int)]
        self.windows = [torch.from_numpy(tokens[s:s + seq_len]) for s in starts]
        # Source of each window, from the per-source token counts (written in order).
        bounds, edge = [], 0
        for name in self.meta.get("source_order", []):
            edge += self.meta["sources"][name]["val_tokens"]
            bounds.append((edge, name))
        self.sources = [next((nm for e, nm in bounds if s < e), "unknown") for s in starts]
        self.ws_ids = torch.tensor(self.meta.get("ws_token_ids", []), dtype=torch.long)


@torch.no_grad()
def evaluate(model, valset, device, batch_size=4, amp_dtype=None):
    was_training = model.training
    model.eval()
    tot = {"all": [0.0, 0], "ws": [0.0, 0], "other": [0.0, 0]}
    per_src = {}
    for i in range(0, len(valset.windows), batch_size):
        x = torch.stack(valset.windows[i:i + batch_size]).to(device)
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits, _ = model(x)
        else:
            logits, _ = model(x)
        tgt = x[:, 1:]
        nll = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                              tgt.reshape(-1), reduction="none").view_as(tgt)
        is_ws = torch.isin(tgt, valset.ws_ids.to(device))
        for key, m in (("all", torch.ones_like(is_ws)), ("ws", is_ws), ("other", ~is_ws)):
            tot[key][0] += float(nll[m].sum())
            tot[key][1] += int(m.sum())
        for j, src in enumerate(valset.sources[i:i + batch_size]):
            acc = per_src.setdefault(src, [0.0, 0])
            acc[0] += float(nll[j].sum())
            acc[1] += nll.size(1)
    if was_training:
        model.train()
    out = {f"val/loss_{k}" if k != "all" else "val/loss": (s / n if n else None) for k, (s, n) in tot.items()}
    out.update({f"val/loss_{src}": s / n for src, (s, n) in per_src.items()})
    out["val/tokens"] = tot["all"][1]
    return out


def main():
    from model.config import ModelConfig
    from model.transformer import CyberLLM

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs/model_1b.yaml"))
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    model = CyberLLM(ModelConfig.from_yaml(args.config))
    obj = torch.load(args.model, map_location="cpu", weights_only=False, mmap=True)
    if isinstance(obj, dict) and "model_state_dict" in obj:
        obj = obj["model_state_dict"]
    model.load_state_dict(obj)
    model.to(args.device)
    amp = torch.bfloat16 if args.device == "cuda" else None
    res = evaluate(model, ValSet(args.val_dir, args.seq_len, args.max_windows), args.device, amp_dtype=amp)
    print(json.dumps(res, indent=2))
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
