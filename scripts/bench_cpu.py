#!/usr/bin/env python3
"""Benchmark CPU inference speed for the 350M checkpoint.

Validates that HF Spaces free tier (2 vCPU, fp32) is viable before deploying.
Uses the same custom sampling loop as web/app.py (NOT model.generate()).
"""

import sys
import time
from pathlib import Path

import torch
import sentencepiece as spm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.config import ModelConfig
from model.transformer import CyberLLM


def main() -> None:
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    torch.set_num_threads(threads)  # free Spaces tier has 2 vCPU

    sp = spm.SentencePieceProcessor(
        model_file=str(PROJECT_ROOT / "tokenizer/cybersec_tokenizer.model")
    )
    vocab_size = sp.get_piece_size()
    token_map = {
        "<|system|>": vocab_size - 10, "<|user|>": vocab_size - 9,
        "<|assistant|>": vocab_size - 8, "<|end|>": vocab_size - 7,
    }

    config = ModelConfig.from_yaml(str(PROJECT_ROOT / "configs/model_350m.yaml"))
    model = CyberLLM(config)
    t0 = time.time()
    state = torch.load(
        PROJECT_ROOT / "checkpoints/350m_sft_best.pt",
        map_location="cpu", weights_only=False,
    )
    model.load_state_dict(state)
    model.eval()
    print(f"load: {time.time()-t0:.1f}s, {sum(p.numel() for p in model.parameters())/1e6:.1f}M params, {threads} threads")

    system = "You are CyberLLM, a cybersecurity assistant."
    user = "What is Kerberoasting and how do I detect it?"
    tokens = [token_map["<|system|>"]] + sp.encode(system) + [token_map["<|end|>"]]
    tokens += [token_map["<|user|>"]] + sp.encode(user) + [token_map["<|end|>"]]
    tokens += [token_map["<|assistant|>"]]
    generated = list(tokens)
    end_id, eos_id = token_map["<|end|>"], sp.eos_id()

    max_new, temperature, top_k, top_p, rep_penalty = 60, 0.7, 40, 0.9, 1.3
    t0 = time.time()
    n_gen = 0
    for _ in range(max_new):
        x = torch.tensor([generated[-2048:]], dtype=torch.long)
        with torch.no_grad():
            logits, _ = model(x)
        nl = logits[0, -1].float()
        for tid in set(generated[-50:]):
            if nl[tid] > 0: nl[tid] /= rep_penalty
            else: nl[tid] *= rep_penalty
        nl /= temperature
        topk_vals, topk_idx = torch.topk(nl, min(top_k, nl.size(-1)))
        mask = torch.full_like(nl, float("-inf"))
        mask.scatter_(0, topk_idx, topk_vals)
        probs = torch.softmax(mask, dim=-1)
        sp2, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp2, dim=0)
        sp2[(cum - sp2) >= top_p] = 0
        sp2 /= sp2.sum()
        nt = si[torch.multinomial(sp2, 1)].item()
        if nt == end_id or nt == eos_id:
            break
        generated.append(nt)
        n_gen += 1

    dt = time.time() - t0
    special_ids = set(token_map.values())
    text = sp.decode([t for t in generated[len(tokens):] if t not in special_ids])
    print(f"generated {n_gen} tokens in {dt:.1f}s = {n_gen/dt:.2f} tok/s")
    print(f"est. 200-token response: {200/(n_gen/dt):.0f}s")
    print(f"sample output: {text[:200]}")


if __name__ == "__main__":
    main()
