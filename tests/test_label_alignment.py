#!/usr/bin/env python3
"""
CyberLLM: regression tests for label alignment in pretraining.

data/dataloader.py used to return labels already shifted by one, and
CyberLLM.forward() shifts them again, so pretraining trained the logits at
position t against token t+2. These tests pin the convention: the dataloader
returns labels == input_ids and the model does the single shift.

Usage:
    pytest tests/test_label_alignment.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataloader import CyberLLMDataset  # noqa: E402
from model.config import ModelConfig  # noqa: E402
from model.transformer import CyberLLM  # noqa: E402

VOCAB = 64


def _next(x):
    """Deterministic chain: each token fixes the next. f(x) != f(f(x)) here."""
    return (5 * x + 3) % VOCAB


def _write_shards(tmp_path, tokens, per_shard):
    for i in range(0, len(tokens), per_shard):
        np.save(tmp_path / f"shard_{i // per_shard:03d}.npy",
                np.asarray(tokens[i:i + per_shard], dtype=np.uint16))


def test_dataset_labels_equal_inputs_and_cover_stream(tmp_path):
    stream = np.arange(1000) % 60000
    _write_shards(tmp_path, stream, per_shard=300)
    ds = CyberLLMDataset(shard_dir=str(tmp_path), seq_len=16, shuffle_shards=False)
    seen = []
    for ex in ds:
        assert torch.equal(ex["input_ids"], ex["labels"]), "labels must not be pre-shifted"
        assert ex["input_ids"].shape == (16,)
        seen.extend(ex["input_ids"].tolist())
    # Consecutive, non-overlapping windows over the whole stream.
    assert seen == stream[: len(seen)].tolist()
    assert len(seen) == (len(stream) // 16) * 16


def test_model_learns_next_token_through_dataloader(tmp_path):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    tokens = []
    while len(tokens) < 40_000:
        x = int(rng.integers(VOCAB))
        for _ in range(int(rng.integers(8, 40))):
            tokens.append(x)
            x = _next(x)
    _write_shards(tmp_path, tokens, per_shard=10_000)

    cfg = ModelConfig.tiny()
    cfg.vocab_size = VOCAB
    model = CyberLLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    ds = CyberLLMDataset(shard_dir=str(tmp_path), seq_len=32, shuffle_shards=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=16)

    model.train()
    for step, batch in enumerate(loader):
        _, loss = model(batch["input_ids"], labels=batch["labels"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step >= 60:
            break

    model.eval()
    x = torch.tensor([[int(t) for t in tokens[-64:]]])
    with torch.no_grad():
        logits, _ = model(x)
    pred = logits[0].argmax(-1)
    cur = x[0]
    acc_next = (pred == _next(cur)).float().mean().item()
    acc_skip = (pred == _next(_next(cur))).float().mean().item()
    assert acc_next > 0.9, f"next-token accuracy {acc_next:.2f} (t+2 accuracy {acc_skip:.2f})"
    assert acc_skip < 0.2, f"model predicts t+2 ({acc_skip:.2f})"
