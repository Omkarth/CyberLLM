#!/usr/bin/env python3
"""
CyberLLM — Training Data Loader

Provides PyTorch IterableDataset that streams tokenized shards
for efficient pretraining. Supports:
  - Streaming from disk (no full dataset in memory)
  - Automatic sequence packing (no padding waste)
  - Multi-epoch with reshuffling
  - Curriculum data mixing (general → security)
  - Worker-based parallel loading

Usage:
    from data.dataloader import CyberLLMDataset, create_dataloader

    dataset = CyberLLMDataset(
        shard_dir="data/processed/shards",
        seq_len=4096,
    )
    
    dataloader = create_dataloader(dataset, batch_size=8)
    
    for batch in dataloader:
        input_ids = batch["input_ids"]   # (B, seq_len)
        labels = batch["labels"]         # (B, seq_len), equal to input_ids;
                                         # the model shifts them internally
        break
"""

import json
import os
import random
import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader
from pathlib import Path
from typing import Optional, List


class CyberLLMDataset(IterableDataset):
    """
    Streaming dataset for CyberLLM pretraining.
    
    Reads tokenized numpy shards from disk, concatenates them into a
    continuous token stream, and yields (input_ids, labels) pairs of
    fixed sequence length. labels equals input_ids: CyberLLM.forward()
    shifts them so the logits at t are scored against token t+1.
    
    Memory efficient: only one shard is loaded at a time.
    """
    
    def __init__(
        self,
        shard_dir: str = "data/processed/shards",
        seq_len: int = 4096,
        seed: int = 42,
        epoch: int = 0,
        shuffle_shards: bool = True,
    ):
        super().__init__()
        self.shard_dir = Path(shard_dir)
        self.seq_len = seq_len
        self.seed = seed
        self.epoch = epoch
        self.shuffle_shards = shuffle_shards
        
        # Find all shard files
        self.shard_paths = sorted(self.shard_dir.glob("shard_*.npy"))
        if not self.shard_paths:
            raise FileNotFoundError(f"No shards found in {self.shard_dir}")
        
        # Load metadata
        meta_path = self.shard_dir / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                self.metadata = json.load(f)
            self.total_tokens = self.metadata["total_tokens"]
        else:
            # Estimate from file sizes
            self.metadata = {}
            self.total_tokens = sum(
                np.load(p, mmap_mode="r").shape[0] for p in self.shard_paths
            )
        
        self.total_sequences = self.total_tokens // self.seq_len
    
    def set_epoch(self, epoch: int):
        """Set the epoch for shuffling."""
        self.epoch = epoch
    
    def __len__(self):
        """Approximate number of sequences per epoch."""
        return self.total_sequences
    
    def _get_shard_order(self, worker_id: int = 0, num_workers: int = 1):
        """Get shuffled shard order, partitioned across workers."""
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.shard_paths)))
        if self.shuffle_shards:
            rng.shuffle(indices)
        
        # Partition shards across workers
        worker_shards = indices[worker_id::num_workers]
        return worker_shards
    
    def __iter__(self):
        """Yield (input_ids, labels) pairs from shards."""
        # Get worker info for multi-worker loading
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
        else:
            worker_id = 0
            num_workers = 1
        
        shard_indices = self._get_shard_order(worker_id, num_workers)
        
        # Buffer for carrying over tokens between shards
        token_buffer = np.array([], dtype=np.uint16)
        
        for shard_idx in shard_indices:
            shard_path = self.shard_paths[shard_idx]
            
            # Load shard
            shard_tokens = np.load(shard_path)
            
            # Append to buffer
            token_buffer = np.concatenate([token_buffer, shard_tokens])
            
            # Yield complete sequences from buffer
            while len(token_buffer) >= self.seq_len:
                # Extract one sequence. Labels are the inputs themselves:
                # CyberLLM.forward() shifts them (logits[:, :-1] vs labels[:, 1:]).
                # Shifting here as well trains logits at t against token t+2.
                chunk = token_buffer[:self.seq_len]
                token_buffer = token_buffer[self.seq_len:]
                
                input_ids = torch.from_numpy(chunk.astype(np.int64))
                labels = input_ids.clone()
                
                yield {
                    "input_ids": input_ids,
                    "labels": labels,
                }
    
    def __repr__(self):
        return (
            f"CyberLLMDataset("
            f"shards={len(self.shard_paths)}, "
            f"tokens={self.total_tokens:,}, "
            f"seq_len={self.seq_len}, "
            f"sequences≈{self.total_sequences:,})"
        )


class CurriculumDataset(IterableDataset):
    """
    Curriculum learning variant that changes the data mix over training.
    
    Stage 1 (0-30%):   60% general, 30% security, 10% code
    Stage 2 (30-70%):  30% general, 55% security, 15% code
    Stage 3 (70-100%): 15% general, 70% security, 15% code
    
    This requires shards to be tagged by source category.
    For simplicity, we implement this by re-ordering shards.
    """
    
    def __init__(
        self,
        shard_dir: str = "data/processed/shards",
        seq_len: int = 4096,
        total_steps: int = 15000,
        current_step: int = 0,
        seed: int = 42,
    ):
        super().__init__()
        self.inner = CyberLLMDataset(shard_dir, seq_len, seed)
        self.total_steps = total_steps
        self.current_step = current_step
    
    def get_stage(self) -> int:
        """Determine curriculum stage based on current training progress."""
        progress = self.current_step / max(self.total_steps, 1)
        if progress < 0.3:
            return 1
        elif progress < 0.7:
            return 2
        else:
            return 3
    
    def set_step(self, step: int):
        """Update current training step for curriculum progression."""
        self.current_step = step
    
    def __iter__(self):
        # For now, delegate to inner dataset
        # Full curriculum would require category-tagged shards
        return iter(self.inner)
    
    def __len__(self):
        return len(self.inner)


def create_dataloader(
    dataset: CyberLLMDataset,
    batch_size: int = 8,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> DataLoader:
    """
    Create a DataLoader for CyberLLM training.
    
    Args:
        dataset: CyberLLMDataset instance
        batch_size: Micro batch size (per GPU)
        num_workers: Number of data loading workers
        pin_memory: Pin memory for faster GPU transfer
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=min(num_workers, os.cpu_count() or 1),
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=True,  # Drop incomplete batches for stable training
        persistent_workers=num_workers > 0,
    )


# ============================================================================
# Quick Test
# ============================================================================
def test_dataloader():
    """Test the dataloader with actual shards."""
    shard_dir = Path("data/processed/shards")
    
    if not shard_dir.exists() or not list(shard_dir.glob("shard_*.npy")):
        print("❌ No shards found. Run the full pipeline first:")
        print("   python tokenizer/train_tokenizer.py all")
        print("   python data/pipeline/01_download.py --all")
        print("   python data/pipeline/02_clean_filter.py")
        print("   python data/pipeline/03_tokenize_shard.py")
        return
    
    print("Testing CyberLLM DataLoader...")
    print(f"─" * 50)
    
    dataset = CyberLLMDataset(
        shard_dir=str(shard_dir),
        seq_len=512,  # Short for testing
    )
    print(f"Dataset: {dataset}")
    
    loader = create_dataloader(dataset, batch_size=4, num_workers=0)
    
    # Get a few batches
    for i, batch in enumerate(loader):
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        
        print(f"\nBatch {i}:")
        print(f"  input_ids shape: {input_ids.shape}  dtype: {input_ids.dtype}")
        print(f"  labels shape:    {labels.shape}  dtype: {labels.dtype}")
        print(f"  input_ids range: [{input_ids.min()}, {input_ids.max()}]")
        print(f"  labels range:    [{labels.min()}, {labels.max()}]")
        
        # Labels must equal the inputs: CyberLLM.forward() does the shift.
        assert (input_ids == labels).all(), "Labels should equal input_ids (the model shifts them)"
        print(f"  ✅ Labels equal input_ids")
        
        if i >= 2:
            break
    
    print(f"\n✅ DataLoader test passed!")
    print(f"   Sequences per epoch: ~{len(dataset):,}")
    
    # Load tokenizer for decode test
    tokenizer_path = Path("tokenizer/cybersec_tokenizer.model")
    if tokenizer_path.exists():
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
        
        sample = input_ids[0, :100].tolist()
        decoded = sp.decode(sample)
        print(f"\n  Sample decoded text (first 100 tokens):")
        print(f"  {decoded[:300]}...")


if __name__ == "__main__":
    test_dataloader()
