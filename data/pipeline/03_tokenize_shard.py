#!/usr/bin/env python3
"""
CyberLLM — Phase 2B: Tokenize Clean Text & Create Training Shards

Reads cleaned text files, tokenizes with cybersec BPE tokenizer,
and saves as numpy shards ready for training.

Usage:
    python data/pipeline/03_tokenize_shard.py
    python data/pipeline/03_tokenize_shard.py --shard-size 500  # MB per shard
    python data/pipeline/03_tokenize_shard.py --stats            # Show shard stats
"""

import argparse
import json
import os
import sys
import struct
import time
import random
import numpy as np
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent
CLEAN_DIR = PROJECT_ROOT / "data" / "processed" / "clean_text"
SHARD_DIR = PROJECT_ROOT / "data" / "processed" / "shards"
TOKENIZER_PATH = PROJECT_ROOT / "tokenizer" / "cybersec_tokenizer.model"
sys.path.insert(0, str(PROJECT_ROOT))


def log(msg: str):
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] {msg}")


# ============================================================================
# Tokenize and Shard
# ============================================================================
def tokenize_and_shard(shard_size_mb: int = 500, seq_len: int = 4096):
    """
    Tokenize all cleaned text files and create numpy shards.
    
    Each shard is a flat numpy array of uint16 token IDs.
    Training loop will slice these into (input, target) pairs.
    
    Args:
        shard_size_mb: Target size per shard in MB
        seq_len: Sequence length (for stats calculation)
    """
    print("=" * 60)
    print("  CyberLLM — Tokenization & Sharding")
    print("=" * 60)
    
    # Check prerequisites
    if not CLEAN_DIR.exists() or not list(CLEAN_DIR.glob("*.txt")):
        print("  ❌ No cleaned data found in", CLEAN_DIR)
        print("     Run: python data/pipeline/02_clean_filter.py")
        return
    
    if not TOKENIZER_PATH.exists():
        print("  ❌ Tokenizer not found at", TOKENIZER_PATH)
        print("     Run: python tokenizer/train_tokenizer.py all")
        return
    
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load tokenizer
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))
    vocab_size = sp.get_piece_size()
    eos_id = sp.eos_id()
    
    log(f"Tokenizer: vocab_size={vocab_size:,}, eos_id={eos_id}")
    log(f"Target shard size: {shard_size_mb} MB")
    
    # Determine dtype: uint16 if vocab < 65536, else uint32
    if vocab_size <= 65535:
        dtype = np.uint16
        bytes_per_token = 2
        log(f"Using uint16 (vocab fits in 16 bits)")
    else:
        dtype = np.uint32
        bytes_per_token = 4
        log(f"Using uint32 (vocab > 65535)")
    
    tokens_per_shard = (shard_size_mb * 1024 * 1024) // bytes_per_token
    
    # Collect all source files with their data mix category
    source_files = {}
    for f in sorted(CLEAN_DIR.glob("*.txt")):
        # Classify source into data mix category
        name = f.stem
        if name == "general":
            category = "general"
        elif name == "code":
            category = "code"
        elif name in ("nvd", "mitre", "stackexchange", "wikipedia", "rfc", "security"):
            category = "security"
        else:
            category = "security"  # Default to security for unknown sources
        source_files[f] = category
    
    log(f"Source files: {len(source_files)}")
    for f, cat in source_files.items():
        mb = f.stat().st_size / (1024 * 1024)
        log(f"  {f.name:<25} ({cat}) — {mb:.1f} MB")
    
    # Tokenize all documents
    log("\nTokenizing all documents...")
    all_tokens = []  # List of token arrays, one per document
    total_tokens = 0
    total_docs = 0
    tokens_by_category = {"general": 0, "security": 0, "code": 0}
    
    for filepath, category in source_files.items():
        log(f"  Tokenizing {filepath.name}...")
        doc_buffer = []
        file_tokens = 0
        
        with open(filepath) as f:
            for line in f:
                line = line.strip()
                if line == "" and doc_buffer:
                    # End of document — tokenize
                    doc_text = "\n".join(doc_buffer)
                    if len(doc_text) > 20:
                        ids = sp.encode(doc_text)
                        ids.append(eos_id)  # Add EOS between documents
                        token_array = np.array(ids, dtype=dtype)
                        all_tokens.append(token_array)
                        file_tokens += len(ids)
                        total_docs += 1
                    doc_buffer = []
                else:
                    doc_buffer.append(line)
            
            # Handle last document in file
            if doc_buffer:
                doc_text = "\n".join(doc_buffer)
                if len(doc_text) > 20:
                    ids = sp.encode(doc_text)
                    ids.append(eos_id)
                    token_array = np.array(ids, dtype=dtype)
                    all_tokens.append(token_array)
                    file_tokens += len(ids)
                    total_docs += 1
        
        total_tokens += file_tokens
        tokens_by_category[category] = tokens_by_category.get(category, 0) + file_tokens
        log(f"    → {file_tokens:,} tokens from {filepath.name}")
    
    log(f"\n  Total documents: {total_docs:,}")
    log(f"  Total tokens:    {total_tokens:,}")
    log(f"  Tokens by category:")
    for cat, count in tokens_by_category.items():
        pct = count / max(total_tokens, 1) * 100
        log(f"    {cat:<12} {count:>12,} ({pct:.1f}%)")
    
    # Shuffle documents
    log("\nShuffling documents...")
    random.seed(42)
    random.shuffle(all_tokens)
    
    # Concatenate all tokens into one giant array
    log("Concatenating tokens...")
    all_flat = np.concatenate(all_tokens)
    log(f"  Flat array: {len(all_flat):,} tokens ({len(all_flat) * bytes_per_token / 1e9:.2f} GB)")
    
    # Split into shards
    num_shards = max(1, len(all_flat) // tokens_per_shard)
    if len(all_flat) % tokens_per_shard > tokens_per_shard * 0.1:
        num_shards += 1
    
    log(f"\nWriting {num_shards} shards to {SHARD_DIR}/")
    
    for i in range(num_shards):
        start = i * tokens_per_shard
        end = min((i + 1) * tokens_per_shard, len(all_flat))
        shard = all_flat[start:end]
        
        shard_path = SHARD_DIR / f"shard_{i:04d}.npy"
        np.save(shard_path, shard)
        
        mb = shard.nbytes / (1024 * 1024)
        seqs = len(shard) // seq_len
        log(f"  shard_{i:04d}.npy: {len(shard):>12,} tokens ({mb:.1f} MB, ~{seqs:,} sequences)")
    
    # Write metadata
    metadata = {
        "total_tokens": int(total_tokens),
        "total_documents": total_docs,
        "vocab_size": vocab_size,
        "dtype": str(dtype),
        "num_shards": num_shards,
        "shard_size_tokens": tokens_per_shard,
        "seq_len": seq_len,
        "tokens_by_category": tokens_by_category,
        "eos_id": eos_id,
        "tokenizer": str(TOKENIZER_PATH),
        "created": datetime.now().isoformat(),
    }
    
    meta_path = SHARD_DIR / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"  Sharding Complete!")
    print(f"{'='*60}")
    print(f"  Total tokens:      {total_tokens:,}")
    print(f"  Total sequences:   {total_tokens // seq_len:,} (at seq_len={seq_len})")
    print(f"  Shards:            {num_shards}")
    print(f"  Output directory:  {SHARD_DIR}")
    print(f"  Metadata:          {meta_path}")
    
    # Training estimate
    from model.config import ModelConfig
    cfg = ModelConfig.small_125m()
    target_tokens = 8_000_000_000  # 8B
    epochs_needed = target_tokens / max(total_tokens, 1)
    print(f"\n  Training estimates (125M model, 8B token target):")
    print(f"    Epochs needed:   {epochs_needed:.1f}")
    if epochs_needed > 10:
        print(f"    ⚠️  Need {epochs_needed:.0f} epochs — consider adding more data")
        print(f"       Target: {target_tokens / 1e9:.0f}B tokens, have: {total_tokens / 1e9:.2f}B")
    elif epochs_needed > 4:
        print(f"    ⚠️  {epochs_needed:.1f} epochs is OK but more data would help")
    else:
        print(f"    ✅ Good data quantity — {epochs_needed:.1f} epochs is reasonable")
    
    print(f"\n  ✅ Ready for Phase 3 (implement transformer) or Phase 4 (training)")


def show_stats():
    """Show statistics for existing shards."""
    print("=" * 60)
    print("  Shard Statistics")
    print("=" * 60)
    
    if not SHARD_DIR.exists():
        print("  ❌ No shards found. Run the pipeline first.")
        return
    
    meta_path = SHARD_DIR / "metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        print(f"\n  Metadata:")
        print(f"    Total tokens:    {meta['total_tokens']:,}")
        print(f"    Total documents: {meta['total_documents']:,}")
        print(f"    Vocab size:      {meta['vocab_size']:,}")
        print(f"    Num shards:      {meta['num_shards']}")
        print(f"    Seq length:      {meta['seq_len']}")
        print(f"    Sequences:       {meta['total_tokens'] // meta['seq_len']:,}")
        if "tokens_by_category" in meta:
            print(f"    Data mix:")
            for cat, count in meta["tokens_by_category"].items():
                pct = count / max(meta["total_tokens"], 1) * 100
                print(f"      {cat:<12} {count:>12,} ({pct:.1f}%)")
    
    print(f"\n  Shard files:")
    total_mb = 0
    for f in sorted(SHARD_DIR.glob("shard_*.npy")):
        mb = f.stat().st_size / (1024 * 1024)
        total_mb += mb
        arr = np.load(f)
        print(f"    {f.name}: {len(arr):>12,} tokens ({mb:.1f} MB)")
    
    print(f"    {'─'*45}")
    print(f"    Total: {total_mb:.1f} MB on disk")


def main():
    parser = argparse.ArgumentParser(description="CyberLLM Tokenization & Sharding")
    parser.add_argument("--shard-size", type=int, default=500,
                       help="Target shard size in MB (default: 500)")
    parser.add_argument("--seq-len", type=int, default=4096,
                       help="Sequence length for stats (default: 4096)")
    parser.add_argument("--stats", action="store_true",
                       help="Show stats for existing shards")
    args = parser.parse_args()
    
    if args.stats:
        show_stats()
    else:
        tokenize_and_shard(args.shard_size, args.seq_len)


if __name__ == "__main__":
    main()
