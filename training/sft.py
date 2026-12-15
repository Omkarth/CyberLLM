#!/usr/bin/env python3
"""
CyberLLM — Phase 5: Supervised Fine-Tuning (SFT)

Fine-tunes the pretrained base model on cybersecurity instruction data.
Designed to run locally on MacBook Air M4 (MPS) — no cloud needed.

Features:
  - Full fine-tuning (100M params fits in 16GB)
  - Loss masking (only compute loss on assistant responses)
  - Chat template with special tokens
  - Checkpointing + resume
  - Validation loss tracking

Usage:
    # Build SFT dataset first
    python training/build_sft_data.py

    # Run fine-tuning
    python training/sft.py

    # Resume from checkpoint
    python training/sft.py --resume checkpoints/sft/step_500

    # Custom settings
    python training/sft.py --epochs 5 --lr 2e-5 --batch-size 4
"""

import argparse
import json
import math
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.config import ModelConfig
from model.transformer import CyberLLM


# ============================================================================
# Special Tokens for Chat Template
# ============================================================================
SPECIAL_TOKENS = {
    "<|system|>": None,   # IDs assigned during setup
    "<|user|>": None,
    "<|assistant|>": None,
    "<|end|>": None,
}


def setup_tokenizer(tokenizer_path: str):
    """Load tokenizer and register special tokens."""
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=tokenizer_path)

    # Map special tokens to IDs (use high-range unused IDs)
    vocab_size = sp.get_piece_size()
    token_map = {}
    for i, token in enumerate(SPECIAL_TOKENS.keys()):
        # Check if token already exists in vocab
        tid = sp.piece_to_id(token)
        if tid == sp.unk_id():
            # Assign from end of vocab range
            tid = vocab_size - 10 + i
        token_map[token] = tid
        SPECIAL_TOKENS[token] = tid

    return sp, token_map


def encode_conversation(sp, token_map: dict, text: str) -> Tuple[List[int], List[bool]]:
    """
    Encode a formatted conversation and return (token_ids, assistant_mask).
    assistant_mask[i] = True if token i is part of an assistant response.
    """
    tokens = []
    assistant_mask = []

    # Split by special tokens and encode each segment
    parts = text.split("<|")
    in_assistant = False

    for part in parts:
        if not part:
            continue

        if part.startswith("system|>"):
            content = part[len("system|>"):]
            if content.endswith("<|end|>"):
                content = content[:-len("<|end|>")]
            tokens.append(token_map["<|system|>"])
            assistant_mask.append(False)
            encoded = sp.encode(content)
            tokens.extend(encoded)
            assistant_mask.extend([False] * len(encoded))
            tokens.append(token_map["<|end|>"])
            assistant_mask.append(False)
            in_assistant = False

        elif part.startswith("user|>"):
            content = part[len("user|>"):]
            if content.endswith("<|end|>"):
                content = content[:-len("<|end|>")]
            tokens.append(token_map["<|user|>"])
            assistant_mask.append(False)
            encoded = sp.encode(content)
            tokens.extend(encoded)
            assistant_mask.extend([False] * len(encoded))
            tokens.append(token_map["<|end|>"])
            assistant_mask.append(False)
            in_assistant = False

        elif part.startswith("assistant|>"):
            content = part[len("assistant|>"):]
            if content.endswith("<|end|>"):
                content = content[:-len("<|end|>")]
            tokens.append(token_map["<|assistant|>"])
            assistant_mask.append(False)
            in_assistant = True
            encoded = sp.encode(content)
            tokens.extend(encoded)
            assistant_mask.extend([True] * len(encoded))  # These are what we train on
            tokens.append(token_map["<|end|>"])
            assistant_mask.append(True)
            in_assistant = False

        elif part.startswith("end|>"):
            # Already handled above
            continue

        else:
            # Raw text (shouldn't happen with proper formatting)
            encoded = sp.encode(part)
            tokens.extend(encoded)
            assistant_mask.extend([in_assistant] * len(encoded))

    return tokens, assistant_mask


# ============================================================================
# SFT Dataset
# ============================================================================
class SFTDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data_path: str, sp, token_map: dict, max_len: int = 2048):
        self.max_len = max_len
        self.examples = []

        print(f"  Loading SFT data from {data_path}...")
        with open(data_path, encoding="utf-8-sig") as f:
            for line in f:
                record = json.loads(line)
                text = record["text"]

                tokens, asst_mask = encode_conversation(sp, token_map, text)

                # Truncate if needed
                if len(tokens) > max_len:
                    tokens = tokens[:max_len]
                    asst_mask = asst_mask[:max_len]

                if len(tokens) > 10 and any(asst_mask):  # Must have some assistant content
                    self.examples.append({
                        "input_ids": tokens,
                        "assistant_mask": asst_mask,
                    })

        print(f"  ✅ Loaded {len(self.examples):,} examples (max_len={max_len})")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        return {
            "input_ids": torch.tensor(ex["input_ids"], dtype=torch.long),
            "assistant_mask": torch.tensor(ex["assistant_mask"], dtype=torch.bool),
        }


def collate_fn(batch):
    """Pad batch to same length."""
    max_len = max(len(ex["input_ids"]) for ex in batch)

    input_ids = []
    labels = []

    for ex in batch:
        ids = ex["input_ids"]
        mask = ex["assistant_mask"]
        pad_len = max_len - len(ids)

        # Pad input_ids
        padded_ids = F.pad(ids, (0, pad_len), value=0)
        input_ids.append(padded_ids)

        # Create labels: -100 for non-assistant tokens (ignored in loss)
        lab = ids.clone()
        lab[~mask] = -100
        padded_lab = F.pad(lab, (0, pad_len), value=-100)
        labels.append(padded_lab)

    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
    }


# ============================================================================
# Training Loop
# ============================================================================
def train_sft(
    model_path: str,
    config_path: str,
    data_path: str,
    tokenizer_path: str,
    checkpoint_dir: str = "checkpoints/sft",
    epochs: int = 3,
    lr: float = 2e-5,
    batch_size: int = 2,
    grad_accum: int = 8,
    max_len: int = 2048,
    device: str = "auto",
    resume_from: str = None,
):
    # Flush every line, so "| tee sft.log" keeps the log even if the run dies
    # (the 1B's SFT validation loss was lost to output buffering).
    sys.stdout.reconfigure(line_buffering=True)
    print("╔════════════════════════════════════════════════════════════╗")
    print("║        CyberLLM — Supervised Fine-Tuning (SFT)          ║")
    print("╚════════════════════════════════════════════════════════════╝")

    # Device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"\n  Device: {device}")

    # BF16 mixed precision on CUDA (config requests bf16); no-op elsewhere.
    def autocast_ctx():
        if device == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    # Load tokenizer
    sp, token_map = setup_tokenizer(tokenizer_path)
    print(f"  Tokenizer: {sp.get_piece_size():,} vocab")
    print(f"  Special tokens: {token_map}")

    # Load model config and pretrained weights
    config = ModelConfig.from_yaml(config_path)
    model = CyberLLM(config)

    print(f"  Loading pretrained weights from {model_path}...")
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.enable_gradient_checkpointing()
    print(f"  ✅ Model loaded: {model.get_num_params_str()} parameters (grad checkpointing enabled)")

    # Dataset
    dataset = SFTDataset(data_path, sp, token_map, max_len=max_len)

    # Split train/val (95/5)
    val_size = max(10, len(dataset) // 20)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=0, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0
    )

    print(f"\n  Training examples: {train_size:,}")
    print(f"  Validation examples: {val_size:,}")
    print(f"  Batch size: {batch_size} × {grad_accum} accumulation = {batch_size * grad_accum} effective")
    print(f"  Epochs: {epochs}")
    print(f"  Learning rate: {lr}")

    steps_per_epoch = len(train_loader) // grad_accum
    total_steps = steps_per_epoch * epochs
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Total steps: {total_steps}")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    # LR schedule: linear warmup then cosine decay
    warmup_steps = min(100, total_steps // 10)

    def get_lr(step):
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return lr * 0.5 * (1 + math.cos(math.pi * progress))

    # Resume
    start_step = 0
    if resume_from:
        ckpt = torch.load(Path(resume_from) / "checkpoint.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = ckpt["step"]
        print(f"  ✅ Resumed from step {start_step}")

    # Checkpoint dir
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # Training
    print(f"\n{'━'*60}")
    print(f"  Starting SFT from step {start_step}")
    print(f"{'━'*60}\n")

    model.train()
    global_step = start_step
    best_val_loss = float("inf")
    train_start = time.time()

    for epoch in range(epochs):
        running_loss = 0.0
        micro_step = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            with autocast_ctx():
                logits, loss = model(input_ids, labels=labels)
            loss = loss / grad_accum
            loss.backward()

            running_loss += loss.item()
            micro_step += 1

            if micro_step % grad_accum == 0:
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                # Update LR
                current_lr = get_lr(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                # Clear MPS cache to prevent memory leak
                if device == "mps" and hasattr(torch, "mps"):
                    torch.mps.empty_cache()

                global_step += 1
                accumulated_loss = running_loss
                running_loss = 0.0

                # Log every 10 steps
                if global_step % 10 == 0:
                    elapsed = time.time() - train_start
                    print(
                        f"  epoch {epoch+1}/{epochs} | "
                        f"step {global_step}/{total_steps} | "
                        f"loss {accumulated_loss:.4f} | "
                        f"lr {current_lr:.2e} | "
                        f"time {elapsed/60:.0f}m"
                    )

                # Save checkpoint every 200 steps
                if global_step % 200 == 0:
                    save_path = Path(checkpoint_dir) / f"step_{global_step}"
                    save_path.mkdir(parents=True, exist_ok=True)
                    torch.save({
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "step": global_step,
                        "epoch": epoch,
                    }, save_path / "checkpoint.pt")
                    print(f"  💾 Checkpoint: {save_path}")

        # Validation at end of each epoch
        model.eval()
        val_loss = 0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                with autocast_ctx():
                    _, loss = model(input_ids, labels=labels)
                val_loss += loss.item()
                val_batches += 1

        avg_val_loss = val_loss / max(val_batches, 1)
        print(f"\n  📊 Epoch {epoch+1} | Val loss: {avg_val_loss:.4f} | Perplexity: {math.exp(min(avg_val_loss, 20)):.1f}")

        # Keep the validation history on disk next to the checkpoints
        history_path = Path(checkpoint_dir) / "val_history.json"
        history = json.loads(history_path.read_text()) if history_path.exists() else []
        history.append({
            "epoch": epoch + 1, "step": global_step, "val_loss": round(avg_val_loss, 4),
            "train_examples": train_size, "val_examples": val_size,
            "data": str(data_path), "model": str(model_path), "lr": lr,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps(history, indent=2))

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = Path(checkpoint_dir) / "best"
            best_path.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), best_path / "model.pt")
            (best_path / "meta.json").write_text(json.dumps(history[-1], indent=2))
            print(f"  ⭐ New best model saved! (val_loss={avg_val_loss:.4f})")

        model.train()

    # Save final model
    final_path = Path(checkpoint_dir) / "final"
    final_path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), final_path / "model.pt")

    total_time = time.time() - train_start
    print(f"\n{'━'*60}")
    print(f"  ✅ SFT Complete!")
    print(f"  Total time: {total_time/60:.0f} minutes")
    print(f"  Best val loss: {best_val_loss:.4f}")
    print(f"  Final model: {final_path}/model.pt")
    print(f"  Best model: {Path(checkpoint_dir)}/best/model.pt")
    print(f"\n  Next: python training/chat.py --model {final_path}/model.pt")
    print(f"{'━'*60}")


# ============================================================================
# CLI
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="CyberLLM SFT Training")
    parser.add_argument("--model", type=str, default="checkpoints/final_model/model.pt",
                       help="Path to pretrained model weights")
    parser.add_argument("--config", type=str, default="configs/model_125m.yaml",
                       help="Model config YAML")
    parser.add_argument("--data", type=str, default="data/sft/cybersec_sft.jsonl",
                       help="SFT dataset path")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/cybersec_tokenizer.model",
                       help="Tokenizer model path")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/sft")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", type=str, default=None)

    args = parser.parse_args()

    # Verify files exist
    for name, path in [("Model", args.model), ("Config", args.config),
                       ("Data", args.data), ("Tokenizer", args.tokenizer)]:
        if not Path(path).exists():
            print(f"  ❌ {name} not found: {path}")
            if name == "Data":
                print(f"     Run: python training/build_sft_data.py")
            return

    train_sft(
        model_path=args.model,
        config_path=args.config,
        data_path=args.data,
        tokenizer_path=args.tokenizer,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_len=args.max_len,
        device=args.device,
        resume_from=args.resume,
    )


if __name__ == "__main__":
    main()
