#!/usr/bin/env python3
"""
CyberLLM — Phase 4: Pretraining Script

Full pretraining loop for CyberLLM on a single A100/H100 GPU.
Designed for RunPod spot instances with aggressive checkpointing.

Features:
  - Mixed precision (BF16)
  - Gradient accumulation
  - Cosine LR schedule with warmup
  - W&B logging
  - Auto-checkpoint every N steps + on SIGTERM (spot preemption)
  - Resume from checkpoint
  - Curriculum data mixing

Usage:
    # Local test (tiny model, CPU/MPS, verify everything works)
    python training/pretrain.py --test-local

    # Full training on RunPod A100
    python training/pretrain.py --config configs/model_125m.yaml

    # Resume from checkpoint
    python training/pretrain.py --config configs/model_125m.yaml --resume checkpoints/step_5000
"""

import argparse
import json
import math
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.config import ModelConfig, TrainingConfig
from model.transformer import CyberLLM
from data.dataloader import CyberLLMDataset, create_dataloader
from training.val_eval import ValSet, evaluate


# ============================================================================
# Learning Rate Schedule
# ============================================================================
def get_lr(step: int, cfg: TrainingConfig) -> float:
    """Cosine learning rate schedule with linear warmup."""
    # Linear warmup
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps

    # Cosine decay
    total = cfg.total_steps
    progress = (step - cfg.warmup_steps) / max(total - cfg.warmup_steps, 1)
    progress = min(progress, 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_learning_rate + coeff * (cfg.learning_rate - cfg.min_learning_rate)


# ============================================================================
# Checkpointing
# ============================================================================
def save_checkpoint(
    model: CyberLLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    epoch: int,
    loss: float,
    config: dict,
    save_dir: str,
):
    """Save a full training checkpoint."""
    save_path = Path(save_dir) / f"step_{step}"
    save_path.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "epoch": epoch,
        "loss": loss,
    }, save_path / "checkpoint.pt")

    # Save config for reproducibility
    with open(save_path / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"  💾 Checkpoint saved: {save_path}")
    return save_path


def load_checkpoint(checkpoint_dir: str, model: CyberLLM, optimizer: torch.optim.Optimizer, device: str):
    """Load a training checkpoint."""
    ckpt_path = Path(checkpoint_dir) / "checkpoint.pt"
    if not ckpt_path.exists():
        print(f"  ❌ No checkpoint found at {ckpt_path}")
        return 0, 0, 10.0

    print(f"  📂 Loading checkpoint from {checkpoint_dir}...")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    step = checkpoint["step"]
    epoch = checkpoint["epoch"]
    loss = checkpoint["loss"]
    print(f"  ✅ Resumed from step {step}, epoch {epoch}, loss {loss:.4f}")
    return step, epoch, loss


def cleanup_old_checkpoints(save_dir: str, keep_last_n: int = 5):
    """Keep only the N most recent checkpoints."""
    save_path = Path(save_dir)
    checkpoints = sorted(save_path.glob("step_*"), key=lambda p: int(p.name.split("_")[1]))
    while len(checkpoints) > keep_last_n:
        old = checkpoints.pop(0)
        import shutil
        shutil.rmtree(old)
        print(f"  🗑️  Deleted old checkpoint: {old.name}")


# ============================================================================
# Training Loop
# ============================================================================
def train(
    model_config: ModelConfig,
    train_config: TrainingConfig,
    shard_dir: str,
    checkpoint_dir: str = "checkpoints",
    resume_from: str = None,
    wandb_project: str = "cyberllm",
    wandb_run_name: str = None,
    device: str = "cuda",
    init_weights: str = None,
    val_dir: str = None,
    val_windows: int = 64,
):
    """Main training loop.

    init_weights: a plain state_dict (e.g. pretrained_1b.pt) to start from, with
        a fresh optimiser and schedule. Use resume_from to continue a run.
    val_dir: val shards from data/pipeline/a1_build_shards.py; next-token loss is
        measured before training, every eval_interval_steps and at the end, and
        written to <checkpoint_dir>/val_history.json.
    """
    print("╔════════════════════════════════════════════════════════════╗")
    print("║        CyberLLM — Pretraining                            ║")
    print("╚════════════════════════════════════════════════════════════╝")

    # ── Device setup ──
    if device == "cuda" and not torch.cuda.is_available():
        print("  ⚠️  CUDA not available, falling back to CPU")
        device = "cpu"
    elif device == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        print("  ⚠️  MPS not available, falling back to CPU")
        device = "cpu"

    print(f"\n  Device:     {device}")
    if device == "cuda":
        print(f"  GPU:        {torch.cuda.get_device_name()}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    use_amp = device == "cuda"  # AMP only on CUDA (not MPS)
    dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    # ── Model ──
    print(f"\n  Model: {model_config.name}")
    model = CyberLLM(model_config)
    if init_weights:
        state = torch.load(init_weights, map_location="cpu", weights_only=False, mmap=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state)
        print(f"  Initial weights: {init_weights}")
    model = model.to(device)
    model.enable_gradient_checkpointing()  # Save memory

    n_params = model.count_parameters()
    print(f"  Parameters: {n_params:,} ({model.get_num_params_str()})")
    print(f"  Grad checkpointing: enabled")

    # ── Optimizer ──
    # Separate weight decay: don't apply to norms and biases
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "norm" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": train_config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=train_config.learning_rate, betas=(train_config.adam_beta1, train_config.adam_beta2),
       eps=train_config.adam_epsilon, fused=(device == "cuda"))

    print(f"  Optimizer: AdamW (wd={train_config.weight_decay}, fused={device == 'cuda'})")
    print(f"  Decay params:    {sum(p.numel() for p in decay_params):,}")
    print(f"  No-decay params: {sum(p.numel() for p in no_decay_params):,}")

    # ── Data ──
    dataset = CyberLLMDataset(
        shard_dir=shard_dir,
        seq_len=train_config.sequence_length,
    )
    dataloader = create_dataloader(
        dataset,
        batch_size=train_config.micro_batch_size,
        num_workers=4 if device == "cuda" else 0,
    )

    print(f"\n  Data:")
    print(f"    Shards:        {len(dataset.shard_paths)}")
    print(f"    Total tokens:  {dataset.total_tokens:,}")
    print(f"    Seq length:    {train_config.sequence_length}")
    print(f"    Micro batch:   {train_config.micro_batch_size}")
    print(f"    Grad accum:    {train_config.gradient_accumulation_steps}")
    print(f"    Tokens/step:   {train_config.tokens_per_step:,}")

    total_steps = train_config.total_steps
    tokens_per_epoch = dataset.total_tokens
    epochs_needed = train_config.total_tokens / tokens_per_epoch
    print(f"    Total steps:   {total_steps:,}")
    print(f"    Total tokens:  {train_config.total_tokens:,}")
    print(f"    Epochs:        {epochs_needed:.1f}")

    # ── Resume ──
    start_step = 0
    start_epoch = 0
    if resume_from:
        start_step, start_epoch, _ = load_checkpoint(resume_from, model, optimizer, device)

    # The LR is otherwise only set after each optimiser step, so the first step
    # would run at the peak rate and skip warm-up.
    for param_group in optimizer.param_groups:
        param_group["lr"] = get_lr(start_step, train_config)

    # ── Validation ──
    valset, val_history = None, []
    val_path = Path(checkpoint_dir) / "val_history.json"

    def run_val(step):
        if valset is None:
            return
        t = time.time()
        res = evaluate(model, valset, device, batch_size=train_config.micro_batch_size,
                       amp_dtype=dtype if use_amp else None)
        res["step"] = step
        res["tokens_processed"] = step * train_config.tokens_per_step
        val_history.append(res)
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        val_path.write_text(json.dumps(val_history, indent=2) + "\n")
        parts = " | ".join(f"{k[4:]} {v:.4f}" for k, v in res.items()
                           if k.startswith("val/loss") and v is not None)
        print(f"  [val] step {step}: {parts} ({time.time() - t:.0f}s)")
        if use_wandb:
            wandb.log({k: v for k, v in res.items() if k.startswith("val/")}, step=step)

    if val_dir:
        valset = ValSet(val_dir, train_config.sequence_length, val_windows)
        print(f"  Val: {len(valset.windows)} windows of {train_config.sequence_length} from {val_dir}")

    # ── W&B ──
    use_wandb = False
    try:
        import wandb
        if wandb_run_name is None:
            wandb_run_name = f"{model_config.name}-{datetime.now().strftime('%Y%m%d-%H%M')}"
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config={
                "model": model_config.__dict__,
                "training": train_config.__dict__,
                "total_params": n_params,
                "device": device,
                "data_tokens": dataset.total_tokens,
            },
            resume="allow" if resume_from else None,
        )
        use_wandb = True
        print(f"\n  W&B: logging to {wandb_project}/{wandb_run_name}")
    except Exception as e:
        print(f"\n  W&B: disabled ({e})")

    # ── Signal handler for spot instance preemption ──
    preempted = [False]

    def handle_signal(signum, frame):
        print(f"\n  ⚠️  Signal {signum} received — saving emergency checkpoint...")
        preempted[0] = True

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    # ── Training Loop ──
    print(f"\n{'━'*60}")
    print(f"  Starting training from step {start_step}")
    print(f"{'━'*60}\n")

    run_val(start_step)
    model.train()
    # Training loop

    global_step = start_step
    epoch = start_epoch
    running_loss = 0.0
    tokens_processed = global_step * train_config.tokens_per_step
    train_start = time.time()
    step_start = time.time()
    best_loss = float("inf")

    while global_step < total_steps and not preempted[0]:
        dataset.set_epoch(epoch)
        micro_step = 0

        for batch in dataloader:
            if global_step >= total_steps or preempted[0]:
                break

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            # Forward pass with mixed precision
            if use_amp:
                with torch.amp.autocast('cuda', dtype=dtype):
                    _, loss = model(input_ids, labels=labels)
                    loss = loss / train_config.gradient_accumulation_steps
                loss.backward()
            else:
                _, loss = model(input_ids, labels=labels)
                loss = loss / train_config.gradient_accumulation_steps
                loss.backward()

            running_loss += loss.item()
            micro_step += 1

            # Gradient accumulation step
            if micro_step % train_config.gradient_accumulation_steps == 0:
                # Gradient clipping
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), train_config.max_grad_norm
                )
                optimizer.step()

                optimizer.zero_grad(set_to_none=True)

                # Update LR
                lr = get_lr(global_step, train_config)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr

                global_step += 1
                tokens_processed += train_config.tokens_per_step
                accumulated_loss = running_loss
                running_loss = 0.0

                # ── Logging ──
                if global_step % train_config.log_interval_steps == 0:
                    elapsed = time.time() - step_start
                    tok_per_sec = (train_config.tokens_per_step * train_config.log_interval_steps) / max(elapsed, 0.001)
                    total_elapsed = time.time() - train_start
                    eta_seconds = (total_steps - global_step) / max(global_step - start_step, 1) * total_elapsed
                    eta_hours = eta_seconds / 3600

                    print(
                        f"  step {global_step:>6}/{total_steps} | "
                        f"loss {accumulated_loss:.4f} | "
                        f"lr {lr:.2e} | "
                        f"grad {grad_norm:.2f} | "
                        f"tok/s {tok_per_sec:,.0f} | "
                        f"tokens {tokens_processed:,} | "
                        f"ETA {eta_hours:.1f}h"
                    )

                    if use_wandb:
                        wandb.log({
                            "train/loss": accumulated_loss,
                            "train/perplexity": math.exp(min(accumulated_loss, 20)),
                            "train/lr": lr,
                            "train/grad_norm": grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm,
                            "train/tokens_processed": tokens_processed,
                            "train/tokens_per_sec": tok_per_sec,
                            "train/epoch": epoch + (micro_step * train_config.micro_batch_size * train_config.sequence_length) / tokens_per_epoch,
                        }, step=global_step)

                    step_start = time.time()

                if global_step % train_config.eval_interval_steps == 0:
                    run_val(global_step)

                # ── Checkpointing ──
                if global_step % train_config.save_interval_steps == 0:
                    save_checkpoint(
                        model, optimizer, global_step, epoch, accumulated_loss,
                        {"model": model_config.__dict__, "training": train_config.__dict__},
                        checkpoint_dir,
                    )
                    cleanup_old_checkpoints(checkpoint_dir, train_config.keep_last_n_checkpoints)

                    if accumulated_loss < best_loss:
                        best_loss = accumulated_loss
                        save_checkpoint(
                            model, optimizer, global_step, epoch, accumulated_loss,
                            {"model": model_config.__dict__, "training": train_config.__dict__},
                            str(Path(checkpoint_dir) / "best"),
                        )
                        cleanup_old_checkpoints(str(Path(checkpoint_dir) / "best"), 1)

        epoch += 1
        print(f"\n  📚 Epoch {epoch} complete (tokens so far: {tokens_processed:,})\n")

    if not val_history or val_history[-1]["step"] != global_step:
        run_val(global_step)

    # ── Final save ──
    print(f"\n{'━'*60}")
    if preempted[0]:
        print(f"  ⚠️  Training interrupted — saving emergency checkpoint")
    else:
        print(f"  ✅ Training complete!")

    save_checkpoint(
        model, optimizer, global_step, epoch, running_loss,
        {"model": model_config.__dict__, "training": train_config.__dict__},
        checkpoint_dir,
    )

    total_time = time.time() - train_start
    print(f"\n  Total steps:  {global_step:,}")
    print(f"  Total tokens: {tokens_processed:,}")
    print(f"  Total time:   {total_time / 3600:.1f} hours")
    print(f"  Best loss:    {best_loss:.4f}")
    print(f"  Checkpoints:  {checkpoint_dir}")

    if use_wandb:
        wandb.finish()

    # Save final model weights separately (for easy loading)
    final_path = Path(checkpoint_dir) / "final_model"
    final_path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), final_path / "model.pt")
    model_config.to_yaml(str(final_path / "config.yaml"))
    print(f"  Final model:  {final_path}")

    return model


# ============================================================================
# Local Test Mode
# ============================================================================
def test_local(model_config=None):
    """Quick local test — few steps on synthetic data, verify the pipeline works.

    Pass a real config (e.g. configs/model_1b.yaml) to smoke-test that model.
    """
    print("╔════════════════════════════════════════════════════════════╗")
    print("║        CyberLLM — Local Training Test                    ║")
    print("╚════════════════════════════════════════════════════════════╝")

    device = "cpu"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    print(f"\n  Device: {device}")

    # Model config: provided (e.g. 1B) or fall back to tiny
    if model_config is None:
        model_config = ModelConfig.tiny()
    train_config = TrainingConfig()
    train_config.learning_rate = 1e-3
    train_config.warmup_steps = 5
    train_config.micro_batch_size = 1              # batch 1 keeps big models within VRAM
    train_config.gradient_accumulation_steps = 1
    train_config.sequence_length = 128
    train_config.log_interval_steps = 5
    train_config.save_interval_steps = 100         # > 30 steps: skip heavy mid-run saves

    # Check for real shards
    shard_dir = PROJECT_ROOT / "data" / "processed" / "shards"
    if not shard_dir.exists() or not list(shard_dir.glob("shard_*.npy")):
        # Create synthetic test data
        print("  No shards found — creating synthetic test data...")
        test_shard_dir = PROJECT_ROOT / "data" / "processed" / "test_shards"
        test_shard_dir.mkdir(parents=True, exist_ok=True)

        # Repeating pattern (period 100) so next-token loss actually drops
        cycle = np.arange(0, 100, dtype=np.uint16)
        tokens = np.tile(cycle, 1300)  # 130,000 tokens
        np.save(test_shard_dir / "shard_0000.npy", tokens)

        metadata = {"total_tokens": len(tokens), "vocab_size": model_config.vocab_size,
                     "num_shards": 1, "seq_len": 128, "tokens_by_category": {"test": len(tokens)}}
        with open(test_shard_dir / "metadata.json", "w") as f:
            json.dump(metadata, f)

        shard_dir = test_shard_dir

    # Override total tokens for quick test
    train_config.total_tokens = train_config.tokens_per_step * 30  # 30 steps

    print(f"  Model: {model_config.name} ({model_config.estimate_params()['total_millions']:.1f}M)")
    print(f"  Steps: {train_config.total_steps}")
    print(f"  Shard dir: {shard_dir}")

    checkpoint_dir = str(PROJECT_ROOT / "checkpoints" / "test")

    model = train(
        model_config=model_config,
        train_config=train_config,
        shard_dir=str(shard_dir),
        checkpoint_dir=checkpoint_dir,
        wandb_project=None,  # Disable W&B for test
        device=device,
    )

    print(f"\n  🎉 Local test passed! Training pipeline works end-to-end.")
    print(f"  Ready for cloud training on RunPod.")


# ============================================================================
# CLI
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="CyberLLM Pretraining")
    parser.add_argument("--config", type=str, help="Path to model YAML config")
    parser.add_argument("--test-local", action="store_true", help="Quick local test")
    parser.add_argument("--resume", type=str, help="Resume from checkpoint directory")
    parser.add_argument("--shard-dir", type=str, default="data/processed/shards",
                       help="Path to tokenized shards")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                       help="Checkpoint save directory")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--wandb-project", type=str, default="cyberllm")
    parser.add_argument("--wandb-name", type=str, default=None)
    # Override training params
    parser.add_argument("--total-tokens", type=int, default=None,
                       help="Override total training tokens")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Override micro batch size")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient accumulation")
    parser.add_argument("--init-weights", type=str, default=None,
                       help="Start from this state_dict with a fresh optimiser (continued pretraining)")
    parser.add_argument("--val-shard-dir", type=str, default=None,
                       help="Val shards (a1_build_shards.py layout) for next-token val loss")
    parser.add_argument("--val-windows", type=int, default=64, help="Val windows per evaluation")

    args = parser.parse_args()

    if args.test_local:
        cfg = ModelConfig.from_yaml(args.config) if args.config else None
        test_local(cfg)
        return

    if not args.config:
        parser.print_help()
        print("\n  Examples:")
        print("    python training/pretrain.py --test-local")
        print("    python training/pretrain.py --config configs/model_125m.yaml")
        return

    # Load configs
    model_config = ModelConfig.from_yaml(args.config)
    train_config = TrainingConfig.from_yaml(args.config)

    # Apply overrides
    if args.total_tokens:
        train_config.total_tokens = args.total_tokens
    if args.lr:
        train_config.learning_rate = args.lr
    if args.batch_size:
        train_config.micro_batch_size = args.batch_size
    if args.grad_accum:
        train_config.gradient_accumulation_steps = args.grad_accum

    # Auto device
    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    train(
        model_config=model_config,
        train_config=train_config,
        shard_dir=args.shard_dir,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_name,
        device=device,
        init_weights=args.init_weights,
        val_dir=args.val_shard_dir,
        val_windows=args.val_windows,
    )


if __name__ == "__main__":
    main()
