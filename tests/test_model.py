#!/usr/bin/env python3
"""
CyberLLM — Phase 3: Transformer Test Suite

Runs all verification tests for the model implementation:
  1. Module unit tests (RMSNorm, RoPE, GQA, SwiGLU)
  2. Full model forward pass
  3. Loss computation & backward pass
  4. Gradient flow check
  5. Overfitting test (memorize 10 samples)
  6. Generation test (with KV cache)
  7. MPS (Metal) device test (if available)

Usage:
    python tests/test_model.py              # Run all tests
    python tests/test_model.py --quick      # Skip overfitting test (faster)
    python tests/test_model.py --device mps # Test on Apple Metal GPU
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.config import ModelConfig
from model.layers import (
    RMSNorm,
    GQAttention,
    SwiGLU,
    TransformerBlock,
    KVCache,
    precompute_rope_freqs,
    apply_rotary_emb,
)
from model.transformer import CyberLLM


def header(text):
    print(f"\n{'━'*60}")
    print(f"  {text}")
    print(f"{'━'*60}")


def test_pass(name, detail=""):
    msg = f"  ✅ {name}"
    if detail:
        msg += f"  →  {detail}"
    print(msg)
    return True


def test_fail(name, detail=""):
    msg = f"  ❌ {name}"
    if detail:
        msg += f"  →  {detail}"
    print(msg)
    return False


# ============================================================================
# Test 1: RMSNorm
# ============================================================================
def test_rmsnorm():
    header("Test 1: RMSNorm")
    results = []

    dim = 64
    norm = RMSNorm(dim, eps=1e-5)

    # Shape test
    x = torch.randn(2, 16, dim)
    out = norm(x)
    results.append(
        test_pass("Shape preserved", f"{x.shape} → {out.shape}")
        if out.shape == x.shape
        else test_fail("Shape preserved", f"Expected {x.shape}, got {out.shape}")
    )

    # No NaN
    results.append(
        test_pass("No NaN in output")
        if not torch.isnan(out).any()
        else test_fail("No NaN in output")
    )

    # Output should have unit RMS (approximately)
    rms = out.float().pow(2).mean(-1).sqrt()
    mean_rms = rms.mean().item()
    results.append(
        test_pass("RMS ≈ 1.0", f"mean RMS = {mean_rms:.3f}")
        if abs(mean_rms - 1.0) < 0.5
        else test_fail("RMS ≈ 1.0", f"mean RMS = {mean_rms:.3f}")
    )

    # Gradient flows
    x.requires_grad_(True)
    out = norm(x)
    out.sum().backward()
    results.append(
        test_pass("Gradient flows through")
        if x.grad is not None and not torch.isnan(x.grad).any()
        else test_fail("Gradient flows through")
    )

    return all(results)


# ============================================================================
# Test 2: RoPE
# ============================================================================
def test_rope():
    header("Test 2: Rotary Position Embeddings (RoPE)")
    results = []

    head_dim = 64
    max_len = 128
    freqs = precompute_rope_freqs(head_dim, max_len)

    results.append(
        test_pass("Freq shape", f"{freqs.shape}")
        if freqs.shape == (max_len, head_dim // 2)
        else test_fail("Freq shape", f"Expected ({max_len}, {head_dim // 2}), got {freqs.shape}")
    )

    # Apply to dummy Q and K
    B, T, n_heads, n_kv = 2, 32, 8, 4
    q = torch.randn(B, T, n_heads, head_dim)
    k = torch.randn(B, T, n_kv, head_dim)
    freq_slice = freqs[:T]

    q_rot, k_rot = apply_rotary_emb(q, k, freq_slice)

    results.append(
        test_pass("Q shape preserved", f"{q_rot.shape}")
        if q_rot.shape == q.shape
        else test_fail("Q shape", f"Expected {q.shape}, got {q_rot.shape}")
    )
    results.append(
        test_pass("K shape preserved", f"{k_rot.shape}")
        if k_rot.shape == k.shape
        else test_fail("K shape", f"Expected {k.shape}, got {k_rot.shape}")
    )

    # RoPE should change values
    results.append(
        test_pass("RoPE modifies Q values")
        if not torch.allclose(q, q_rot, atol=1e-5)
        else test_fail("RoPE modifies Q values", "Q unchanged — rotation not applied")
    )

    # Position 0 should be identity (freq = 0)
    # Actually freq[0] = theta^0 * 0 = 0 so cos=1, sin=0 → identity
    q0 = torch.randn(B, 1, n_heads, head_dim)
    k0 = torch.randn(B, 1, n_kv, head_dim)
    freq0 = freqs[:1]
    q0_rot, _ = apply_rotary_emb(q0, k0, freq0)
    results.append(
        test_pass("Position 0 ≈ identity", f"max diff = {(q0 - q0_rot).abs().max().item():.6f}")
        if torch.allclose(q0, q0_rot, atol=1e-5)
        else test_fail("Position 0 ≈ identity", f"max diff = {(q0 - q0_rot).abs().max().item():.6f}")
    )

    return all(results)


# ============================================================================
# Test 3: GQAttention
# ============================================================================
def test_gqa():
    header("Test 3: Grouped-Query Attention (GQA)")
    results = []

    config = ModelConfig.tiny()
    attn = GQAttention(config)
    freqs = precompute_rope_freqs(config.head_dim, config.max_position_embeddings)

    B, T = 2, 32
    x = torch.randn(B, T, config.hidden_size)
    freq_slice = freqs[:T]

    out = attn(x, freq_slice)

    results.append(
        test_pass("Output shape", f"{out.shape}")
        if out.shape == (B, T, config.hidden_size)
        else test_fail("Output shape", f"Expected ({B}, {T}, {config.hidden_size}), got {out.shape}")
    )

    results.append(
        test_pass("No NaN")
        if not torch.isnan(out).any()
        else test_fail("No NaN")
    )

    # GQA ratio check
    ratio = config.num_attention_heads // config.num_kv_heads
    results.append(
        test_pass("GQA ratio", f"{config.num_attention_heads}Q / {config.num_kv_heads}KV = {ratio} queries per KV head")
    )

    # Param count
    n_params = sum(p.numel() for p in attn.parameters())
    results.append(test_pass("Param count", f"{n_params:,}"))

    return all(results)


# ============================================================================
# Test 4: SwiGLU
# ============================================================================
def test_swiglu():
    header("Test 4: SwiGLU Feed-Forward")
    results = []

    config = ModelConfig.tiny()
    ffn = SwiGLU(config)

    B, T = 2, 32
    x = torch.randn(B, T, config.hidden_size)
    out = ffn(x)

    results.append(
        test_pass("Output shape", f"{out.shape}")
        if out.shape == x.shape
        else test_fail("Output shape")
    )

    # Should have 3 weight matrices
    n_linear = sum(1 for m in ffn.modules() if isinstance(m, torch.nn.Linear))
    results.append(
        test_pass("3 linear layers (gate, up, down)", f"found {n_linear}")
        if n_linear == 3
        else test_fail("3 linear layers", f"found {n_linear}")
    )

    return all(results)


# ============================================================================
# Test 5: Full Model Forward + Backward
# ============================================================================
def test_full_model(device: str = "cpu"):
    header(f"Test 5: Full Model Forward + Backward ({device})")
    results = []

    config = ModelConfig.tiny()
    model = CyberLLM(config)

    if device == "mps":
        try:
            model = model.to("mps")
        except Exception as e:
            print(f"  ⚠️  MPS failed: {e}, falling back to CPU")
            device = "cpu"

    print(f"  {model}")

    B, T = 2, 64
    input_ids = torch.randint(0, config.vocab_size, (B, T))
    labels = torch.randint(0, config.vocab_size, (B, T))

    if device == "mps":
        input_ids = input_ids.to("mps")
        labels = labels.to("mps")

    # Forward
    logits, loss = model(input_ids, labels=labels)

    results.append(
        test_pass("Logits shape", f"{logits.shape}")
        if logits.shape == (B, T, config.vocab_size)
        else test_fail("Logits shape", f"Expected ({B}, {T}, {config.vocab_size}), got {logits.shape}")
    )

    results.append(
        test_pass("Loss computed", f"{loss.item():.4f}")
        if loss is not None and not torch.isnan(loss)
        else test_fail("Loss computed")
    )

    # Loss should be near -ln(1/vocab_size) for random weights
    expected = -torch.log(torch.tensor(1.0 / config.vocab_size)).item()
    results.append(
        test_pass("Loss near random baseline", f"{loss.item():.2f} ≈ {expected:.2f}")
        if abs(loss.item() - expected) < 1.5
        else test_fail("Loss near random baseline", f"{loss.item():.2f} vs {expected:.2f}")
    )

    # Backward
    loss.backward()
    has_grads = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    results.append(
        test_pass("All gradients computed")
        if has_grads
        else test_fail("All gradients computed")
    )

    # No NaN gradients
    nan_grads = any(torch.isnan(p.grad).any() for p in model.parameters() if p.grad is not None)
    results.append(
        test_pass("No NaN gradients")
        if not nan_grads
        else test_fail("No NaN gradients")
    )

    # Gradient norm
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
    results.append(
        test_pass("Gradient norm", f"{total_norm:.4f}")
        if total_norm > 0 and not torch.isnan(total_norm)
        else test_fail("Gradient norm")
    )

    # Parameter count
    n_params = model.count_parameters()
    results.append(test_pass("Parameter count", f"{n_params:,} ({model.get_num_params_str()})"))

    return all(results)


# ============================================================================
# Test 6: Overfitting Test
# ============================================================================
def test_overfit(device: str = "cpu"):
    header(f"Test 6: Overfitting 10 Samples ({device})")
    results = []

    config = ModelConfig.tiny()
    model = CyberLLM(config)
    if device == "mps":
        try:
            model = model.to("mps")
        except Exception:
            device = "cpu"

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Create 10 fixed training samples
    B, T = 10, 64
    input_ids = torch.randint(0, config.vocab_size, (B, T))
    if device == "mps":
        input_ids = input_ids.to("mps")

    print(f"  Training on {B} samples for 100 steps...")
    initial_loss = None
    final_loss = None

    for step in range(100):
        logits, loss = model(input_ids, labels=input_ids)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step == 0:
            initial_loss = loss.item()
        if step == 99:
            final_loss = loss.item()

        if step % 20 == 0:
            print(f"    Step {step:>3}: loss = {loss.item():.4f}")

    results.append(
        test_pass("Loss decreased", f"{initial_loss:.2f} → {final_loss:.2f}")
        if final_loss < initial_loss * 0.5
        else test_fail("Loss decreased", f"{initial_loss:.2f} → {final_loss:.2f}")
    )

    results.append(
        test_pass("Loss below 4.0", f"final = {final_loss:.4f}")
        if final_loss < 4.0
        else test_fail("Loss below 4.0", f"final = {final_loss:.4f} (model may need more steps)")
    )

    return all(results)


# ============================================================================
# Test 7: Generation with KV Cache
# ============================================================================
def test_generation(device: str = "cpu"):
    header(f"Test 7: Generation with KV Cache ({device})")
    results = []

    config = ModelConfig.tiny()
    model = CyberLLM(config)
    if device == "mps":
        try:
            model = model.to("mps")
        except Exception:
            device = "cpu"

    model.eval()

    # Generate from a prompt
    prompt = torch.randint(0, config.vocab_size, (1, 16))
    if device == "mps":
        prompt = prompt.to("mps")

    max_new = 32

    start = time.time()
    generated = model.generate(
        prompt,
        max_new_tokens=max_new,
        temperature=0.8,
        top_k=50,
        use_cache=True,
    )
    elapsed = time.time() - start

    results.append(
        test_pass("Generation shape", f"prompt={prompt.shape[1]} + generated → {generated.shape[1]} tokens")
        if generated.shape[1] > prompt.shape[1]
        else test_fail("Generation shape", "No tokens generated")
    )

    tokens_generated = generated.shape[1] - prompt.shape[1]
    tok_per_sec = tokens_generated / max(elapsed, 0.001)
    results.append(
        test_pass("Speed", f"{tok_per_sec:.0f} tok/s ({elapsed:.2f}s for {tokens_generated} tokens)")
    )

    # Generate without cache for comparison
    start2 = time.time()
    generated_no_cache = model.generate(
        prompt,
        max_new_tokens=max_new,
        temperature=0.0,  # Greedy
        use_cache=False,
    )
    elapsed2 = time.time() - start2

    results.append(
        test_pass("No-cache generation works", f"{elapsed2:.2f}s")
        if generated_no_cache.shape[1] > prompt.shape[1]
        else test_fail("No-cache generation")
    )

    # Greedy should be deterministic
    gen2 = model.generate(prompt, max_new_tokens=max_new, temperature=0.0, use_cache=True)
    if device == "mps":
        gen_no_cache_cpu = generated_no_cache.cpu()
        gen2_cpu = gen2.cpu()
    else:
        gen_no_cache_cpu = generated_no_cache
        gen2_cpu = gen2

    results.append(
        test_pass("Greedy is deterministic")
        if torch.equal(gen_no_cache_cpu, gen2_cpu)
        else test_fail("Greedy is deterministic", "Two greedy runs differ (may be OK on MPS)")
    )

    return all(results)


# ============================================================================
# Test 8: 125M Config Verification
# ============================================================================
def test_125m_config():
    header("Test 8: 125M Model Config Verification")
    results = []

    config = ModelConfig.small_125m()
    model = CyberLLM(config)

    n_params = model.count_parameters()
    results.append(test_pass("Parameter count", f"{n_params:,} ({model.get_num_params_str()})"))

    # Should be in 90M-140M range
    results.append(
        test_pass("In 125M range", f"{n_params / 1e6:.1f}M")
        if 80e6 < n_params < 140e6
        else test_fail("In 125M range", f"{n_params / 1e6:.1f}M is outside 80-140M range")
    )

    # Memory estimate
    mem = model.estimate_memory_mb()
    results.append(
        test_pass("Memory estimates",
                  f"train={mem['training_est_mb']:.0f}MB, "
                  f"fp16={mem['inference_fp16_mb']:.0f}MB, "
                  f"4bit={mem['inference_4bit_mb']:.0f}MB")
    )

    # Quick forward pass (small batch, short seq)
    x = torch.randint(0, config.vocab_size, (1, 32))
    logits, _ = model(x)
    results.append(
        test_pass("Forward pass works", f"output shape {logits.shape}")
        if logits.shape == (1, 32, config.vocab_size)
        else test_fail("Forward pass", f"Got {logits.shape}")
    )

    return all(results)


# ============================================================================
# Test 9: Gradient Checkpointing
# ============================================================================
def test_gradient_checkpointing():
    header("Test 9: Gradient Checkpointing")
    results = []

    config = ModelConfig.tiny()
    model = CyberLLM(config)

    x = torch.randint(0, config.vocab_size, (2, 64))

    # Without checkpointing
    model.disable_gradient_checkpointing()
    _, loss1 = model(x, labels=x)
    loss1.backward()
    grad_no_ckpt = model.layers[0].attention.wq.weight.grad.clone()
    model.zero_grad()

    # With checkpointing
    model.enable_gradient_checkpointing()
    _, loss2 = model(x, labels=x)
    loss2.backward()
    grad_ckpt = model.layers[0].attention.wq.weight.grad.clone()

    results.append(
        test_pass("Losses match", f"{loss1.item():.4f} == {loss2.item():.4f}")
        if torch.allclose(loss1, loss2)
        else test_fail("Losses match")
    )

    results.append(
        test_pass("Gradients match (within tolerance)")
        if torch.allclose(grad_no_ckpt, grad_ckpt, atol=1e-5)
        else test_fail("Gradients match", f"max diff = {(grad_no_ckpt - grad_ckpt).abs().max().item():.6f}")
    )

    return all(results)


# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="CyberLLM Phase 3 Tests")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps"])
    parser.add_argument("--quick", action="store_true", help="Skip slow tests")
    args = parser.parse_args()

    print("╔════════════════════════════════════════════════════════════╗")
    print("║        CyberLLM — Phase 3: Transformer Tests             ║")
    print("╚════════════════════════════════════════════════════════════╝")

    all_results = []

    # CPU tests (always run)
    all_results.append(("RMSNorm", test_rmsnorm()))
    all_results.append(("RoPE", test_rope()))
    all_results.append(("GQA", test_gqa()))
    all_results.append(("SwiGLU", test_swiglu()))
    all_results.append(("Full Model", test_full_model(args.device)))

    if not args.quick:
        all_results.append(("Overfitting", test_overfit(args.device)))

    all_results.append(("Generation", test_generation(args.device)))
    all_results.append(("125M Config", test_125m_config()))
    all_results.append(("Grad Checkpointing", test_gradient_checkpointing()))

    # Summary
    print(f"\n{'═'*60}")
    print(f"  RESULTS SUMMARY")
    print(f"{'═'*60}")

    passed = sum(1 for _, ok in all_results if ok)
    total = len(all_results)

    for name, ok in all_results:
        status = "✅" if ok else "❌"
        print(f"  {status} {name}")

    print(f"\n  {passed}/{total} test groups passed")

    if passed == total:
        print(f"\n  🎉 All tests passed! Phase 3 complete.")
        print(f"  Your transformer is ready for pretraining.")
        print(f"\n  Next: Phase 4 — Pretraining")
        print(f"    python training/pretrain.py  (on cloud GPU)")
    else:
        print(f"\n  ⚠️  {total - passed} test(s) failed. Fix before proceeding.")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
