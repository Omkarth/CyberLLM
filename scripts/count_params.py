#!/usr/bin/env python3
"""
CyberLLM — Parameter Count & Architecture Verification
Builds a minimal forward-pass model to verify parameter counts match config.

Usage:
    python scripts/count_params.py                      # All configs
    python scripts/count_params.py --config configs/model_125m.yaml
    python scripts/count_params.py --test               # Run forward pass test
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from model.config import ModelConfig


# ============================================================================
# Minimal model implementation (just enough to verify param counts + forward)
# This is a SKELETON — the full implementation comes in Phase 3
# ============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class GQAttention(nn.Module):
    """Grouped-Query Attention (skeleton for param counting)."""
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        
        self.wq = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        
        # Repeat KV heads to match query heads (GQA)
        n_rep = self.n_heads // self.n_kv_heads
        if n_rep > 1:
            k = k.repeat_interleave(n_rep, dim=1)
            v = v.repeat_interleave(n_rep, dim=1)
        
        # Scaled dot-product attention with causal mask
        attn = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )
        
        out = attn.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.w3 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = GQAttention(config)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn = SwiGLU(config)

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class CyberLLM(nn.Module):
    """Skeleton CyberLLM for architecture verification."""
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Tie weights
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        
        # Initialize
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
    
    def forward(self, input_ids):
        x = self.token_embedding(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits


# ============================================================================
# Verification Functions
# ============================================================================

def verify_params(config: ModelConfig):
    """Build model and verify parameter count against config estimate."""
    print(f"\n{'━'*65}")
    print(f"  Model: {config.name}")
    print(f"  Arch:  {config.num_layers}L / {config.hidden_size}H / "
          f"{config.num_attention_heads}A / {config.num_kv_heads}KV / "
          f"FFN={config.intermediate_size}")
    print(f"  Context: {config.max_position_embeddings} tokens")
    print(f"  Vocab: {config.vocab_size:,}")
    print(f"  Tied embeddings: {config.tie_word_embeddings}")
    print(f"{'━'*65}")
    
    # Build model
    model = CyberLLM(config)
    
    # Count actual params
    actual_total = sum(p.numel() for p in model.parameters())
    actual_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Get estimated params
    estimated = config.estimate_params()
    
    # Detailed breakdown
    print(f"\n  {'Component':<30} {'Estimated':>14} {'Actual':>14}")
    print(f"  {'─'*58}")
    
    # Count by component
    emb_actual = sum(p.numel() for p in model.token_embedding.parameters())
    print(f"  {'Embedding':<30} {estimated['embedding']:>14,} {emb_actual:>14,}")
    
    for i, layer in enumerate(model.layers):
        if i == 0:  # Print first layer detail
            attn_actual = sum(p.numel() for p in layer.attention.parameters())
            ffn_actual = sum(p.numel() for p in layer.ffn.parameters())
            norm_actual = sum(p.numel() for p in layer.attention_norm.parameters()) + \
                         sum(p.numel() for p in layer.ffn_norm.parameters())
            layer_actual = attn_actual + ffn_actual + norm_actual
            
            print(f"  {'  └ Attention (layer 0)':<30} {estimated['attention_per_layer']:>14,} {attn_actual:>14,}")
            print(f"  {'  └ FFN SwiGLU (layer 0)':<30} {estimated['ffn_per_layer']:>14,} {ffn_actual:>14,}")
            print(f"  {'  └ Norms (layer 0)':<30} {estimated['norm_per_layer']:>14,} {norm_actual:>14,}")
            print(f"  {'  └ Layer 0 total':<30} {estimated['per_layer_total']:>14,} {layer_actual:>14,}")
    
    all_layers_actual = sum(p.numel() for layer in model.layers for p in layer.parameters())
    print(f"  {'All layers (×' + str(config.num_layers) + ')':<30} {estimated['all_layers']:>14,} {all_layers_actual:>14,}")
    
    norm_actual = sum(p.numel() for p in model.norm.parameters())
    print(f"  {'Final RMSNorm':<30} {estimated['final_norm']:>14,} {norm_actual:>14,}")
    
    if not config.tie_word_embeddings:
        head_actual = sum(p.numel() for p in model.lm_head.parameters())
        print(f"  {'LM Head':<30} {estimated['lm_head']:>14,} {head_actual:>14,}")
    else:
        print(f"  {'LM Head (tied)':<30} {'0':>14} {'0 (shared)':>14}")
    
    print(f"  {'─'*58}")
    print(f"  {'TOTAL':<30} {estimated['total']:>14,} {actual_total:>14,}")
    
    # Check match
    match = abs(estimated['total'] - actual_total) < 100  # Allow tiny rounding
    status = "✅ MATCH" if match else "❌ MISMATCH"
    print(f"\n  {status}  Estimated: {estimated['total_millions']:.1f}M  |  Actual: {actual_total/1e6:.1f}M")
    
    # Memory estimates
    mem = config.estimate_memory()
    print(f"\n  Memory Requirements:")
    print(f"    Training (BF16 + AdamW + activations): ~{mem['training_with_activations_gb']:.1f} GB")
    print(f"    Inference (BF16):                      ~{mem['inference_bf16_gb']:.2f} GB")
    print(f"    Inference (4-bit quantized):            ~{mem['inference_4bit_gb']:.2f} GB")
    print(f"    KV cache (4K context):                 ~{mem['kv_cache_4k_context_mb']:.1f} MB")
    
    # M4 Air feasibility
    print(f"\n  M4 MacBook Air Feasibility:")
    if mem['inference_4bit_gb'] < 12:
        print(f"    ✅ Inference: fits comfortably in 16 GB unified memory")
    else:
        print(f"    ⚠️  Inference: tight fit, may need 24 GB model")
    
    if mem['training_with_activations_gb'] < 14:
        print(f"    ⚠️  Local training: possible but will be very slow + thermal throttle")
    else:
        print(f"    ❌ Local training: won't fit. Use cloud GPU.")
    
    return model, match


def test_forward_pass(config: ModelConfig, device: str = "cpu"):
    """Run a forward pass and verify shapes."""
    print(f"\n{'━'*65}")
    print(f"  Forward Pass Test — {config.name} on {device}")
    print(f"{'━'*65}")
    
    model = CyberLLM(config)
    
    if device == "mps":
        try:
            model = model.to("mps")
        except Exception as e:
            print(f"  ⚠️  MPS failed ({e}), falling back to CPU")
            device = "cpu"
    
    model.eval()
    
    batch_size = 2
    seq_len = min(128, config.max_position_embeddings)  # Short for testing
    
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    if device == "mps":
        input_ids = input_ids.to("mps")
    
    print(f"  Input shape:  ({batch_size}, {seq_len})")
    
    with torch.no_grad():
        logits = model(input_ids)
    
    expected_shape = (batch_size, seq_len, config.vocab_size)
    actual_shape = tuple(logits.shape)
    
    shape_ok = actual_shape == expected_shape
    nan_ok = not torch.isnan(logits).any().item()
    inf_ok = not torch.isinf(logits).any().item()
    
    print(f"  Output shape: {actual_shape}  (expected: {expected_shape})  {'✅' if shape_ok else '❌'}")
    print(f"  No NaN:       {'✅' if nan_ok else '❌'}")
    print(f"  No Inf:       {'✅' if inf_ok else '❌'}")
    
    # Check logit statistics
    logits_cpu = logits.float().cpu()
    print(f"  Logit mean:   {logits_cpu.mean().item():.4f}")
    print(f"  Logit std:    {logits_cpu.std().item():.4f}")
    
    # Quick loss check
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    loss = F.cross_entropy(logits_cpu.view(-1, config.vocab_size), targets.view(-1))
    expected_loss = -torch.log(torch.tensor(1.0 / config.vocab_size))  # Random baseline
    print(f"  Loss:         {loss.item():.4f}  (random baseline: {expected_loss.item():.4f})")
    
    loss_ok = abs(loss.item() - expected_loss.item()) < 1.0  # Should be near random
    print(f"  Loss near random baseline: {'✅' if loss_ok else '⚠️  (may be OK, check weights)'}")
    
    all_ok = shape_ok and nan_ok and inf_ok
    print(f"\n  {'✅ Forward pass PASSED' if all_ok else '❌ Forward pass FAILED'}")
    
    return all_ok


def main():
    parser = argparse.ArgumentParser(description="CyberLLM Architecture Verification")
    parser.add_argument("--config", type=str, help="Path to YAML config file")
    parser.add_argument("--test", action="store_true", help="Run forward pass test")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps"],
                       help="Device for forward pass test")
    args = parser.parse_args()
    
    print("╔════════════════════════════════════════════════════════════════╗")
    print("║          CyberLLM — Architecture Verification                ║")
    print("╚════════════════════════════════════════════════════════════════╝")
    
    if args.config:
        configs = [ModelConfig.from_yaml(args.config)]
    else:
        configs = [ModelConfig.tiny(), ModelConfig.small_125m(), ModelConfig.medium_350m()]
    
    all_match = True
    for config in configs:
        _, match = verify_params(config)
        all_match = all_match and match
    
    if args.test:
        print(f"\n\n{'='*65}")
        print("  Running Forward Pass Tests")
        print(f"{'='*65}")
        
        # Always test tiny on CPU (fast)
        tiny = ModelConfig.tiny()
        test_forward_pass(tiny, "cpu")
        
        # Test requested config on requested device
        if args.config:
            test_config = ModelConfig.from_yaml(args.config)
        else:
            test_config = ModelConfig.small_125m()
        
        test_forward_pass(test_config, args.device)
    
    print(f"\n{'='*65}")
    if all_match:
        print("  ✅ All parameter counts verified!")
    else:
        print("  ❌ Some parameter counts don't match. Check config.")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
