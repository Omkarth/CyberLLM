"""
CyberLLM — Core Transformer Layers

Production implementation of LLaMA-3 style components:
  - RMSNorm (pre-normalization)
  - Rotary Position Embeddings (RoPE)
  - Grouped-Query Attention (GQA) with KV cache
  - SwiGLU Feed-Forward Network
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# RMSNorm — Root Mean Square Layer Normalization
# ============================================================================
class RMSNorm(nn.Module):
    """
    RMSNorm (Root Mean Square Normalization).
    Simpler and faster than LayerNorm — no mean subtraction, no bias.
    Used in LLaMA, Mistral, Gemma.
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # Compute in float32 for numerical stability
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


# ============================================================================
# Rotary Position Embeddings (RoPE)
# ============================================================================
def precompute_rope_freqs(
    dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Precompute the complex-valued frequency tensor for RoPE.

    Args:
        dim: Dimension of each attention head (head_dim)
        max_seq_len: Maximum sequence length to precompute
        theta: Base frequency (10000.0 is standard)
        device: Target device

    Returns:
        Complex tensor of shape (max_seq_len, dim // 2)
    """
    # Frequency for each dimension pair: theta^(-2i/d) for i = 0, 1, ..., d/2-1
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    # Position indices
    t = torch.arange(max_seq_len, device=device).float()
    # Outer product: (seq_len, dim/2)
    freqs = torch.outer(t, freqs)
    # Convert to complex: e^(i * freq) = cos(freq) + i*sin(freq)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary embeddings to query and key tensors.

    Args:
        xq: Query tensor (batch, seq_len, n_heads, head_dim)
        xk: Key tensor (batch, seq_len, n_kv_heads, head_dim)
        freqs_cis: Precomputed frequencies (seq_len, head_dim // 2)

    Returns:
        Rotated query and key tensors with same shapes as input
    """
    # Reshape to pairs: (..., head_dim) -> (..., head_dim//2, 2) -> complex
    xq_complex = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_complex = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # Reshape freqs for broadcasting: (seq_len, head_dim//2) -> (1, seq_len, 1, head_dim//2)
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)

    # Apply rotation via complex multiplication
    xq_out = torch.view_as_real(xq_complex * freqs_cis).flatten(-2)
    xk_out = torch.view_as_real(xk_complex * freqs_cis).flatten(-2)

    return xq_out.type_as(xq), xk_out.type_as(xk)


# ============================================================================
# KV Cache — For efficient autoregressive inference
# ============================================================================
class KVCache:
    """
    Key-Value cache for efficient autoregressive generation.
    Pre-allocates memory and fills incrementally.
    """

    def __init__(
        self,
        batch_size: int,
        max_seq_len: int,
        n_kv_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.float16,
    ):
        self.max_seq_len = max_seq_len
        self.current_len = 0

        # Pre-allocate cache tensors
        cache_shape = (batch_size, max_seq_len, n_kv_heads, head_dim)
        self.key_cache = torch.zeros(cache_shape, device=device, dtype=dtype)
        self.value_cache = torch.zeros(cache_shape, device=device, dtype=dtype)

    def update(
        self, key: torch.Tensor, value: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Append new key/value to cache and return full cached KV.

        Args:
            key: New keys (batch, new_seq_len, n_kv_heads, head_dim)
            value: New values (batch, new_seq_len, n_kv_heads, head_dim)

        Returns:
            Full cached keys and values up to current position
        """
        new_len = key.shape[1]
        self.key_cache[:, self.current_len : self.current_len + new_len] = key
        self.value_cache[:, self.current_len : self.current_len + new_len] = value
        self.current_len += new_len

        return (
            self.key_cache[:, : self.current_len],
            self.value_cache[:, : self.current_len],
        )

    def reset(self):
        """Reset cache for new generation."""
        self.current_len = 0
        self.key_cache.zero_()
        self.value_cache.zero_()


# ============================================================================
# Grouped-Query Attention (GQA)
# ============================================================================
class GQAttention(nn.Module):
    """
    Grouped-Query Attention with RoPE and optional KV cache.

    GQA uses fewer KV heads than query heads. Each KV head is shared
    across (n_heads // n_kv_heads) query heads. This reduces KV cache
    memory and speeds up inference with minimal quality loss.

    Standard MHA: n_kv_heads == n_heads
    MQA:          n_kv_heads == 1
    GQA:          1 < n_kv_heads < n_heads
    """

    def __init__(self, config):
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads  # Queries per KV head

        self.hidden_size = config.hidden_size

        # Projections (no bias, following LLaMA)
        self.wq = nn.Linear(self.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(self.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(self.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, self.hidden_size, bias=False)

        self.attn_dropout = nn.Dropout(config.attention_dropout)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch, seq_len, hidden_size)
            freqs_cis: RoPE frequencies (seq_len, head_dim // 2)
            mask: Causal attention mask
            kv_cache: Optional KV cache for inference

        Returns:
            Output tensor (batch, seq_len, hidden_size)
        """
        B, T, _ = x.shape

        # Project to Q, K, V
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim)

        # Apply RoPE to Q and K
        q, k = apply_rotary_emb(q, k, freqs_cis)

        # Update KV cache if in inference mode
        if kv_cache is not None:
            k, v = kv_cache.update(k, v)
            # Ensure KV cache dtype matches query dtype (cache may be fp16)
            k = k.to(q.dtype)
            v = v.to(q.dtype)

        # Repeat KV heads to match query heads for GQA
        if self.n_rep > 1:
            # (B, T, n_kv_heads, head_dim) -> (B, T, n_heads, head_dim)
            k = k.unsqueeze(3).expand(-1, -1, -1, self.n_rep, -1).reshape(B, -1, self.n_heads, self.head_dim)
            v = v.unsqueeze(3).expand(-1, -1, -1, self.n_rep, -1).reshape(B, -1, self.n_heads, self.head_dim)

        # Transpose for attention: (B, n_heads, T, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Scaled dot-product attention
        # Use PyTorch's built-in SDPA (uses FlashAttention when available)
        if mask is not None:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=self.attn_dropout.p if self.training else 0.0
            )
        else:
            # Causal mask whenever several positions are processed at once (training
            # or the KV-cache prefill, which always starts from an empty cache).
            # A single decoding step attends to the whole cache, so needs no mask.
            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=(T > 1), dropout_p=self.attn_dropout.p if self.training else 0.0
            )

        # Reshape: (B, n_heads, T, head_dim) -> (B, T, hidden_size)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)

        # Output projection
        return self.wo(attn_out)


# ============================================================================
# SwiGLU Feed-Forward Network
# ============================================================================
class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network.

    SwiGLU(x) = (Swish(W1 · x) ⊙ W3 · x) · W2

    Uses 3 weight matrices instead of 2 (compared to standard FFN),
    but the gating mechanism significantly improves model quality.
    Used in LLaMA, PaLM, Mistral.
    """

    def __init__(self, config):
        super().__init__()
        self.w1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)  # Gate
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)  # Down
        self.w3 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)  # Up
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: down_proj(silu(gate_proj(x)) * up_proj(x))
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


# ============================================================================
# Transformer Block
# ============================================================================
class TransformerBlock(nn.Module):
    """
    Single transformer block with pre-norm architecture:
        x → RMSNorm → Attention → + residual → RMSNorm → SwiGLU → + residual
    """

    def __init__(self, config, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = GQAttention(config)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        # Pre-norm attention with residual
        h = x + self.attention(self.attention_norm(x), freqs_cis, mask, kv_cache)
        # Pre-norm FFN with residual
        out = h + self.ffn(self.ffn_norm(h))
        return out
