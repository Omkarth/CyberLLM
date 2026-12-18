"""
CyberLLM — Full Transformer Model

Decoder-only language model with LLaMA-3 architecture:
  - Token embedding + RoPE
  - N × TransformerBlock (GQA + SwiGLU)
  - RMSNorm + tied LM head

Supports:
  - Training with cross-entropy loss
  - Autoregressive generation with KV cache
  - Gradient checkpointing for memory efficiency
"""

import math
from typing import Optional, List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model.config import ModelConfig
from model.layers import (
    RMSNorm,
    TransformerBlock,
    KVCache,
    precompute_rope_freqs,
)


class CyberLLM(nn.Module):
    """
    CyberLLM: A domain-specific cybersecurity language model.

    Architecture: Decoder-only transformer (LLaMA-3 style)

    Usage:
        config = ModelConfig.small_125m()
        model = CyberLLM(config)

        # Training
        logits, loss = model(input_ids, labels=labels)

        # Generation
        tokens = model.generate(prompt_ids, max_new_tokens=200)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Token embedding
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)

        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(config, layer_idx=i)
            for i in range(config.num_layers)
        ])

        # Final normalization
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        # Language model head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Tie embedding weights
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        # Precompute RoPE frequencies
        self.freqs_cis = precompute_rope_freqs(
            dim=config.head_dim,
            max_seq_len=config.max_position_embeddings * 2,  # 2x for safety
            theta=config.rope_theta,
        )

        # Gradient checkpointing flag
        self.gradient_checkpointing = False

        # Initialize weights
        self.apply(self._init_weights)
        # Scale residual projections by 1/sqrt(2*n_layers) per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith("wo.weight") or pn.endswith("w2.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0,
                    std=config.initializer_range / math.sqrt(2 * config.num_layers)
                )

    def _init_weights(self, module: nn.Module):
        """Initialize weights with small normal distribution."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing to trade compute for memory."""
        self.gradient_checkpointing = True

    def disable_gradient_checkpointing(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing = False

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        kv_caches: Optional[List[KVCache]] = None,
    ) -> tuple:
        """
        Forward pass.

        Args:
            input_ids: Token IDs (batch, seq_len)
            labels: Token IDs for the loss (batch, seq_len), NOT pre-shifted:
                normally the same as input_ids (with -100 where no loss is
                wanted). forward() shifts them so logits at t predict t+1.
            kv_caches: List of KV caches per layer (for inference). Optional.

        Returns:
            (logits, loss) where loss is None if labels not provided.
            logits shape: (batch, seq_len, vocab_size)
        """
        B, T = input_ids.shape
        device = input_ids.device

        # Token embeddings
        h = self.token_embedding(input_ids)

        # Get RoPE frequencies for this sequence
        # During inference with KV cache, we need the position offset
        if kv_caches is not None and kv_caches[0] is not None:
            start_pos = kv_caches[0].current_len
            freqs_cis = self.freqs_cis[start_pos : start_pos + T].to(device)
        else:
            freqs_cis = self.freqs_cis[:T].to(device)

        # No explicit mask needed — F.scaled_dot_product_attention handles
        # causal masking via is_causal=True (set in GQAttention.forward)
        mask = None

        # Transformer layers
        for i, layer in enumerate(self.layers):
            kv_cache = kv_caches[i] if kv_caches is not None else None

            if self.gradient_checkpointing and self.training:
                # Gradient checkpointing: recompute activations during backward
                h = checkpoint(
                    layer, h, freqs_cis, mask, None,  # No KV cache during training
                    use_reentrant=False,
                )
            else:
                h = layer(h, freqs_cis, mask, kv_cache)

        # Final norm + LM head
        h = self.norm(h)
        logits = self.lm_head(h)

        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # Shift: predict next token
            # logits[:, :-1] predicts labels[:, 1:]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,  # Ignore padding
            )

        return logits, loss

    # ====================================================================
    # Generation Methods
    # ====================================================================
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.2,
        eos_id: Optional[int] = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """
        Autoregressive text generation with KV cache.

        Args:
            input_ids: Prompt token IDs (batch, prompt_len)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0 = greedy, 1 = standard)
            top_k: Top-K sampling (0 = disabled)
            top_p: Top-P / nucleus sampling (1.0 = disabled)
            repetition_penalty: Penalize repeated tokens (1.0 = disabled, >1.0 = less repetition)
            eos_id: End-of-sequence token ID (stop generation)
            use_cache: Use KV cache for faster generation

        Returns:
            Generated token IDs including prompt (batch, prompt_len + generated_len)
        """
        B, T = input_ids.shape
        device = input_ids.device

        # Initialize KV caches
        kv_caches = None
        if use_cache:
            kv_caches = [
                KVCache(
                    batch_size=B,
                    max_seq_len=T + max_new_tokens,
                    n_kv_heads=self.config.num_kv_heads,
                    head_dim=self.config.head_dim,
                    device=device,
                    dtype=next(self.parameters()).dtype,
                )
                for _ in range(self.config.num_layers)
            ]

        # Process prompt (prefill)
        generated = input_ids
        logits, _ = self.forward(input_ids, kv_caches=kv_caches)

        # Generate tokens one at a time
        for _ in range(max_new_tokens):
            # Get logits for last position
            next_logits = logits[:, -1, :].clone()

            # Apply repetition penalty
            if repetition_penalty != 1.0:
                # Get all tokens generated so far
                for b in range(B):
                    prev_tokens = generated[b].tolist()
                    for token_id in set(prev_tokens):
                        if next_logits[b, token_id] > 0:
                            next_logits[b, token_id] /= repetition_penalty
                        else:
                            next_logits[b, token_id] *= repetition_penalty

            # Apply temperature
            if temperature > 0:
                next_logits = next_logits / temperature

                # Top-K filtering
                if top_k > 0:
                    top_k_vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    next_logits[next_logits < top_k_vals[:, [-1]]] = float("-inf")

                # Top-P (nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = False
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        1, sorted_indices, sorted_indices_to_remove
                    )
                    next_logits[indices_to_remove] = float("-inf")

                # Sample
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                # Greedy decoding
                next_token = next_logits.argmax(dim=-1, keepdim=True)

            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=1)

            # Check for EOS
            if eos_id is not None and (next_token == eos_id).all():
                break

            # Forward pass with just the new token (using KV cache)
            if use_cache:
                logits, _ = self.forward(next_token, kv_caches=kv_caches)
            else:
                logits, _ = self.forward(generated)

        return generated

    # ====================================================================
    # Utility Methods
    # ====================================================================
    def count_parameters(self, trainable_only: bool = True) -> int:
        """Count model parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def estimate_memory_mb(self) -> Dict[str, float]:
        """Estimate memory usage in MB."""
        params = self.count_parameters(trainable_only=False)
        param_bytes = sum(
            p.numel() * p.element_size() for p in self.parameters()
        )
        return {
            "parameters_mb": param_bytes / (1024 * 1024),
            "training_est_mb": params * 12 / (1024 * 1024),  # params + grads + adam states
            "inference_fp16_mb": params * 2 / (1024 * 1024),
            "inference_4bit_mb": params * 0.5 / (1024 * 1024),
        }

    def get_num_params_str(self) -> str:
        """Get human-readable parameter count."""
        n = self.count_parameters()
        if n >= 1e9:
            return f"{n / 1e9:.1f}B"
        elif n >= 1e6:
            return f"{n / 1e6:.1f}M"
        elif n >= 1e3:
            return f"{n / 1e3:.1f}K"
        return str(n)

    def __repr__(self):
        return (
            f"CyberLLM(\n"
            f"  params={self.get_num_params_str()},\n"
            f"  layers={self.config.num_layers},\n"
            f"  hidden={self.config.hidden_size},\n"
            f"  heads={self.config.num_attention_heads}/{self.config.num_kv_heads} (Q/KV),\n"
            f"  ctx={self.config.max_position_embeddings},\n"
            f"  vocab={self.config.vocab_size},\n"
            f")"
        )
