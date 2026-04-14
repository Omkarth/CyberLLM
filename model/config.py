"""
CyberLLM Model Configuration
Loads YAML configs and provides a typed Python interface.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict
import yaml
from pathlib import Path


@dataclass
class ModelConfig:
    """Architecture configuration for CyberLLM."""
    
    # Core
    name: str = "cyberllm-125m"
    architecture: str = "llama"
    vocab_size: int = 32000
    hidden_size: int = 768
    num_layers: int = 12
    max_position_embeddings: int = 4096
    
    # Attention
    num_attention_heads: int = 12
    num_kv_heads: int = 4
    head_dim: int = 64
    
    # FFN
    intermediate_size: int = 2048
    hidden_act: str = "silu"
    
    # Normalization
    norm_type: str = "rmsnorm"
    rms_norm_eps: float = 1e-5
    
    # Position Encoding
    position_encoding: str = "rope"
    rope_theta: float = 10000.0
    rope_scaling: Optional[Dict] = None
    
    # Embedding
    tie_word_embeddings: bool = True
    
    # Dropout
    attention_dropout: float = 0.0
    hidden_dropout: float = 0.0
    
    # Initialization
    initializer_range: float = 0.02
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        assert self.hidden_size % self.num_attention_heads == 0, \
            f"hidden_size ({self.hidden_size}) must be divisible by num_attention_heads ({self.num_attention_heads})"
        assert self.num_attention_heads % self.num_kv_heads == 0, \
            f"num_attention_heads ({self.num_attention_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
        assert self.head_dim == self.hidden_size // self.num_attention_heads, \
            f"head_dim ({self.head_dim}) must equal hidden_size / num_attention_heads ({self.hidden_size // self.num_attention_heads})"
    
    @classmethod
    def from_yaml(cls, path: str) -> "ModelConfig":
        """Load model config from a YAML file."""
        with open(path, "r") as f:
            raw = yaml.safe_load(f)
        model_cfg = raw.get("model", raw)
        return cls(**{k: v for k, v in model_cfg.items() if k in cls.__dataclass_fields__})
    
    def to_yaml(self, path: str):
        """Save model config to a YAML file."""
        import dataclasses
        with open(path, "w") as f:
            yaml.dump({"model": dataclasses.asdict(self)}, f, default_flow_style=False)
    
    @classmethod
    def tiny(cls) -> "ModelConfig":
        """Tiny config for local testing and debugging."""
        return cls(
            name="cyberllm-tiny",
            vocab_size=32000,
            hidden_size=64,
            num_layers=2,
            max_position_embeddings=512,
            num_attention_heads=4,
            num_kv_heads=2,
            head_dim=16,
            intermediate_size=128,
        )
    
    @classmethod
    def small_125m(cls) -> "ModelConfig":
        """125M parameter config — Phase 1 target."""
        return cls(
            name="cyberllm-125m",
            vocab_size=32000,
            hidden_size=768,
            num_layers=12,
            max_position_embeddings=4096,
            num_attention_heads=12,
            num_kv_heads=4,
            head_dim=64,
            intermediate_size=2048,
        )
    
    @classmethod
    def medium_350m(cls) -> "ModelConfig":
        """350M parameter config — v0.5 stretch goal."""
        return cls(
            name="cyberllm-350m",
            vocab_size=32000,
            hidden_size=1024,
            num_layers=24,
            max_position_embeddings=4096,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=64,
            intermediate_size=2816,
        )
    
    def estimate_params(self) -> dict:
        """
        Calculate expected parameter count for each component.
        Returns a dict with component-level and total counts.
        """
        H = self.hidden_size
        V = self.vocab_size
        L = self.num_layers
        I = self.intermediate_size
        n_heads = self.num_attention_heads
        n_kv = self.num_kv_heads
        head_d = self.head_dim
        
        # Embedding: vocab_size × hidden_size
        embedding = V * H
        
        # Per-layer attention:
        #   Q projection:  H → n_heads * head_dim = H → H
        #   K projection:  H → n_kv * head_dim
        #   V projection:  H → n_kv * head_dim
        #   O projection:  H → H
        q_proj = H * (n_heads * head_d)
        k_proj = H * (n_kv * head_d)
        v_proj = H * (n_kv * head_d)
        o_proj = H * H
        attention_per_layer = q_proj + k_proj + v_proj + o_proj
        
        # Per-layer FFN (SwiGLU has 3 weight matrices):
        #   w1 (gate):   H → I
        #   w2 (down):   I → H
        #   w3 (up):     H → I
        ffn_per_layer = 3 * H * I
        
        # Per-layer norms (2 × RMSNorm, each has H params):
        norm_per_layer = 2 * H
        
        # Total per layer
        per_layer = attention_per_layer + ffn_per_layer + norm_per_layer
        all_layers = L * per_layer
        
        # Final RMSNorm
        final_norm = H
        
        # LM head (output projection)
        if self.tie_word_embeddings:
            lm_head = 0  # Shared with embedding
        else:
            lm_head = V * H
        
        total = embedding + all_layers + final_norm + lm_head
        
        return {
            "embedding": embedding,
            "attention_per_layer": attention_per_layer,
            "ffn_per_layer": ffn_per_layer,
            "norm_per_layer": norm_per_layer,
            "per_layer_total": per_layer,
            "all_layers": all_layers,
            "final_norm": final_norm,
            "lm_head": lm_head,
            "total": total,
            "total_millions": total / 1_000_000,
        }
    
    def estimate_memory(self) -> dict:
        """
        Estimate memory requirements for training and inference.
        """
        params = self.estimate_params()["total"]
        
        # FP32: 4 bytes per param
        # BF16: 2 bytes per param
        # 4-bit quantized: 0.5 bytes per param
        
        # Training memory (BF16 + AdamW states):
        #   Model params (BF16): 2 bytes
        #   Gradients (BF16): 2 bytes  
        #   Adam states (FP32): 8 bytes (momentum + variance)
        #   Total: ~12 bytes per param
        training_bf16_gb = (params * 12) / (1024**3)
        
        # Add activation memory (rough estimate)
        seq_len = self.max_position_embeddings
        batch_size = 8
        activation_gb = (batch_size * seq_len * self.hidden_size * self.num_layers * 2) / (1024**3)
        
        # Inference memory
        inference_bf16_gb = (params * 2) / (1024**3)
        inference_4bit_gb = (params * 0.5) / (1024**3)
        
        # KV cache per token (for inference)
        kv_per_token = 2 * self.num_kv_heads * self.head_dim * self.num_layers * 2  # 2 bytes BF16
        kv_cache_4k_mb = (kv_per_token * 4096) / (1024**2)
        
        return {
            "params_total": params,
            "training_bf16_gb": round(training_bf16_gb, 2),
            "training_with_activations_gb": round(training_bf16_gb + activation_gb, 2),
            "inference_bf16_gb": round(inference_bf16_gb, 2),
            "inference_4bit_gb": round(inference_4bit_gb, 2),
            "kv_cache_4k_context_mb": round(kv_cache_4k_mb, 2),
        }
    
    def __repr__(self):
        params = self.estimate_params()
        return (
            f"ModelConfig('{self.name}', "
            f"{params['total_millions']:.1f}M params, "
            f"{self.num_layers}L/{self.hidden_size}H/{self.num_attention_heads}A/{self.num_kv_heads}KV, "
            f"ctx={self.max_position_embeddings})"
        )


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    
    # Optimizer
    optimizer: str = "adamw"
    learning_rate: float = 6e-4
    min_learning_rate: float = 6e-5
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    
    # Schedule
    lr_scheduler: str = "cosine"
    warmup_steps: int = 1500
    total_tokens: int = 8_000_000_000
    
    # Batching
    micro_batch_size: int = 8
    gradient_accumulation_steps: int = 16
    sequence_length: int = 4096
    
    # Precision
    mixed_precision: str = "bf16"
    
    # Checkpointing
    save_interval_steps: int = 1000
    eval_interval_steps: int = 500
    log_interval_steps: int = 10
    keep_last_n_checkpoints: int = 5
    
    @classmethod
    def from_yaml(cls, path: str) -> "TrainingConfig":
        with open(path, "r") as f:
            raw = yaml.safe_load(f)
        train_cfg = raw.get("training", {})
        return cls(**{k: v for k, v in train_cfg.items() if k in cls.__dataclass_fields__})
    
    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.gradient_accumulation_steps * self.sequence_length
    
    @property
    def total_steps(self) -> int:
        return self.total_tokens // self.tokens_per_step
    
    def __repr__(self):
        return (
            f"TrainingConfig(lr={self.learning_rate}, "
            f"tokens={self.total_tokens/1e9:.0f}B, "
            f"steps={self.total_steps:,}, "
            f"batch_tokens={self.tokens_per_step:,})"
        )


if __name__ == "__main__":
    # Quick verification
    for config_fn in [ModelConfig.tiny, ModelConfig.small_125m, ModelConfig.medium_350m]:
        cfg = config_fn()
        print(f"\n{'='*60}")
        print(f"  {cfg}")
        print(f"{'='*60}")
        
        params = cfg.estimate_params()
        print(f"  Embedding:          {params['embedding']:>12,}")
        print(f"  Per-layer attention: {params['attention_per_layer']:>12,}")
        print(f"  Per-layer FFN:      {params['ffn_per_layer']:>12,}")
        print(f"  Per-layer norm:     {params['norm_per_layer']:>12,}")
        print(f"  Per-layer total:    {params['per_layer_total']:>12,}")
        print(f"  All {cfg.num_layers} layers:       {params['all_layers']:>12,}")
        print(f"  Final norm:         {params['final_norm']:>12,}")
        print(f"  LM head (tied={cfg.tie_word_embeddings}): {params['lm_head']:>12,}")
        print(f"  ─────────────────────────────────")
        print(f"  TOTAL:              {params['total']:>12,}  ({params['total_millions']:.1f}M)")
        
        mem = cfg.estimate_memory()
        print(f"\n  Memory Estimates:")
        print(f"    Training (BF16 + AdamW): {mem['training_bf16_gb']:.2f} GB")
        print(f"    Training + activations:  {mem['training_with_activations_gb']:.2f} GB")
        print(f"    Inference (BF16):        {mem['inference_bf16_gb']:.2f} GB")
        print(f"    Inference (4-bit):       {mem['inference_4bit_gb']:.2f} GB")
        print(f"    KV cache (4K context):   {mem['kv_cache_4k_context_mb']:.1f} MB")
