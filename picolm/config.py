"""Model configuration and presets for Qwen4-Mini and dense baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class ModelConfig:
    """Configuration for picolm (Qwen4-style frontier hybrid architecture + dense toggle)."""

    # --- Core Transformer Dimensions ---
    vocab_size: int = 16384
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True

    # --- Qwen4 Feature 1: 3:1 Hybrid Attention (Gated DeltaNet + Gated Full Attention) ---
    # "hybrid": 3 Gated DeltaNet layers followed by 1 Gated Full Attention layer (repeating)
    # "full":   all full-attention layers (classic baseline)
    attention_mode: str = "hybrid"
    full_attention_interval: int = 4
    deltanet_chunk_size: int = 64
    deltanet_conv_kernel: int = 4
    qk_norm: bool = True
    attn_output_gate: bool = True

    # --- Qwen4 Feature 2: Sparse MoE + Shared Expert + Aux-Loss-Free Balancing ---
    use_moe: bool = True
    d_ff: int = 1024  # Used when use_moe=False (dense SwiGLU)
    n_routed_experts: int = 8
    n_active_experts: int = 2
    moe_expert_dim: int = 320
    moe_shared_dim: int = 384
    moe_bias_update_speed: float = 0.001
    moe_aux_loss_weight: float = 0.01

    # --- Qwen4 Feature 3: Engram N-gram Conditional Memory ---
    use_engram: bool = True
    engram_layer_idx: int = 1  # Injected right after layer 1 (0-indexed)
    engram_n_buckets: int = 32768
    engram_dim: int = 64

    # --- Qwen4 Feature 4: Multi-Token Prediction (MTP) ---
    use_mtp: bool = True
    mtp_loss_weight: float = 0.3

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if self.attention_mode not in ("hybrid", "full"):
            raise ValueError(
                f"attention_mode must be 'hybrid' or 'full', got {self.attention_mode!r}"
            )
        if self.full_attention_interval < 1:
            raise ValueError("full_attention_interval must be >= 1")
        if self.deltanet_conv_kernel < 2:
            raise ValueError("deltanet_conv_kernel must be >= 2")
        if self.deltanet_chunk_size < 4:
            raise ValueError("deltanet_chunk_size must be >= 4")
        if self.use_moe:
            if self.n_routed_experts < 1:
                raise ValueError("n_routed_experts must be >= 1")
            if not (1 <= self.n_active_experts <= self.n_routed_experts):
                raise ValueError(
                    f"n_active_experts ({self.n_active_experts}) must be in [1, {self.n_routed_experts}]"
                )
        if self.use_engram:
            if not (0 <= self.engram_layer_idx < self.n_layers):
                raise ValueError(
                    f"engram_layer_idx ({self.engram_layer_idx}) must be in [0, {self.n_layers - 1}]"
                )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        """Return True if layer_idx uses Gated Full Attention, False for Gated DeltaNet."""
        if self.attention_mode == "full":
            return True
        return (layer_idx + 1) % self.full_attention_interval == 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> ModelConfig:
        if name not in PRESETS:
            raise ValueError(
                f"Unknown preset {name!r}. Available presets: {list(PRESETS.keys())}"
            )
        params = dict(PRESETS[name])
        params.update(overrides)
        return cls(**params)


PRESETS: dict[str, dict[str, Any]] = {
    # ~2.0M total / ~1.4M active: instant local CPU smoke testing & debugging
    "tiny": {
        "vocab_size": 2048,
        "d_model": 128,
        "n_layers": 4,
        "n_heads": 4,
        "n_kv_heads": 2,
        "max_seq_len": 128,
        "attention_mode": "hybrid",
        "full_attention_interval": 4,
        "deltanet_chunk_size": 16,
        "deltanet_conv_kernel": 4,
        "qk_norm": True,
        "attn_output_gate": True,
        "use_moe": True,
        "d_ff": 384,
        "n_routed_experts": 4,
        "n_active_experts": 2,
        "moe_expert_dim": 128,
        "moe_shared_dim": 128,
        "use_engram": True,
        "engram_layer_idx": 1,
        "engram_n_buckets": 2048,
        "engram_dim": 32,
        "use_mtp": True,
        "mtp_loss_weight": 0.3,
    },
    # ~45M total / ~22M active: recommended 1st Colab run (full bilingual loop in ~30-120 credits)
    "small": {
        "vocab_size": 16384,
        "d_model": 384,
        "n_layers": 8,
        "n_heads": 6,
        "n_kv_heads": 2,
        "max_seq_len": 512,
        "attention_mode": "hybrid",
        "full_attention_interval": 4,
        "deltanet_chunk_size": 64,
        "deltanet_conv_kernel": 4,
        "qk_norm": True,
        "attn_output_gate": True,
        "use_moe": True,
        "d_ff": 1024,
        "n_routed_experts": 8,
        "n_active_experts": 2,
        "moe_expert_dim": 320,
        "moe_shared_dim": 384,
        "use_engram": True,
        "engram_layer_idx": 1,
        "engram_n_buckets": 32768,
        "engram_dim": 64,
        "use_mtp": True,
        "mtp_loss_weight": 0.3,
    },
    # ~161M total / ~74M active: advanced Colab run (~200-450 credits)
    "medium": {
        "vocab_size": 16384,
        "d_model": 640,
        "n_layers": 12,
        "n_heads": 10,
        "n_kv_heads": 2,
        "max_seq_len": 1024,
        "attention_mode": "hybrid",
        "full_attention_interval": 4,
        "deltanet_chunk_size": 64,
        "deltanet_conv_kernel": 4,
        "qk_norm": True,
        "attn_output_gate": True,
        "use_moe": True,
        "d_ff": 1792,
        "n_routed_experts": 8,
        "n_active_experts": 2,
        "moe_expert_dim": 512,
        "moe_shared_dim": 640,
        "use_engram": True,
        "engram_layer_idx": 1,
        "engram_n_buckets": 65536,
        "engram_dim": 96,
        "use_mtp": True,
        "mtp_loss_weight": 0.3,
    },
    # ~24M dense baseline: classic all-full-attention + dense SwiGLU for A/B comparison
    "small-dense": {
        "vocab_size": 16384,
        "d_model": 384,
        "n_layers": 8,
        "n_heads": 6,
        "n_kv_heads": 2,
        "max_seq_len": 512,
        "attention_mode": "full",
        "qk_norm": True,
        "attn_output_gate": False,
        "use_moe": False,
        "d_ff": 1024,
        "use_engram": False,
        "use_mtp": False,
    },
}
