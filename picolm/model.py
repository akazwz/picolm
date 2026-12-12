"""Qwen4-Mini pure PyTorch model implementation.

Implements the 5 core architectural innovations of frontier open-weight LLMs
(Qwen3.5 / Qwen4 / DeepSeek lineage):
  1. 3:1 Hybrid Attention: Gated DeltaNet (linear attention with O(1) recurrent state)
     interleaved with Gated Full Attention (GQA + QK-Norm + Sigmoid output gate)
  2. Sparse MoE + Shared Expert + Aux-Loss-Free load balancing
  3. Engram N-gram conditional memory lookup (bigram + trigram context-gated fusion)
  4. Multi-Token Prediction (MTP) auxiliary head for t+2 prediction during training
  5. Unified ModelCache supporting O(1) DeltaNet state + 25% KV cache + Engram buffer
"""

from __future__ import annotations

import copy
import inspect
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from picolm.config import ModelConfig
from picolm.kernels import (
    fla_gated_delta_rule,
    grouped_mm,
    is_fla_deltanet_available,
    is_grouped_mm_available,
    is_liger_ce_available,
    liger_fused_linear_ce,
)


@dataclass
class ModelCache:
    """Unified incremental inference cache for hybrid DeltaNet + Full Attention + Engram."""

    layer_states: list[Any]
    engram_tokens: torch.Tensor | None = None
    seen_tokens: int = 0


# ---------------------------------------------------------------------------
# Basic Building Blocks: RMSNorm & RoPE
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in float32 for stability)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms).to(x.dtype) * self.weight


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE cos/sin tables of shape (max_seq_len, head_dim // 2) in float32."""
    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half_dim, dtype=torch.float32) * 2.0 / head_dim)
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embeddings (rotate-half) to x of shape (B, H, T, head_dim)."""
    x_f32 = x.float()
    half = x_f32.size(-1) // 2
    x1, x2 = x_f32[..., :half], x_f32[..., half:]
    # Broadcast cos/sin from (T, half) -> (1, 1, T, half)
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    out = torch.cat([x1 * cos_b - x2 * sin_b, x1 * sin_b + x2 * cos_b], dim=-1)
    return out.to(x.dtype)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads along the head dimension for Grouped-Query Attention (GQA)."""
    if n_rep == 1:
        return x
    b, h_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d).reshape(b, h_kv * n_rep, t, d)


# ---------------------------------------------------------------------------
# Feature 1A: Gated DeltaNet (Linear Attention with Delta Rule + Chunkwise WY)
# ---------------------------------------------------------------------------


def deltanet_chunk(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    la_c: torch.Tensor,
    beta_c: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact chunkwise parallel Gated DeltaNet via WY representation (float32).

    Args:
        q_c, k_c, v_c: (B, H, C, d_h) float32 tensors (q_c, k_c L2-normalized)
        la_c: (B, H, C) log decay values <= 0
        beta_c: (B, H, C) delta write gate in (0, 1)
        state: (B, H, d_h, d_h) recurrent memory matrix at chunk start

    Returns:
        (o_c, state_next): chunk output (B, H, C, d_h) and updated state (B, H, d_h, d_h)
    """
    c = q_c.size(2)
    d_h = q_c.size(3)
    device = q_c.device

    # Cumulative log decay g[i] = sum_{r<=i} log(alpha_r) <= 0
    g = torch.cumsum(la_c, dim=-1)  # (B, H, C)
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # (B, H, C, C), diff[i, j] = g_i - g_j

    lower_mask = torch.tril(torch.ones(c, c, device=device, dtype=torch.bool))
    strict_lower_mask = torch.tril(
        torch.ones(c, c, device=device, dtype=torch.bool), diagonal=-1
    )
    # Clamp upper triangle before exp to avoid overflow
    decay_mat = torch.exp(diff.masked_fill(~lower_mask, -1e9)) * lower_mask

    # Unit lower-triangular system M = I + strictly_lower((beta * K) @ K^T * decay_mat)
    k_beta = k_c * beta_c.unsqueeze(-1)
    kk = torch.matmul(k_beta, k_c.transpose(-1, -2))
    l_mat = (kk * decay_mat).masked_fill(~strict_lower_mask, 0.0)
    m_mat = torch.eye(c, device=device, dtype=torch.float32) + l_mat

    # Solve M @ [U, W] = [beta * V, beta * exp(g) * K] in one batched triangular solve
    exp_g = torch.exp(g)
    rhs_u = v_c * beta_c.unsqueeze(-1)
    rhs_w = k_c * (beta_c * exp_g).unsqueeze(-1)
    sol = torch.linalg.solve_triangular(
        m_mat, torch.cat([rhs_u, rhs_w], dim=-1), upper=False, unitriangular=True
    )
    u_mat, w_mat = sol.split(d_h, dim=-1)

    # Effective delta writes: v_tilde = U - W @ S_0
    v_tilde = u_mat - torch.matmul(w_mat, state)

    # Chunk outputs: O = (Q * exp(g)) @ S_0 + lower(Q @ K^T * decay_mat) @ v_tilde
    o_inter = torch.matmul(q_c * exp_g.unsqueeze(-1), state)
    qk = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_mat
    o_intra = torch.matmul(qk, v_tilde)
    o_c = o_inter + o_intra

    # State at chunk end: S_C = gamma_C * S_0 + (K * exp(g_C - g))^T @ v_tilde
    g_last = g[:, :, -1:]
    decay_end = torch.exp(g_last - g)
    k_end = k_c * decay_end.unsqueeze(-1)
    state_next = state * torch.exp(g[:, :, -1]).unsqueeze(-1).unsqueeze(-1) + torch.matmul(
        k_end.transpose(-1, -2), v_tilde
    )
    return o_c, state_next


def deltanet_chunks_parallel(
    q_ch: torch.Tensor,
    k_ch: torch.Tensor,
    v_ch: torch.Tensor,
    la_ch: torch.Tensor,
    beta_ch: torch.Tensor,
    state: torch.Tensor,
    lower_mask: torch.Tensor,
    strict_lower_mask: torch.Tensor,
    eye: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-chunk parallel WY decomposition for all N chunks in a single batched GPU pass.

    Args:
        q_ch, k_ch, v_ch: (B, H, N, C, d_h) float32
        la_ch, beta_ch:   (B, H, N, C) float32
        state:            (B, H, d_h, d_h) float32
    Returns:
        (o_full, state_next): (B, H, N * C, d_h) and (B, H, d_h, d_h)
    """
    b, h, n_chunks, c, d_h = q_ch.shape

    # Compute all chunk-independent WY matrices across all N chunks in one batched pass
    g = torch.cumsum(la_ch, dim=-1)  # (B, H, N, C)
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # (B, H, N, C, C)
    decay_mat = torch.exp(diff.masked_fill(~lower_mask, -1e9)) * lower_mask

    k_beta = k_ch * beta_ch.unsqueeze(-1)
    kk = torch.matmul(k_beta, k_ch.transpose(-1, -2))
    l_mat = (kk * decay_mat).masked_fill(~strict_lower_mask, 0.0)
    m_mat = eye + l_mat

    exp_g = torch.exp(g)
    rhs_u = v_ch * beta_ch.unsqueeze(-1)
    rhs_w = k_ch * (beta_ch * exp_g).unsqueeze(-1)
    sol = torch.linalg.solve_triangular(
        m_mat, torch.cat([rhs_u, rhs_w], dim=-1), upper=False, unitriangular=True
    )
    u_all, w_all = sol.split(d_h, dim=-1)  # (B, H, N, C, d_h)

    q_scaled_all = q_ch * exp_g.unsqueeze(-1)
    qk_all = torch.matmul(q_ch, k_ch.transpose(-1, -2)) * decay_mat
    decay_end_all = torch.exp(g[..., -1:] - g)
    k_end_t_all = (k_ch * decay_end_all.unsqueeze(-1)).transpose(-1, -2)  # (B, H, N, d_h, C)
    gamma_end_all = torch.exp(g[..., -1]).unsqueeze(-1).unsqueeze(-1)  # (B, H, N, 1, 1)

    # Tiny sequential recurrence across chunk boundaries only (e.g. 8 iterations for T=512, C=64)
    o_chunks = []
    for i in range(n_chunks):
        v_tilde = u_all[:, :, i] - torch.matmul(w_all[:, :, i], state)
        o_i = torch.matmul(q_scaled_all[:, :, i], state) + torch.matmul(qk_all[:, :, i], v_tilde)
        state = state * gamma_end_all[:, :, i] + torch.matmul(k_end_t_all[:, :, i], v_tilde)
        o_chunks.append(o_i)

    return torch.cat(o_chunks, dim=2), state


def deltanet_recurrent(
    q_r: torch.Tensor,
    k_r: torch.Tensor,
    v_r: torch.Tensor,
    la_r: torch.Tensor,
    beta_r: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact step-by-step recurrent Gated DeltaNet (used for T == 1 decoding & chunk remainders)."""
    t_len = q_r.size(2)
    outputs = []
    for t in range(t_len):
        alpha_t = torch.exp(la_r[:, :, t]).unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
        beta_t = beta_r[:, :, t].unsqueeze(-1)  # (B, H, 1)
        q_t = q_r[:, :, t, :]  # (B, H, d_h)
        k_t = k_r[:, :, t, :]  # (B, H, d_h)
        v_t = v_r[:, :, t, :]  # (B, H, d_h)

        # 1. Exponential decay of previous memory
        state = state * alpha_t
        # 2. Delta rule: erase old value associated with k_t, write corrected value
        v_pred = torch.einsum("bhd,bhde->bhe", k_t, state)
        delta = beta_t * (v_t - v_pred)
        state = state + torch.einsum("bhd,bhe->bhde", k_t, delta)
        # 3. Query the updated memory
        o_t = torch.einsum("bhd,bhde->bhe", q_t, state)
        outputs.append(o_t)

    return torch.stack(outputs, dim=2), state


class GatedDeltaNet(nn.Module):
    """Qwen3.5/Qwen4-style Gated DeltaNet linear attention layer.

    Maintains a fixed-size O(1) recurrent state (conv_state, S) during inference,
    and executes via exact chunkwise parallel WY decomposition during training/prefill.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.chunk_size = config.deltanet_chunk_size
        self.conv_kernel = config.deltanet_conv_kernel

        self.qkv_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        # Causal depthwise short Conv1d (manual left-padding for exact caching)
        self.conv1d = nn.Conv1d(
            in_channels=3 * self.d_model,
            out_channels=3 * self.d_model,
            kernel_size=self.conv_kernel,
            groups=3 * self.d_model,
            padding=0,
            bias=True,
        )
        # Decay gate alpha = sigmoid(a_proj(x)), write gate beta = sigmoid(b_proj(x))
        self.a_proj = nn.Linear(self.d_model, self.n_heads, bias=True)
        self.b_proj = nn.Linear(self.d_model, self.n_heads, bias=True)
        # SiLU output gate + per-head RMSNorm
        self.g_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

        # Pre-registered chunk masks to avoid per-forward GPU tensor allocations
        c = self.chunk_size
        self.register_buffer("_tril_mask", torch.tril(torch.ones(c, c, dtype=torch.bool)), persistent=False)
        self.register_buffer(
            "_strict_tril_mask",
            torch.tril(torch.ones(c, c, dtype=torch.bool), diagonal=-1),
            persistent=False,
        )
        self.register_buffer("_eye", torch.eye(c, dtype=torch.float32), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,  # unused by linear attention, kept for uniform signature
        rope_sin: torch.Tensor,
        past_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        del rope_cos, rope_sin
        b, t, d = x.shape
        k_pad = self.conv_kernel - 1

        # 1. QKV projection + exact causal short Conv1d
        qkv = self.qkv_proj(x).transpose(1, 2)  # (B, 3D, T)
        if past_state is None:
            conv_prefix = torch.zeros(b, 3 * d, k_pad, device=x.device, dtype=qkv.dtype)
            init_state: torch.Tensor | None = None
        else:
            conv_prefix, raw_state = past_state
            init_state = raw_state.float()

        combined = torch.cat([conv_prefix, qkv], dim=-1)  # (B, 3D, K - 1 + T)
        new_conv_state = combined[:, :, -k_pad:] if use_cache else None

        qkv_conv = F.silu(self.conv1d(combined)).transpose(1, 2)  # (B, T, 3D)
        q_raw, k_raw, v_raw = qkv_conv.chunk(3, dim=-1)

        # Fast path: FLA Triton fused Gated DeltaNet on CUDA (T > 1), zero transposes, scale=1.0
        if x.is_cuda and t > 1 and is_fla_deltanet_available():
            q_bthd = q_raw.view(b, t, self.n_heads, self.head_dim)
            k_bthd = k_raw.view(b, t, self.n_heads, self.head_dim)
            v_bthd = v_raw.view(b, t, self.n_heads, self.head_dim)
            log_alpha_bth = F.logsigmoid(self.a_proj(x).float())  # (B, T, H) <= 0
            beta_bth = torch.sigmoid(self.b_proj(x).float())  # (B, T, H) in (0, 1)

            o_bthd, state = fla_gated_delta_rule(
                q_bthd,
                k_bthd,
                v_bthd,
                log_alpha_bth,
                beta_bth,
                initial_state=init_state,
                output_final_state=use_cache,
            )
            o = self.out_norm(o_bthd.to(x.dtype)).reshape(b, t, d)
            o = o * F.silu(self.g_proj(x))
            out = self.dropout(self.o_proj(o))
            next_state = (new_conv_state, state) if use_cache else None
            return out, next_state

        # Pure-PyTorch reference path (CPU, T == 1 decoding, or when FLA is unavailable)
        if init_state is None:
            state = torch.zeros(
                b, self.n_heads, self.head_dim, self.head_dim, device=x.device, dtype=torch.float32
            )
        else:
            state = init_state

        q = q_raw.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k_raw.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v_raw.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        # 2. L2-normalize Q and K in float32 for contractive Delta Rule stability
        q_f32 = F.normalize(q.float(), p=2, dim=-1)
        k_f32 = F.normalize(k.float(), p=2, dim=-1)
        v_f32 = v.float()

        # 3. Compute log-decay (<= 0) and delta write rate in (0, 1)
        log_alpha = F.logsigmoid(self.a_proj(x).float()).transpose(1, 2)  # (B, H, T)
        beta = torch.sigmoid(self.b_proj(x).float()).transpose(1, 2)  # (B, H, T)

        # 4. Run cross-chunk parallel WY over all full chunks + recurrent step over remainder
        out_parts: list[torch.Tensor] = []
        n_full = t // self.chunk_size
        pos = n_full * self.chunk_size
        if n_full > 0:
            c = self.chunk_size
            o_full, state = deltanet_chunks_parallel(
                q_f32[:, :, :pos].view(b, self.n_heads, n_full, c, self.head_dim),
                k_f32[:, :, :pos].view(b, self.n_heads, n_full, c, self.head_dim),
                v_f32[:, :, :pos].view(b, self.n_heads, n_full, c, self.head_dim),
                log_alpha[:, :, :pos].view(b, self.n_heads, n_full, c),
                beta[:, :, :pos].view(b, self.n_heads, n_full, c),
                state,
                self._tril_mask,
                self._strict_tril_mask,
                self._eye,
            )
            out_parts.append(o_full)

        if pos < t:
            o_r, state = deltanet_recurrent(
                q_f32[:, :, pos:],
                k_f32[:, :, pos:],
                v_f32[:, :, pos:],
                log_alpha[:, :, pos:],
                beta[:, :, pos:],
                state,
            )
            out_parts.append(o_r)

        o = torch.cat(out_parts, dim=2) if len(out_parts) > 1 else out_parts[0]

        # 5. Per-head RMSNorm + SiLU output gate + projection
        o = self.out_norm(o.to(x.dtype))
        o = o.transpose(1, 2).contiguous().view(b, t, d)
        o = o * F.silu(self.g_proj(x))
        out = self.dropout(self.o_proj(o))

        next_state = (new_conv_state, state) if use_cache else None
        return out, next_state


# ---------------------------------------------------------------------------
# Feature 1B: Gated Full Attention (GQA + QK-Norm + RoPE + Output Gate)
# ---------------------------------------------------------------------------


class GatedFullAttention(nn.Module):
    """Grouped-Query Full Attention with QK-Norm, RoPE, and Qwen4 Sigmoid output gate."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = config.head_dim
        self.dropout_p = config.dropout

        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.qk_norm else None
        self.g_proj = (
            nn.Linear(self.d_model, self.d_model, bias=False)
            if config.attn_output_gate
            else None
        )
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        b, t, _ = x.shape

        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # QK-Norm before RoPE (stabilizes attention logits)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        past_len = past_state[0].size(2) if past_state is not None else 0
        cos = rope_cos[past_len : past_len + t]
        sin = rope_sin[past_len : past_len + t]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_state is not None:
            k = torch.cat([past_state[0], k], dim=2)
            v = torch.cat([past_state[1], v], dim=2)
        next_state = (k, v) if use_cache else None

        k_rep = repeat_kv(k, self.n_rep)
        v_rep = repeat_kv(v, self.n_rep)

        # Exact 3-way SDPA causal masking (critical for KV Cache correctness!)
        drop_p = self.dropout_p if self.training else 0.0
        if past_len == 0:
            y = F.scaled_dot_product_attention(q, k_rep, v_rep, dropout_p=drop_p, is_causal=True)
        elif t == 1:
            y = F.scaled_dot_product_attention(q, k_rep, v_rep, dropout_p=0.0, is_causal=False)
        else:
            total_k = past_len + t
            q_pos = torch.arange(past_len, total_k, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_k, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos  # (T, past_len + T)
            y = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
            )

        y = y.transpose(1, 2).contiguous().view(b, t, self.d_model)

        # Qwen3.5 / Qwen4 Sigmoid output gate (mitigates attention sinks)
        if self.g_proj is not None:
            y = y * torch.sigmoid(self.g_proj(x))

        out = self.resid_dropout(self.o_proj(y))
        return out, next_state


# ---------------------------------------------------------------------------
# Feature 2: SwiGLU & Sparse MoE + Shared Expert + Aux-Loss-Free Balancing
# ---------------------------------------------------------------------------


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network: w_down(SiLU(w_gate(x)) * w_up(x))."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class SparseMoE(nn.Module):
    """Sparse Mixture-of-Experts with Shared Expert & Aux-Loss-Free load balancing.

    Uses stacked 3D expert weights for zero-loop batched `torch.bmm` during training/prefill
    and zero-sync active-only `einsum` during tiny single-token decoding.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_experts = config.n_routed_experts
        self.top_k = config.n_active_experts
        self.d_model = config.d_model
        self.expert_dim = config.moe_expert_dim
        self.bias_update_speed = config.moe_bias_update_speed

        self.router = nn.Linear(config.d_model, self.n_experts, bias=False)
        # Aux-loss-free dynamic bias (DeepSeek-V3 / Qwen4 style)
        self.register_buffer("expert_bias", torch.zeros(self.n_experts))

        # Stacked 3D routed expert weights: (E, D, d_ff) and (E, d_ff, D)
        self.w_gate = nn.Parameter(torch.empty(self.n_experts, config.d_model, self.expert_dim))
        self.w_up = nn.Parameter(torch.empty(self.n_experts, config.d_model, self.expert_dim))
        self.w_down = nn.Parameter(torch.empty(self.n_experts, self.expert_dim, config.d_model))
        self.dropout = nn.Dropout(config.dropout)

        self.shared_expert = SwiGLU(config.d_model, config.moe_shared_dim, config.dropout)

    def _forward_tiny(
        self, x_flat: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        """Zero-sync active-only einsum path for single-token / tiny inference (N <= 4)."""
        gate = torch.einsum("nd,nkdf->nkf", x_flat, self.w_gate[topk_idx])
        up = torch.einsum("nd,nkdf->nkf", x_flat, self.w_up[topk_idx])
        act = self.dropout(F.silu(gate) * up)
        exp_out = torch.einsum("nkf,nkfd->nkd", act, self.w_down[topk_idx])
        return (exp_out * topk_weights.unsqueeze(-1)).sum(dim=1)

    def _forward_grouped_mm(
        self,
        x_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-sync, 16-aligned static-shape CUDA grouped_mm path for SM80+ BF16."""
        n_tokens, d = x_flat.shape
        total_assign = n_tokens * self.top_k
        flat_e = topk_idx.reshape(-1)
        flat_w = topk_weights.reshape(-1, 1)
        flat_tok = torch.arange(n_tokens, device=x_flat.device).repeat_interleave(self.top_k)

        order = torch.argsort(flat_e)
        sorted_e = flat_e[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]

        # Each expert gets ((count + 16) // 16) * 16 rows: always >= 16 (no 0-token hang)
        # and always multiple of 16 (TMA/CUTLASS alignment), with static buffer upper bound.
        padded_counts = ((counts + 16) // 16) * 16
        offs = padded_counts.cumsum(0, dtype=torch.int32)
        orig_starts = F.pad(counts.cumsum(0)[:-1], (1, 0))
        pad_starts = F.pad(offs[:-1].to(torch.long), (1, 0))
        slot_in_expert = torch.arange(total_assign, device=x_flat.device) - orig_starts[sorted_e]
        dest_idx = pad_starts[sorted_e] + slot_in_expert

        buf_rows = total_assign + 16 * self.n_experts + 16
        buf = x_flat.new_zeros((buf_rows, d)).index_copy(0, dest_idx, x_flat[sorted_tok])

        w_gate = self.w_gate.to(x_flat.dtype)
        w_up = self.w_up.to(x_flat.dtype)
        w_down = self.w_down.to(x_flat.dtype)
        w_gu = torch.cat([w_gate, w_up], dim=-1)  # (E, D, 2*d_ff)

        gu = grouped_mm(buf, w_gu, offs=offs)
        gate, up = gu.chunk(2, dim=-1)
        act = self.dropout(F.silu(gate) * up)
        out_buf = grouped_mm(act, w_down, offs=offs)

        routed_out = x_flat.new_zeros((n_tokens, d)).index_add(
            0, sorted_tok, out_buf.index_select(0, dest_idx) * sorted_w
        )
        return routed_out

    def _forward_batched(
        self,
        x_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-loop batched torch.bmm path running all E experts simultaneously."""
        n_tokens, d = x_flat.shape
        flat_e = topk_idx.reshape(-1)
        flat_w = topk_weights.reshape(-1, 1)
        flat_tok = torch.arange(n_tokens, device=x_flat.device).repeat_interleave(self.top_k)

        order = torch.argsort(flat_e)
        sorted_e = flat_e[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]

        max_c = int(counts.max().item())
        starts = F.pad(counts.cumsum(0)[:-1], (1, 0))
        slot_pos = torch.arange(flat_e.numel(), device=x_flat.device) - starts[sorted_e]

        buf = x_flat.new_zeros((self.n_experts, max_c, d))
        buf[sorted_e, slot_pos] = x_flat[sorted_tok]

        w_gu = torch.cat([self.w_gate, self.w_up], dim=-1)
        gate, up = torch.bmm(buf, w_gu).chunk(2, dim=-1)
        out_buf = torch.bmm(self.dropout(F.silu(gate) * up), self.w_down)

        routed_out = x_flat.new_zeros((n_tokens, d))
        routed_out.index_add_(0, sorted_tok, out_buf[sorted_e, slot_pos] * sorted_w)
        return routed_out

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        x_flat = x.view(-1, d)
        n_tokens = x_flat.size(0)

        router_logits = self.router(x_flat)  # (N, E)
        probs = F.softmax(router_logits.float(), dim=-1)  # (N, E)

        # Select experts using bias-adjusted scores, but weight outputs with unbiased probs
        biased_scores = probs + self.expert_bias.unsqueeze(0)
        topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1).indices  # (N, K)
        topk_weights = probs.gather(-1, topk_idx)
        topk_weights = (
            topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        ).to(x.dtype)

        counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts)

        if n_tokens <= 4:
            routed_out = self._forward_tiny(x_flat, topk_idx, topk_weights)
        elif is_grouped_mm_available(x_flat.device, x_flat.dtype):
            routed_out = self._forward_grouped_mm(x_flat, topk_idx, topk_weights, counts)
        else:
            routed_out = self._forward_batched(x_flat, topk_idx, topk_weights, counts)

        load = counts.float() / max(1, n_tokens * self.top_k)
        # Update aux-loss-free bias ONLY during training (keeps eval() 100% deterministic)
        if self.training and self.bias_update_speed > 0.0:
            with torch.no_grad():
                target_load = 1.0 / self.n_experts
                delta = self.bias_update_speed * torch.sign(target_load - load)
                self.expert_bias.add_(delta).clamp_(-2.0, 2.0)

        # Light auxiliary balance loss (Switch-style)
        aux_loss = self.n_experts * (load * probs.mean(dim=0)).sum()

        # Combine routed experts + always-active shared expert
        out = routed_out.view(b, t, d) + self.shared_expert(x)
        return out, aux_loss


# ---------------------------------------------------------------------------
# Feature 3: Engram N-gram Conditional Memory Module
# ---------------------------------------------------------------------------


class EngramModule(nn.Module):
    """Lightweight N-gram (bigram + trigram) hashed lookup with context-gated fusion."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_buckets = config.engram_n_buckets
        self.d_model = config.d_model

        self.bigram_emb = nn.Embedding(self.n_buckets, config.engram_dim)
        self.trigram_emb = nn.Embedding(self.n_buckets, config.engram_dim)

        self.k_proj = nn.Linear(2 * config.engram_dim, config.d_model, bias=False)
        self.v_proj = nn.Linear(2 * config.engram_dim, config.d_model, bias=False)
        self.norm_q = RMSNorm(config.d_model, eps=config.norm_eps)
        self.norm_k = RMSNorm(config.d_model, eps=config.norm_eps)

    def forward(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        past_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, _ = input_ids.shape
        ids_i64 = input_ids.to(torch.int64)

        if past_tokens is None:
            prefix = torch.zeros(b, 2, device=input_ids.device, dtype=torch.int64)
        else:
            prefix = past_tokens.to(torch.int64)

        combined = torch.cat([prefix, ids_i64], dim=1)  # (B, T + 2)
        new_last_tokens = combined[:, -2:]  # exact 2-token history for next cached step

        id_m2 = combined[:, :-2]
        id_m1 = combined[:, 1:-1]
        id_0 = combined[:, 2:]

        # Deterministic prime polynomial hashing (identical across CPU/GPU)
        h2 = torch.remainder(id_m1 * 1315423911 + id_0 * 2654435761, self.n_buckets)
        h3 = torch.remainder(
            id_m2 * 73856093 + id_m1 * 19349663 + id_0 * 83492791, self.n_buckets
        )

        e = torch.cat([self.bigram_emb(h2), self.trigram_emb(h3)], dim=-1)  # (B, T, 2*engram_dim)
        k = self.norm_k(self.k_proj(e))
        v = self.v_proj(e)
        q = self.norm_q(hidden)

        gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model))
        return hidden + gate * v, new_last_tokens


# ---------------------------------------------------------------------------
# Transformer Block & Feature 4: Multi-Token Prediction (MTP) Head
# ---------------------------------------------------------------------------


class TransformerBlock(nn.Module):
    """Single hybrid layer: Pre-RMSNorm (DeltaNet or FullAttn) + Pre-RMSNorm (MoE or SwiGLU)."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_full_attn = config.is_full_attention_layer(layer_idx)

        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        if self.is_full_attn:
            self.mixer: nn.Module = GatedFullAttention(config)
        else:
            self.mixer = GatedDeltaNet(config)

        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.use_moe = config.use_moe
        if self.use_moe:
            self.ffn: nn.Module = SparseMoE(config)
        else:
            self.ffn = SwiGLU(config.d_model, config.d_ff, config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_state: Any = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Any, torch.Tensor | None]:
        h, next_state = self.mixer(
            self.attn_norm(x), rope_cos, rope_sin, past_state=past_state, use_cache=use_cache
        )
        x = x + h

        if self.use_moe:
            ffn_out, aux_loss = self.ffn(self.ffn_norm(x))
            x = x + ffn_out
            return x, next_state, aux_loss

        x = x + self.ffn(self.ffn_norm(x))
        return x, next_state, None


class MTPHead(nn.Module):
    """Lightweight Multi-Token Prediction head predicting token t+2 from (h_t, emb(x_{t+1}))."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm_h = RMSNorm(config.d_model, eps=config.norm_eps)
        self.norm_e = RMSNorm(config.d_model, eps=config.norm_eps)
        self.proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)

        mtp_cfg = copy.copy(config)
        mtp_cfg.attention_mode = "full"
        mtp_cfg.use_moe = False
        mtp_cfg.d_ff = max(config.moe_shared_dim, config.d_ff // 2)
        self.block = TransformerBlock(mtp_cfg, layer_idx=0)
        self.norm_out = RMSNorm(config.d_model, eps=config.norm_eps)

    def forward(
        self,
        h: torch.Tensor,
        next_embeds: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        fused = self.proj(torch.cat([self.norm_h(h), self.norm_e(next_embeds)], dim=-1))
        out, _, _ = self.block(fused, rope_cos, rope_sin, past_state=None, use_cache=False)
        return self.norm_out(out)


# ---------------------------------------------------------------------------
# Full Model: picolm
# ---------------------------------------------------------------------------


class PicoLM(nn.Module):
    """Complete picolm bilingual language model (Qwen4-style hybrid or dense baseline)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, idx) for idx in range(config.n_layers)]
        )
        self.engram = EngramModule(config) if config.use_engram else None
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.mtp_head = MTPHead(config) if config.use_mtp else None

        cos, sin = precompute_rope_freqs(config.head_dim, config.max_seq_len, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._last_loss_tensors: dict[str, torch.Tensor | float] = {}

        # Initialize weights cleanly, then apply special overrides and weight tying
        self.apply(self._init_weights)
        self._apply_special_inits()
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _apply_special_inits(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * self.config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(param, mean=0.0, std=resid_std)

        # Initialize stacked 3D SparseMoE expert weights cleanly
        for module in self.modules():
            if isinstance(module, SparseMoE):
                nn.init.normal_(module.w_gate, mean=0.0, std=0.02)
                nn.init.normal_(module.w_up, mean=0.0, std=0.02)
                nn.init.normal_(module.w_down, mean=0.0, std=resid_std)

        # Initialize GatedDeltaNet decay bias to +2.0 (alpha ~ 0.88, gentle decay)
        for module in self.modules():
            if isinstance(module, GatedDeltaNet) and module.a_proj.bias is not None:
                nn.init.constant_(module.a_proj.bias, 2.0)

        # Initialize Engram v_proj small so it starts near identity
        if self.engram is not None:
            nn.init.normal_(self.engram.v_proj.weight, mean=0.0, std=0.01)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Load state_dict, transparently upgrading legacy ModuleList SparseMoE weights if present."""
        if any(".ffn.experts.0.w_gate.weight" in k for k in state_dict):
            upgraded = dict(state_dict)
            for idx, layer in enumerate(self.layers):
                prefix = f"layers.{idx}.ffn"
                if f"{prefix}.experts.0.w_gate.weight" not in upgraded:
                    continue
                n_exp = self.config.n_routed_experts
                for proj in ("w_gate", "w_up", "w_down"):
                    mats = [
                        upgraded.pop(f"{prefix}.experts.{e}.{proj}.weight").transpose(0, 1)
                        for e in range(n_exp)
                    ]
                    upgraded[f"{prefix}.{proj}"] = torch.stack(mats, dim=0)
            state_dict = upgraded
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _compute_lm_loss(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        return_logits: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Compute LM cross-entropy, using Liger fused linear CE when logits are not needed."""
        if not return_logits and hidden.is_cuda and is_liger_ce_available():
            loss = liger_fused_linear_ce(hidden, self.lm_head.weight, targets)
            return None, loss

        logits = self.lm_head(hidden)
        valid = (targets != -100).sum().clamp_min(1)
        loss = (
            F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            / valid
        )
        return (logits if return_logits else None), loss

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_cache: ModelCache | None = None,
        use_cache: bool = False,
        return_logits: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, ModelCache | None]:
        _, t = input_ids.shape
        past_len = past_cache.seen_tokens if past_cache is not None else 0
        if past_len + t > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {past_len + t} exceeds max_seq_len {self.config.max_seq_len}"
            )

        x = self.tok_embeddings(input_ids)
        next_layer_states: list[Any] = []
        next_engram_tokens = past_cache.engram_tokens if past_cache is not None else None
        moe_aux_losses: list[torch.Tensor] = []

        for idx, layer in enumerate(self.layers):
            layer_past = past_cache.layer_states[idx] if past_cache is not None else None
            x, layer_next, aux_loss = layer(
                x, self.rope_cos, self.rope_sin, past_state=layer_past, use_cache=use_cache
            )
            if use_cache:
                next_layer_states.append(layer_next)
            if aux_loss is not None:
                moe_aux_losses.append(aux_loss)

            if self.engram is not None and idx == self.config.engram_layer_idx:
                x, next_engram_tokens = self.engram(x, input_ids, past_tokens=next_engram_tokens)

        h_backbone = x
        x = self.norm(h_backbone)

        logits: torch.Tensor | None = None
        loss: torch.Tensor | None = None
        if targets is None:
            logits = self.lm_head(x)
        else:
            logits, main_loss = self._compute_lm_loss(x, targets, return_logits=return_logits)

            total_loss = main_loss
            mtp_t: torch.Tensor | float = 0.0
            moe_t: torch.Tensor | float = 0.0

            # Multi-Token Prediction (t+2) auxiliary training loss (logits never returned)
            if self.mtp_head is not None and t >= 2 and self.config.mtp_loss_weight > 0.0:
                mtp_targets = targets[:, 1:]
                next_embeds = self.tok_embeddings(input_ids[:, 1:])
                h_mtp = self.mtp_head(
                    h_backbone[:, :-1], next_embeds, self.rope_cos, self.rope_sin
                )
                _, mtp_loss = self._compute_lm_loss(h_mtp, mtp_targets, return_logits=False)
                total_loss = total_loss + self.config.mtp_loss_weight * mtp_loss
                mtp_t = mtp_loss.detach()

            if moe_aux_losses and self.config.moe_aux_loss_weight > 0.0:
                moe_aux = torch.stack(moe_aux_losses).mean()
                total_loss = total_loss + self.config.moe_aux_loss_weight * moe_aux
                moe_t = moe_aux.detach()

            loss = total_loss
            self._last_loss_tensors = {
                "main": main_loss.detach(),
                "mtp": mtp_t,
                "moe_aux": moe_t,
            }

        present_cache = (
            ModelCache(
                layer_states=next_layer_states,
                engram_tokens=next_engram_tokens,
                seen_tokens=past_len + t,
            )
            if use_cache
            else None
        )
        return logits, loss, present_cache

    @property
    def last_loss_breakdown(self) -> dict[str, float]:
        """Convert detached loss breakdown tensors to Python floats on demand."""
        return {
            k: (float(v.item()) if isinstance(v, torch.Tensor) else float(v))
            for k, v in self._last_loss_tensors.items()
        }

    def count_parameters(self) -> dict[str, int]:
        """Return unique parameter counts: total, active (per token at inference), engram, mtp."""
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()

        engram_params = (
            sum(p.numel() for p in self.engram.parameters()) if self.engram is not None else 0
        )
        engram_table_params = (
            self.engram.bigram_emb.weight.numel() + self.engram.trigram_emb.weight.numel()
            if self.engram is not None
            else 0
        )
        mtp_params = (
            sum(p.numel() for p in self.mtp_head.parameters()) if self.mtp_head is not None else 0
        )

        # Inactive MoE expert params per token
        inactive_moe = 0
        if self.config.use_moe:
            n_inactive = self.config.n_routed_experts - self.config.n_active_experts
            for layer in self.layers:
                if isinstance(layer.ffn, SparseMoE):
                    per_expert = (
                        layer.ffn.w_gate[0].numel()
                        + layer.ffn.w_up[0].numel()
                        + layer.ffn.w_down[0].numel()
                    )
                    inactive_moe += n_inactive * per_expert

        # Active inference params exclude unused routed experts, MTP head, and Engram lookup tables
        active = total - inactive_moe - mtp_params - engram_table_params
        return {
            "total": total,
            "active": active,
            "engram": engram_params,
            "mtp": mtp_params,
        }

    def configure_optimizers(
        self,
        weight_decay: float,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.95),
        device_type: str = "cpu",
    ) -> torch.optim.AdamW:
        """Create AdamW optimizer with weight decay applied only to 2D+ tensors."""
        decay_params: list[nn.Parameter] = []
        nodecay_params: list[nn.Parameter] = []
        seen: set[int] = set()
        for p in self.parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.ndim >= 2:
                decay_params.append(p)
            else:
                nodecay_params.append(p)

        groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        use_fused = (
            device_type == "cuda"
            and "fused" in inspect.signature(torch.optim.AdamW).parameters
        )
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=use_fused)
