"""Optional high-performance CUDA/Triton kernels with automatic pure-PyTorch fallback.

Provides 3 drop-in accelerators that preserve exact parameter names, checkpoint
compatibility, and mathematical equivalence with the pure-PyTorch reference:
  1. `flash-linear-attention` (`fla`) Triton fused Gated DeltaNet (`chunk_gated_delta_rule`)
  2. PyTorch native CUDA SM80+ `grouped_mm` for zero-sync, zero-padding SparseMoE
  3. `liger-kernel` fused linear cross-entropy (`LigerFusedLinearCrossEntropyLoss`)

Environment switches (set to "1" to disable an individual kernel for A/B testing):
  - PICOLM_DISABLE_FLA=1
  - PICOLM_DISABLE_GROUPED_MM=1
  - PICOLM_DISABLE_LIGER_CE=1
"""

from __future__ import annotations

import inspect
import os
from typing import Any, Callable

import torch
import torch.nn.functional as F


def _compiler_disable(fn: Callable[..., Any]) -> Callable[..., Any]:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "disable"):
        return compiler.disable(fn)
    return fn


# ---------------------------------------------------------------------------
# 1. Flash Linear Attention (FLA) Triton Gated DeltaNet
# ---------------------------------------------------------------------------

_FLA_CHECKED = False
_FLA_FN: Callable[..., Any] | None = None
_FLA_PARAMS: set[str] = set()


def _load_fla() -> Callable[..., Any] | None:
    global _FLA_CHECKED, _FLA_FN, _FLA_PARAMS
    if _FLA_CHECKED:
        return _FLA_FN
    _FLA_CHECKED = True
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # type: ignore[import-not-found]

        _FLA_FN = chunk_gated_delta_rule
        _FLA_PARAMS = set(inspect.signature(chunk_gated_delta_rule).parameters.keys())
    except Exception:
        _FLA_FN = None
        _FLA_PARAMS = set()
    return _FLA_FN


def is_fla_deltanet_available() -> bool:
    if os.environ.get("PICOLM_DISABLE_FLA") == "1":
        return False
    if not torch.cuda.is_available():
        return False
    return _load_fla() is not None


@_compiler_disable
def fla_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run FLA Triton `chunk_gated_delta_rule` in (B, T, H, D) layout with scale=1.0."""
    fn = _load_fla()
    assert fn is not None, "fla chunk_gated_delta_rule is not available"

    kwargs: dict[str, Any] = {
        "q": q,
        "k": k,
        "v": v,
        "g": log_alpha,
        "beta": beta,
        "scale": 1.0,
        "initial_state": initial_state,
        "output_final_state": output_final_state,
    }
    if "use_qk_l2norm_in_kernel" in _FLA_PARAMS:
        kwargs["use_qk_l2norm_in_kernel"] = True
    else:
        kwargs["q"] = F.normalize(q.float(), p=2, dim=-1).to(q.dtype)
        kwargs["k"] = F.normalize(k.float(), p=2, dim=-1).to(k.dtype)
    if "head_first" in _FLA_PARAMS:
        kwargs["head_first"] = False

    return fn(**kwargs)


# ---------------------------------------------------------------------------
# 2. Native PyTorch CUDA SM80+ Grouped GEMM for SparseMoE
# ---------------------------------------------------------------------------

_GROUPED_MM_OP: Callable[..., Any] | None = getattr(F, "grouped_mm", None) or getattr(
    torch, "_grouped_mm", None
)
_GROUPED_MM_PROBE_CACHE: dict[int, bool] = {}


def is_grouped_mm_available(device: torch.device, dtype: torch.dtype) -> bool:
    if os.environ.get("PICOLM_DISABLE_GROUPED_MM") == "1":
        return False
    if _GROUPED_MM_OP is None or device.type != "cuda" or dtype != torch.bfloat16:
        return False

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _GROUPED_MM_PROBE_CACHE.get(dev_idx)
    if cached is not None:
        return cached

    ok = False
    try:
        major, _ = torch.cuda.get_device_capability(dev_idx)
        if major >= 8:
            # One-time forward + backward probe with static 16-aligned offs
            with torch.enable_grad():
                a = torch.randn(64, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
                b = torch.randn(2, 64, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
                offs = torch.tensor([16, 32], device=device, dtype=torch.int32)
                out = _GROUPED_MM_OP(a, b, offs=offs)
                out[:32].sum().backward()
            ok = a.grad is not None and b.grad is not None
    except Exception:
        ok = False

    _GROUPED_MM_PROBE_CACHE[dev_idx] = ok
    return ok


def grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    assert _GROUPED_MM_OP is not None, "grouped_mm op is not available"
    return _GROUPED_MM_OP(mat_a, mat_b, offs=offs)


# ---------------------------------------------------------------------------
# 3. Liger Fused Linear Cross-Entropy
# ---------------------------------------------------------------------------

_LIGER_CE_CHECKED = False
_LIGER_CE_FN: Any = None


def _load_liger_ce() -> Any:
    global _LIGER_CE_CHECKED, _LIGER_CE_FN
    if _LIGER_CE_CHECKED:
        return _LIGER_CE_FN
    _LIGER_CE_CHECKED = True
    try:
        from liger_kernel.transformers import (  # type: ignore[import-not-found]
            LigerFusedLinearCrossEntropyLoss,
        )

        _LIGER_CE_FN = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="mean")
    except Exception:
        _LIGER_CE_FN = None
    return _LIGER_CE_FN


def is_liger_ce_available() -> bool:
    if os.environ.get("PICOLM_DISABLE_LIGER_CE") == "1":
        return False
    if not torch.cuda.is_available():
        return False
    return _load_liger_ce() is not None


@_compiler_disable
def liger_fused_linear_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Compute cross-entropy directly from hidden states & lm_head weight without materializing logits."""
    loss_fn = _load_liger_ce()
    assert loss_fn is not None, "LigerFusedLinearCrossEntropyLoss is not available"
    h_2d = hidden.reshape(-1, hidden.size(-1))
    t_1d = targets.reshape(-1)
    w = weight if weight.dtype == h_2d.dtype else weight.to(h_2d.dtype)
    return loss_fn(w, h_2d, t_1d)


def describe_active_kernels(device: torch.device, dtype: torch.dtype) -> str:
    """Return a concise one-line status string of active GPU fast kernels."""
    if device.type != "cuda":
        return "fla_deltanet=OFF, grouped_mm_moe=OFF, liger_ce=OFF (non-CUDA)"
    fla_s = "ON" if is_fla_deltanet_available() else "OFF"
    gmm_s = "ON" if is_grouped_mm_available(device, dtype) else "OFF"
    liger_s = "ON" if is_liger_ce_available() else "OFF"
    return f"fla_deltanet={fla_s}, grouped_mm_moe={gmm_s}, liger_ce={liger_s}"
