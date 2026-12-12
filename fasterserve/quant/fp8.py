"""Weight-only FP8 (E4M3) quantisation.

Each output channel (row of a ``[out, in]`` weight) gets its own scale
``s = max|w_row| / 448`` so the row fits FP8 E4M3's dynamic range.
Activations stay in bf16/fp16; the Triton matmul dequantises FP8 tiles in
registers and applies ``s`` in the epilogue.

Embeddings and the LM head are kept in high precision by default since they
are the most quantisation-sensitive layers; every other linear (q/k/v/o and
the MLP) is quantised, which is ~90% of the parameters of a typical 1-8B
model and roughly halves their memory.
"""

from __future__ import annotations

import torch
import torch.nn as nn

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8_DTYPE).max  # 448.0


@torch.no_grad()
def quantize_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(w_fp8 [out, in], scale [out] fp32)`` with ``w ~= w_fp8 * scale[:, None]``."""
    w = weight.float()
    amax = w.abs().amax(dim=1).clamp(min=1e-12)
    scale = amax / FP8_MAX
    q = (w / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return q.contiguous(), scale.contiguous()


def dequantize_fp8(q: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    return (q.float() * scale[:, None]).to(dtype)


@torch.no_grad()
def quantize_model_fp8(model: nn.Module, skip: tuple[str, ...] = ("lm_head",)) -> nn.Module:
    """Quantise every :class:`fasterserve.model.layers.Linear` in-place."""
    from ..model.layers import Linear

    for name, mod in model.named_modules():
        if isinstance(mod, Linear) and not any(s in name for s in skip):
            mod.quantize_fp8()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


def weight_bytes(model: nn.Module) -> int:
    seen = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        total += t.numel() * t.element_size()
    return total
