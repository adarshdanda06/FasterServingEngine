"""Fused SwiGLU activation: ``silu(gate) * up`` from a packed ``[.., 2*I]`` tensor."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _silu_and_mul_kernel(X, Y, stride_x, stride_y, I, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < I
    g = tl.load(X + row * stride_x + col, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(X + row * stride_x + I + col, mask=mask, other=0.0).to(tl.float32)
    y = g * tl.sigmoid(g) * u
    tl.store(Y + row * stride_y + col, y.to(Y.dtype.element_ty), mask=mask)


def silu_and_mul_triton(x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    M, two_i = x2.shape
    inter = two_i // 2
    y = torch.empty((M, inter), device=x.device, dtype=x.dtype)
    BLOCK = 1024
    _silu_and_mul_kernel[(M, triton.cdiv(inter, BLOCK))](x2, y, x2.stride(0), y.stride(0), inter, BLOCK=BLOCK)
    return y.view(*shape[:-1], inter)
