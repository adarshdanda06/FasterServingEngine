"""Fused (residual-add +) RMSNorm Triton kernel.

One program normalises one row. When a residual is given the kernel computes
``h = x + residual``, writes ``h`` back as the new residual stream and returns
``rmsnorm(h) * weight`` - one read of each input and one write of each output,
instead of the three round-trips to HBM the unfused PyTorch version needs.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(
    X,
    R,
    W,
    Y,
    R_OUT,
    stride_x,
    stride_r,
    stride_y,
    stride_ro,
    N,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        r = tl.load(R + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        x = x + r
        tl.store(R_OUT + row * stride_ro + cols, x.to(R_OUT.dtype.element_ty), mask=mask)
    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd * w
    tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask=mask)


def rmsnorm_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    M, N = x2.shape
    y = torch.empty_like(x2)
    if residual is not None:
        r2 = residual.reshape(-1, N)
        r_out = torch.empty_like(x2)
    else:
        r2 = x2
        r_out = y
    BLOCK_N = triton.next_power_of_2(N)
    num_warps = min(max(BLOCK_N // 256, 1), 16)
    _rmsnorm_kernel[(M,)](
        x2,
        r2,
        weight,
        y,
        r_out,
        x2.stride(0),
        r2.stride(0),
        y.stride(0),
        r_out.stride(0),
        N,
        eps,
        HAS_RESIDUAL=residual is not None,
        BLOCK_N=BLOCK_N,
        num_warps=num_warps,
    )
    if residual is not None:
        return y.view(shape), r_out.view(shape)
    return y.view(shape), None
