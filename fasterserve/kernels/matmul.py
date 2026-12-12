"""Tiled Triton matmul ``y = x @ W^T (* scale) (+ bias)``.

``W`` may be stored in bf16/fp16 or in FP8 (E4M3). FP8 tiles are up-cast to
the activation dtype in registers right before ``tl.dot``, and the
per-output-channel dequantisation scale and the bias are applied in the
epilogue, so FP8 weights are never materialised in high precision in HBM.
This halves the weight bytes streamed per decode step, which is what bounds
decode latency.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import TRITON_INTERPRET


def _configs():
    if TRITON_INTERPRET:
        return [triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8})]
    cfgs = []
    for bm, bn, bk, w, s in [
        (16, 64, 128, 4, 4),  # decode: tiny M, stream weights
        (16, 128, 64, 4, 4),
        (32, 64, 128, 4, 4),
        (64, 128, 64, 4, 3),
        (128, 128, 32, 4, 3),
        (128, 128, 64, 8, 3),
        (128, 256, 64, 8, 3),
    ]:
        cfgs.append(
            triton.Config(
                {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8},
                num_warps=w,
                num_stages=s,
            )
        )
    return cfgs


def _m_bucket(M: int) -> int:
    # Autotune on a bucketed M so every decode batch size doesn't retune.
    return triton.next_power_of_2(M) if M <= 256 else 512


@triton.autotune(configs=_configs(), key=["M_BUCKET", "N", "K"])
@triton.jit
def _matmul_kernel(
    A,
    B,
    C,
    Scale,
    Bias,
    M,
    N,
    K,
    M_BUCKET,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    HAS_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    # Grouped ordering for better L2 reuse.
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)
        b = b.to(a.dtype)  # FP8 -> activation dtype, in registers
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    n_mask = offs_n < N
    if HAS_SCALE:
        s = tl.load(Scale + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc * s[None, :]
    if HAS_BIAS:
        bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]
    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=(offs_m[:, None] < M) & n_mask[None, :])


def matmul_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x [..., K] @ weight[N, K]^T`` with optional per-row ``scale[N]``/``bias[N]``."""
    shape = x.shape
    a = x.reshape(-1, shape[-1])
    M, K = a.shape
    N = weight.shape[0]
    c = torch.empty((M, N), device=x.device, dtype=x.dtype)
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)  # noqa: E731
    _matmul_kernel[grid](
        a,
        weight,
        c,
        scale if scale is not None else c,
        bias if bias is not None else c,
        M,
        N,
        K,
        _m_bucket(M),
        a.stride(0),
        a.stride(1),
        weight.stride(0),
        weight.stride(1),
        c.stride(0),
        c.stride(1),
        HAS_SCALE=scale is not None,
        HAS_BIAS=bias is not None,
    )
    return c.view(*shape[:-1], N)
