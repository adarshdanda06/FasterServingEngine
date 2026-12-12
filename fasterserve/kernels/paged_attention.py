"""Paged-attention decode kernel and fused KV-cache write.

KV cache layout (per layer)::

    k_cache, v_cache : [num_blocks, block_size, num_kv_heads, head_dim]

A sequence's tokens live in the (non-contiguous) physical blocks listed in its
row of ``block_tables``. The decode kernel runs one program per
(sequence, query head), walks the sequence's block table, and computes
attention with an online (flash-style) softmax, so the full context is never
materialised and no padding to the longest sequence in the batch is needed.
Grouped-query attention is handled by mapping each query head to its KV head.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attn_decode_kernel(
    Q,
    K_cache,
    V_cache,
    Block_tables,
    Ctx_lens,
    Out,
    scale,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_vb,
    stride_vt,
    stride_vh,
    stride_bt,
    stride_ob,
    stride_oh,
    QUERIES_PER_KV: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PADDED_D: tl.constexpr,
):
    seq = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // QUERIES_PER_KV

    ctx_len = tl.load(Ctx_lens + seq)
    d = tl.arange(0, PADDED_D)
    d_mask = d < HEAD_DIM
    t = tl.arange(0, BLOCK_SIZE)

    q = tl.load(Q + seq * stride_qb + head * stride_qh + d, mask=d_mask, other=0.0).to(tl.float32)
    q = q * scale

    m_i = tl.full([1], float("-inf"), tl.float32)
    l_i = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([PADDED_D], dtype=tl.float32)

    num_blocks = tl.cdiv(ctx_len, BLOCK_SIZE)
    for i in range(0, num_blocks):
        block = tl.load(Block_tables + seq * stride_bt + i).to(tl.int64)
        tok_mask = (i * BLOCK_SIZE + t) < ctx_len
        kv_mask = tok_mask[:, None] & d_mask[None, :]

        k = tl.load(
            K_cache + block * stride_kb + t[:, None] * stride_kt + kv_head * stride_kh + d[None, :],
            mask=kv_mask,
            other=0.0,
        ).to(tl.float32)
        s = tl.sum(k * q[None, :], axis=1)
        s = tl.where(tok_mask, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        v = tl.load(
            V_cache + block * stride_vb + t[:, None] * stride_vt + kv_head * stride_vh + d[None, :],
            mask=kv_mask,
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    out = acc / l_i
    tl.store(Out + seq * stride_ob + head * stride_oh + d, out.to(Out.dtype.element_ty), mask=d_mask)


def paged_attention_decode_triton(
    q: torch.Tensor,  # [B, H, D]
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,  # [B, max_blocks] int32
    ctx_lens: torch.Tensor,  # [B] int32
    scale: float,
) -> torch.Tensor:
    B, H, D = q.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    out = torch.empty_like(q)
    _paged_attn_decode_kernel[(B, H)](
        q,
        k_cache,
        v_cache,
        block_tables,
        ctx_lens,
        out,
        scale,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        block_tables.stride(0),
        out.stride(0),
        out.stride(1),
        QUERIES_PER_KV=H // num_kv_heads,
        BLOCK_SIZE=block_size,
        HEAD_DIM=D,
        PADDED_D=triton.next_power_of_2(D),
        num_warps=4 if D <= 128 else 8,
    )
    return out


@triton.jit
def _write_kv_kernel(
    K,
    V,
    K_cache,
    V_cache,
    Slots,
    stride_kt,
    stride_vt,
    ROW: tl.constexpr,
    PADDED_ROW: tl.constexpr,
):
    tok = tl.program_id(0)
    slot = tl.load(Slots + tok).to(tl.int64)
    offs = tl.arange(0, PADDED_ROW)
    mask = offs < ROW
    k = tl.load(K + tok * stride_kt + offs, mask=mask)
    v = tl.load(V + tok * stride_vt + offs, mask=mask)
    tl.store(K_cache + slot * ROW + offs, k, mask=mask)
    tl.store(V_cache + slot * ROW + offs, v, mask=mask)


def write_kv_cache_triton(k, v, k_cache, v_cache, slot_mapping) -> None:
    """Scatter ``k, v [T, Hkv, D]`` into the cache at flat ``slot_mapping[T]``."""
    T = k.shape[0]
    row = k.shape[1] * k.shape[2]
    k2 = k.reshape(T, row)
    v2 = v.reshape(T, row)
    _write_kv_kernel[(T,)](
        k2,
        v2,
        k_cache,
        v_cache,
        slot_mapping,
        k2.stride(0),
        v2.stride(0),
        ROW=row,
        PADDED_ROW=triton.next_power_of_2(row),
    )
