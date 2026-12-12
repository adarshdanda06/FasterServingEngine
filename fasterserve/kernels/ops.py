"""Backend-dispatching ops plus the PyTorch reference implementations."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import HAS_TRITON, use_triton

if HAS_TRITON:
    from .activation import silu_and_mul_triton
    from .matmul import matmul_triton
    from .paged_attention import paged_attention_decode_triton, write_kv_cache_triton
    from .rmsnorm import rmsnorm_triton


# --------------------------------------------------------------------------- #
# Reference (unfused) implementations                                          #
# --------------------------------------------------------------------------- #
def rmsnorm_ref(x, weight, eps, residual=None):
    if residual is not None:
        x = x + residual
        residual = x
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype), residual


def linear_ref(x, weight, scale=None, bias=None):
    if weight.dtype != x.dtype:  # FP8 weight: dequantise on the fly
        w = weight.to(x.dtype)
        y = F.linear(x, w)
        y = y * scale.to(x.dtype)
        return y + bias if bias is not None else y
    y = F.linear(x, weight, bias)
    if scale is not None:
        y = y * scale.to(x.dtype)
    return y


def silu_and_mul_ref(x):
    g, u = x.chunk(2, dim=-1)
    return F.silu(g) * u


def write_kv_cache_ref(k, v, k_cache, v_cache, slot_mapping):
    nb, bs, h, d = k_cache.shape
    k_cache.view(nb * bs, h, d).index_copy_(0, slot_mapping, k)
    v_cache.view(nb * bs, h, d).index_copy_(0, slot_mapping, v)


def paged_attention_decode_ref(q, k_cache, v_cache, block_tables, ctx_lens, scale):
    """Naive batched decode: gather every sequence's blocks, pad to the longest,
    and run masked attention in fp32."""
    B, H, D = q.shape
    _, bs, Hkv, _ = k_cache.shape
    max_blocks = block_tables.shape[1]
    k = k_cache[block_tables.long()].reshape(B, max_blocks * bs, Hkv, D)
    v = v_cache[block_tables.long()].reshape(B, max_blocks * bs, Hkv, D)
    g = H // Hkv
    k = k.repeat_interleave(g, dim=2).float()  # [B, L, H, D]
    v = v.repeat_interleave(g, dim=2).float()
    s = torch.einsum("bhd,blhd->bhl", q.float() * scale, k)
    pos = torch.arange(max_blocks * bs, device=q.device)
    s = s.masked_fill(pos[None, None, :] >= ctx_lens[:, None, None], float("-inf"))
    p = torch.softmax(s, dim=-1)
    return torch.einsum("bhl,blhd->bhd", p, v).to(q.dtype)


# --------------------------------------------------------------------------- #
# Dispatch                                                                     #
# --------------------------------------------------------------------------- #
def rmsnorm(x, weight, eps, residual=None):
    if use_triton(x):
        return rmsnorm_triton(x, weight, eps, residual)
    return rmsnorm_ref(x, weight, eps, residual)


def linear(x, weight, scale=None, bias=None):
    if use_triton(x):
        return matmul_triton(x, weight, scale, bias)
    return linear_ref(x, weight, scale, bias)


def silu_and_mul(x):
    if use_triton(x):
        return silu_and_mul_triton(x)
    return silu_and_mul_ref(x)


def write_kv_cache(k, v, k_cache, v_cache, slot_mapping):
    if use_triton(k):
        return write_kv_cache_triton(k, v, k_cache, v_cache, slot_mapping)
    return write_kv_cache_ref(k, v, k_cache, v_cache, slot_mapping)


def paged_attention_decode(q, k_cache, v_cache, block_tables, ctx_lens, scale):
    if use_triton(q):
        return paged_attention_decode_triton(q, k_cache, v_cache, block_tables, ctx_lens, scale)
    return paged_attention_decode_ref(q, k_cache, v_cache, block_tables, ctx_lens, scale)
