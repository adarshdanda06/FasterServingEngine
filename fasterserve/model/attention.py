"""Attention over the paged KV cache.

Every forward pass is described by :class:`AttentionMetadata`: a batch of
sequences, each contributing ``q_len`` new tokens on top of ``ctx_len - q_len``
tokens that are already in the cache. This single formulation covers:

* prefill        (``q_len == ctx_len``),
* decode         (``q_len == 1``)        -> Triton paged-attention kernel,
* chunked extend (``1 < q_len < ctx_len``), used by speculative verification
  and by re-prefill of preempted sequences.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .. import kernels


@dataclass
class AttentionMetadata:
    slot_mapping: torch.Tensor  # [T] int64 flat cache slots for the new tokens
    block_tables: torch.Tensor  # [B, max_blocks] int32
    ctx_lens: torch.Tensor  # [B] int32, cached + new tokens per sequence
    q_lens_cpu: list[int]
    ctx_lens_cpu: list[int]
    is_decode: bool

    @property
    def num_seqs(self) -> int:
        return len(self.q_lens_cpu)


def paged_attention(
    q: torch.Tensor,  # [T, H, D]
    k: torch.Tensor,  # [T, Hkv, D] (already written to the cache)
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    meta: AttentionMetadata,
    scale: float,
) -> torch.Tensor:
    if meta.is_decode:
        return kernels.paged_attention_decode(q, k_cache, v_cache, meta.block_tables, meta.ctx_lens, scale)

    H, Hkv = q.shape[1], k.shape[1]
    groups = H // Hkv
    block_size = k_cache.shape[1]
    out = torch.empty_like(q)
    start = 0
    for i, (q_len, ctx_len) in enumerate(zip(meta.q_lens_cpu, meta.ctx_lens_cpu)):
        qi = q[start : start + q_len].transpose(0, 1)  # [H, q, D]
        if q_len == ctx_len:
            # Pure prefill: K/V are exactly the new tokens.
            ki = k[start : start + q_len]
            vi = v[start : start + q_len]
            mask = None
            causal = True
        else:
            n_blocks = (ctx_len + block_size - 1) // block_size
            blocks = meta.block_tables[i, :n_blocks].long()
            ki = k_cache[blocks].flatten(0, 1)[:ctx_len]
            vi = v_cache[blocks].flatten(0, 1)[:ctx_len]
            q_pos = torch.arange(ctx_len - q_len, ctx_len, device=q.device)
            mask = torch.arange(ctx_len, device=q.device)[None, :] <= q_pos[:, None]
            causal = False
        ki = ki.transpose(0, 1)
        vi = vi.transpose(0, 1)
        if groups > 1:
            ki = ki.repeat_interleave(groups, dim=0)
            vi = vi.repeat_interleave(groups, dim=0)
        o = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, is_causal=causal, scale=scale)
        out[start : start + q_len] = o.transpose(0, 1)
        start += q_len
    return out
