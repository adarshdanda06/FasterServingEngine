import pytest
import torch

from fasterserve.kernels import ops
from fasterserve.kernels.activation import silu_and_mul_triton
from fasterserve.kernels.matmul import matmul_triton
from fasterserve.kernels.paged_attention import paged_attention_decode_triton, write_kv_cache_triton
from fasterserve.kernels.rmsnorm import rmsnorm_triton
from fasterserve.quant.fp8 import quantize_fp8

from conftest import DEVICE


@pytest.mark.parametrize("with_residual", [False, True])
def test_rmsnorm(with_residual):
    torch.manual_seed(0)
    x = torch.randn(7, 96, device=DEVICE)
    r = torch.randn(7, 96, device=DEVICE) if with_residual else None
    w = torch.randn(96, device=DEVICE)
    y, r_out = rmsnorm_triton(x, w, 1e-6, r)
    y_ref, r_ref = ops.rmsnorm_ref(x, w, 1e-6, r)
    torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)
    if with_residual:
        torch.testing.assert_close(r_out, r_ref)


@pytest.mark.parametrize("M,N,K", [(1, 48, 64), (5, 33, 70), (37, 64, 96)])
@pytest.mark.parametrize("bias", [False, True])
def test_matmul(M, N, K, bias):
    torch.manual_seed(0)
    x = torch.randn(M, K, device=DEVICE)
    w = torch.randn(N, K, device=DEVICE)
    b = torch.randn(N, device=DEVICE) if bias else None
    torch.testing.assert_close(matmul_triton(x, w, None, b), ops.linear_ref(x, w, None, b), atol=1e-3, rtol=1e-3)


def test_matmul_fp8_weight():
    torch.manual_seed(0)
    x = torch.randn(4, 64, device=DEVICE)
    w = torch.randn(40, 64, device=DEVICE)
    q, s = quantize_fp8(w)
    try:
        y = matmul_triton(x, q, s)
    except Exception as e:  # the CPU interpreter may lack fp8 support
        pytest.skip(f"fp8 not supported by this triton backend: {e}")
    torch.testing.assert_close(y, ops.linear_ref(x, q, s), atol=1e-3, rtol=1e-3)


def test_silu_and_mul():
    x = torch.randn(3, 2 * 50, device=DEVICE)
    torch.testing.assert_close(silu_and_mul_triton(x), ops.silu_and_mul_ref(x), atol=1e-5, rtol=1e-5)


def _random_paged_cache(ctx_lens, num_blocks=32, bs=4, hkv=2, d=16):
    k_cache = torch.randn(num_blocks, bs, hkv, d, device=DEVICE)
    v_cache = torch.randn(num_blocks, bs, hkv, d, device=DEVICE)
    perm = torch.randperm(num_blocks).tolist()
    max_blocks = max((c + bs - 1) // bs for c in ctx_lens)
    tables = torch.zeros(len(ctx_lens), max_blocks, dtype=torch.int32)
    for i, c in enumerate(ctx_lens):
        n = (c + bs - 1) // bs
        tables[i, :n] = torch.tensor([perm.pop() for _ in range(n)], dtype=torch.int32)
    return k_cache, v_cache, tables.to(DEVICE)


def _dense_attention(q, k_cache, v_cache, tables, ctx_lens):
    """Gather each sequence's K/V contiguously and run plain softmax attention."""
    bs, hkv = k_cache.shape[1], k_cache.shape[2]
    outs = []
    for i, c in enumerate(ctx_lens):
        n = (c + bs - 1) // bs
        blocks = tables[i, :n].long()
        k = k_cache[blocks].flatten(0, 1)[:c].repeat_interleave(q.shape[1] // hkv, 1)  # [c, H, D]
        v = v_cache[blocks].flatten(0, 1)[:c].repeat_interleave(q.shape[1] // hkv, 1)
        s = torch.einsum("hd,chd->hc", q[i], k) * q.shape[-1] ** -0.5
        outs.append(torch.einsum("hc,chd->hd", s.softmax(-1), v))
    return torch.stack(outs)


@pytest.mark.parametrize("ctx_lens", [[1], [5, 13, 4], [16, 3, 9, 1]])
def test_paged_attention_decode(ctx_lens):
    torch.manual_seed(0)
    k_cache, v_cache, tables = _random_paged_cache(ctx_lens)
    q = torch.randn(len(ctx_lens), 4, 16, device=DEVICE)
    lens = torch.tensor(ctx_lens, dtype=torch.int32, device=DEVICE)
    ref = _dense_attention(q, k_cache, v_cache, tables, ctx_lens)
    scale = 16**-0.5
    torch.testing.assert_close(ops.paged_attention_decode_ref(q, k_cache, v_cache, tables, lens, scale), ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(paged_attention_decode_triton(q, k_cache, v_cache, tables, lens, scale), ref, atol=1e-4, rtol=1e-4)


def test_write_kv_cache():
    k_cache = torch.zeros(4, 4, 2, 8, device=DEVICE)
    v_cache = torch.zeros_like(k_cache)
    k = torch.randn(3, 2, 8, device=DEVICE)
    v = torch.randn(3, 2, 8, device=DEVICE)
    slots = torch.tensor([13, 2, 7], device=DEVICE)
    write_kv_cache_triton(k, v, k_cache, v_cache, slots)
    kr, vr = torch.zeros_like(k_cache), torch.zeros_like(v_cache)
    ops.write_kv_cache_ref(k, v, kr, vr, slots)
    torch.testing.assert_close(k_cache, kr)
    torch.testing.assert_close(v_cache, vr)
