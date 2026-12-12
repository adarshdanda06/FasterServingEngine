import torch

from fasterserve.model.loader import from_hf_model
from fasterserve.model_runner import BatchItem, ModelRunner
from fasterserve.quant.fp8 import FP8_DTYPE, dequantize_fp8, quantize_fp8, quantize_model_fp8, weight_bytes

from conftest import make_hf_model


def test_quantize_roundtrip_error():
    torch.manual_seed(0)
    w = torch.randn(256, 512) * torch.rand(256, 1) * 3
    q, s = quantize_fp8(w)
    assert q.dtype == FP8_DTYPE and s.shape == (256,)
    rel = (dequantize_fp8(q, s, torch.float32) - w).norm() / w.norm()
    assert rel < 0.04  # E4M3 has a 3-bit mantissa: ~2-3% relative error


def test_fp8_model_close_and_smaller(backend):
    hf = make_hf_model()
    ref_model = from_hf_model(hf)
    q_model = quantize_model_fp8(from_hf_model(hf))
    assert q_model.layers[0].self_attn.qkv_proj.weight.dtype == FP8_DTYPE
    assert q_model.lm_head.weight.dtype != FP8_DTYPE
    assert weight_bytes(q_model) < weight_bytes(ref_model)

    prompt = [list(range(1, 30))]
    outs = []
    for m in (ref_model, q_model):
        r = ModelRunner(m, block_size=4, num_blocks=32)
        outs.append(r.run([BatchItem(0, prompt[0], 0, num_logits=len(prompt[0]))]))
    lp_ref, lp_q = outs[0].log_softmax(-1), outs[1].log_softmax(-1)
    kl = (lp_ref.exp() * (lp_ref - lp_q)).sum(-1).mean()
    assert kl < 0.05
