import os

# Run the Triton kernels through Triton's CPU interpreter when no GPU is present.
try:
    import torch

    if not torch.cuda.is_available():
        os.environ.setdefault("TRITON_INTERPRET", "1")
except ImportError:  # pragma: no cover
    pass

import pytest
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def tiny_llama_config(**kw):
    from transformers import LlamaConfig

    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
    )
    base.update(kw)
    return LlamaConfig(**base)


def make_hf_model(seed=0, **kw):
    from transformers import LlamaForCausalLM

    torch.manual_seed(seed)
    m = LlamaForCausalLM(tiny_llama_config(**kw)).to(DEVICE).eval()
    # random init has tiny weights -> near-uniform logits; sharpen them a bit so
    # greedy decoding is well-defined and not decided by fp noise.
    with torch.no_grad():
        m.lm_head.weight.mul_(20)
    return m


@pytest.fixture(params=["torch", "triton"])
def backend(request):
    from fasterserve import kernels

    kernels.set_backend(request.param)
    yield request.param
    kernels.set_backend(None)
