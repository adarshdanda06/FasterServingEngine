import pytest
import torch

from fasterserve import EngineConfig, LLMEngine, SamplingParams, SpeculativeDecoder
from fasterserve.model.loader import from_hf_model

from conftest import make_hf_model

PROMPTS = [[5, 6, 7], [1] * 9, [100, 3, 3, 9, 27, 81]]


def _reference(hf, n):
    eng = LLMEngine(from_hf_model(hf), config=EngineConfig(block_size=4, num_kv_blocks=128))
    return [o.output_token_ids for o in eng.generate(PROMPTS, SamplingParams(temperature=0, max_tokens=n, ignore_eos=True))]


@pytest.mark.parametrize("k", [1, 3, 5])
def test_greedy_speculative_is_exact(backend, k):
    target = make_hf_model(seed=0)
    draft = make_hf_model(seed=1, num_hidden_layers=1)
    ref = _reference(target, 17)
    dec = SpeculativeDecoder(from_hf_model(target), from_hf_model(draft), k, block_size=4, target_blocks=128, draft_blocks=128)
    out, stats = dec.generate(PROMPTS, SamplingParams(temperature=0, max_tokens=17, ignore_eos=True))
    assert out == ref
    assert stats.generated == 17 * len(PROMPTS)
    assert dec.target.block_manager.num_free_blocks == 128
    assert dec.draft.block_manager.num_free_blocks == 128


def test_self_draft_accepts_everything():
    target = make_hf_model(seed=0)
    dec = SpeculativeDecoder(from_hf_model(target), from_hf_model(target), 4, block_size=4, target_blocks=128, draft_blocks=128)
    out, stats = dec.generate(PROMPTS, SamplingParams(temperature=0, max_tokens=21, ignore_eos=True))
    assert out == _reference(target, 21)
    assert stats.acceptance_rate == 1.0
    assert stats.tokens_per_round == pytest.approx(5.0, rel=0.25)


def test_sampling_preserves_target_distribution():
    """With a tiny vocab, the empirical next-token distribution of speculative
    sampling must match the target's own distribution."""
    from fasterserve import kernels

    kernels.set_backend("torch")
    target = make_hf_model(seed=0, vocab_size=8)
    draft = make_hf_model(seed=3, vocab_size=8, num_hidden_layers=1)
    with torch.no_grad():
        target.lm_head.weight.div_(10)  # soften so the distribution is non-trivial
    prompt = [1, 2, 3]
    with torch.no_grad():
        logits = target(torch.tensor([prompt + [0]])).logits[0]
    n = 3000
    dec = SpeculativeDecoder(from_hf_model(target), from_hf_model(draft), 2, block_size=4, target_blocks=2048, draft_blocks=2048, seed=7)
    # Token 1 comes from the plain target prefill; token 2 is the first one that
    # goes through draft proposal + rejection sampling. Its marginal must equal
    # sum_t p(t | ctx) * p(. | ctx + [t]).
    out = []
    for _ in range(n // 500):
        o, _ = dec.generate([prompt + [0]] * 500, SamplingParams(temperature=1.0, max_tokens=2, ignore_eos=True))
        out += o
    expected = logits[-1].softmax(-1)
    first = torch.bincount(torch.tensor([o[0] for o in out]), minlength=8).float() / n
    assert (first - expected).abs().max() < 0.04
    probs_after = {}
    with torch.no_grad():
        for t in range(8):
            probs_after[t] = target(torch.tensor([prompt + [0, t]])).logits[0, -1].softmax(-1)
    exp2 = sum(expected[t] * probs_after[t] for t in range(8))
    second = torch.bincount(torch.tensor([o[1] for o in out]), minlength=8).float() / n
    assert (second - exp2).abs().max() < 0.04
    kernels.set_backend(None)
