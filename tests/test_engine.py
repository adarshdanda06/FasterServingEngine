import torch

from fasterserve import EngineConfig, LLMEngine, SamplingParams
from fasterserve.model.loader import from_hf_model

from conftest import make_hf_model


def hf_greedy(hf, prompt, n):
    out = hf.generate(torch.tensor([prompt], device=hf.device), max_new_tokens=n, min_new_tokens=n, do_sample=False)
    return out[0, len(prompt):].tolist()


PROMPTS = [[5, 6, 7], [1] * 11, [100, 3, 3, 9, 27], [64], list(range(20, 40))]
LENS = [12, 5, 20, 9, 7]


def _generate(engine):
    params = [SamplingParams(temperature=0, max_tokens=n, ignore_eos=True) for n in LENS]
    return [o.output_token_ids for o in engine.generate(PROMPTS, params)]


def test_continuous_batching_greedy_matches_hf(backend):
    hf = make_hf_model()
    engine = LLMEngine(from_hf_model(hf), config=EngineConfig(block_size=4, num_kv_blocks=128, kernel_backend=backend))
    outs = _generate(engine)
    for p, n, o in zip(PROMPTS, LENS, outs):
        assert o == hf_greedy(hf, p, n)
    assert engine.runner.block_manager.num_free_blocks == 128  # everything freed


def test_preemption_under_memory_pressure(backend):
    hf = make_hf_model()
    ample = _generate(LLMEngine(from_hf_model(hf), config=EngineConfig(block_size=4, num_kv_blocks=128, kernel_backend=backend)))
    # 12 blocks x 4 slots = 48 tokens of cache for ~110 tokens of work
    tight = LLMEngine(from_hf_model(hf), config=EngineConfig(block_size=4, num_kv_blocks=12, kernel_backend=backend))
    seqs = [tight.add_request(p, SamplingParams(temperature=0, max_tokens=n, ignore_eos=True)) for p, n in zip(PROMPTS, LENS)]
    while tight.has_unfinished():
        tight.step()
    assert [s.output_token_ids for s in seqs] == ample
    assert sum(s.num_preemptions for s in seqs) > 0


def test_requests_join_mid_flight():
    hf = make_hf_model()
    engine = LLMEngine(from_hf_model(hf), config=EngineConfig(block_size=4, num_kv_blocks=128, max_num_seqs=2))
    params = SamplingParams(temperature=0, max_tokens=6, ignore_eos=True)
    a = engine.add_request([1, 2, 3], params)
    engine.step()
    engine.step()
    b = engine.add_request([4, 5], params)  # arrives while `a` is decoding
    c = engine.add_request([6], params)  # must wait for a free batch slot
    batch_sizes = []
    while engine.has_unfinished():
        batch_sizes.append(len(engine.scheduler.running))
        engine.step()
    assert max(batch_sizes) <= 2
    for s in (a, b, c):
        assert s.output_token_ids == hf_greedy(hf, s.prompt_token_ids, 6)


def test_sampling_runs_and_stops_on_eos():
    hf = make_hf_model()
    engine = LLMEngine(from_hf_model(hf), config=EngineConfig(block_size=4, num_kv_blocks=64))
    outs = engine.generate([[1, 2, 3]] * 4, SamplingParams(temperature=0.8, top_p=0.9, top_k=20, max_tokens=10))
    assert all(1 <= len(o.output_token_ids) <= 10 for o in outs)
    greedy = engine.generate([[1, 2, 3]], SamplingParams(temperature=0, max_tokens=10, ignore_eos=True))[0]
    eos = greedy.output_token_ids[3]
    engine.eos_ids = {eos}
    stopped = engine.generate([[1, 2, 3]], SamplingParams(temperature=0, max_tokens=10))[0]
    assert stopped.output_token_ids[-1] == eos and stopped.finish_reason == "stop"
    assert stopped.output_token_ids == greedy.output_token_ids[: greedy.output_token_ids.index(eos) + 1]
