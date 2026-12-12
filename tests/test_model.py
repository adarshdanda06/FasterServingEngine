import torch

from fasterserve.model.loader import from_hf_model
from fasterserve.model_runner import BatchItem, ModelRunner

from conftest import make_hf_model


def test_prefill_and_chunked_extend_match_hf(backend):
    hf = make_hf_model()
    runner = ModelRunner(from_hf_model(hf), block_size=4, num_blocks=64)
    prompts = [[3, 17, 99, 4, 5, 6, 7], [10, 11], [42] * 13]
    with torch.no_grad():
        ref = [hf(torch.tensor([p], device=hf.device)).logits[0] for p in prompts]

    # whole-prompt prefill, logits for every position
    logits = runner.run([BatchItem(i, p, 0, num_logits=len(p)) for i, p in enumerate(prompts)])
    torch.testing.assert_close(logits, torch.cat(ref), atol=2e-4, rtol=2e-4)

    # chunked: first half, then the rest attending to the cached half
    for i, p in enumerate(prompts):
        runner.block_manager.free(i)
    half = [len(p) // 2 or 1 for p in prompts]
    runner.run([BatchItem(i, p[:h], 0) for i, (p, h) in enumerate(zip(prompts, half))])
    logits = runner.run([BatchItem(i, p[h:], h, num_logits=len(p) - h) for i, (p, h) in enumerate(zip(prompts, half))])
    torch.testing.assert_close(logits, torch.cat([r[h:] for r, h in zip(ref, half)]), atol=2e-4, rtol=2e-4)


def test_decode_matches_hf(backend):
    hf = make_hf_model(num_key_value_heads=1)
    runner = ModelRunner(from_hf_model(hf), block_size=4, num_blocks=64)
    seqs = [[1, 2, 3], [7, 8, 9, 10, 11, 12]]
    runner.run([BatchItem(i, s, 0) for i, s in enumerate(seqs)])
    for step in range(6):  # several decode steps, crossing block boundaries
        nxt = [(5 * step + i) % 128 for i in range(len(seqs))]
        logits = runner.run([BatchItem(i, [t], len(s)) for i, (s, t) in enumerate(zip(seqs, nxt))])
        for s, t in zip(seqs, nxt):
            s.append(t)
        with torch.no_grad():
            ref = torch.stack([hf(torch.tensor([s], device=hf.device)).logits[0, -1] for s in seqs])
        torch.testing.assert_close(logits, ref, atol=2e-4, rtol=2e-4)
