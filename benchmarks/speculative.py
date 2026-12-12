"""Speculative decoding speed-up and output equivalence.

    python benchmarks/speculative.py --target meta-llama/Llama-3.1-8B-Instruct \
        --draft meta-llama/Llama-3.2-1B-Instruct --k 4

Runs the same prompts (batch size 1, greedy) through plain target decoding
and through draft+target speculative decoding, checks the outputs are
token-for-token identical, and reports the speed-up.
"""

from __future__ import annotations

import argparse
import time

from common import DTYPES, sync

PROMPTS = [
    "Explain how a CPU cache works to a new engineer.",
    "Write a Python function that checks whether a string is a palindrome.",
    "Summarize the causes of the French Revolution in a paragraph.",
    "What are the trade-offs between TCP and UDP?",
    "Describe the process of photosynthesis step by step.",
    "Give me a short story about a robot learning to paint.",
    "How does gradient descent find the minimum of a function?",
    "List five tips for writing clean, maintainable code.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--backend", choices=["triton", "torch"], default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from fasterserve import EngineConfig, LLMEngine, SamplingParams, SpeculativeDecoder, kernels
    from fasterserve.model.loader import load_model, resolve_model_path

    kernels.set_backend(args.backend)
    dtype = DTYPES[args.dtype]
    tpath, dpath = resolve_model_path(args.target), resolve_model_path(args.draft)
    tok = AutoTokenizer.from_pretrained(tpath)
    prompts = []
    for p in PROMPTS:
        msgs = [{"role": "user", "content": p}]
        try:
            prompts.append(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))
        except Exception:
            prompts.append(tok.encode(p))

    target = load_model(tpath, dtype=dtype)
    draft = load_model(dpath, dtype=dtype)
    params = SamplingParams(temperature=0, max_tokens=args.max_tokens, ignore_eos=True)

    engine = LLMEngine(target, tok, EngineConfig(num_kv_blocks=1024, kernel_backend=args.backend))
    spec = SpeculativeDecoder(target, draft, args.k, target_blocks=1024, draft_blocks=1024)
    engine.generate([prompts[0]], SamplingParams(temperature=0, max_tokens=16))  # warmup
    spec.generate([prompts[0]], SamplingParams(temperature=0, max_tokens=16))

    base_t, spec_t, n_tok, same = 0.0, 0.0, 0, 0
    acc, rounds = [], []
    for p in prompts:  # batch size 1: the latency-bound regime spec decoding targets
        sync()
        t0 = time.perf_counter()
        ref = engine.generate([p], params)[0].output_token_ids
        sync()
        base_t += time.perf_counter() - t0
        out, stats = spec.generate([p], params)
        spec_t += stats.elapsed
        n_tok += len(ref)
        same += out[0] == ref
        acc.append(stats.acceptance_rate)
        rounds.append(stats.tokens_per_round)
    print(f"baseline     : {n_tok / base_t:.1f} tok/s")
    print(f"speculative  : {n_tok / spec_t:.1f} tok/s  (k={args.k})")
    print(f"speed-up     : {base_t / spec_t:.2f}x")
    print(f"acceptance   : {sum(acc) / len(acc):.2%}, {sum(rounds) / len(rounds):.2f} tokens / target pass")
    print(f"identical    : {same}/{len(prompts)} outputs match the target-only greedy output")


if __name__ == "__main__":
    main()
