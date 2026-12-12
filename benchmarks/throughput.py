"""Offline generation throughput: continuous batching + paged KV vs. baselines.

    python benchmarks/throughput.py --model meta-llama/Llama-3.2-1B --mode engine
    python benchmarks/throughput.py --model meta-llama/Llama-3.2-1B --mode hf-static --batch-size 16
    python benchmarks/throughput.py --model meta-llama/Llama-3.2-1B --mode hf-sequential

``hf-static`` is HuggingFace ``generate`` on fixed, padded batches: each batch
runs until its longest request is done and reserves a contiguous KV cache for
``batch x max_len``. ``engine`` re-forms the batch every step and allocates KV
memory block by block.
"""

from __future__ import annotations

import argparse
import time

import torch

from common import DTYPES, sync, synthetic_requests


def run_engine(args, reqs):
    from fasterserve import EngineConfig, LLMEngine, SamplingParams

    cfg = EngineConfig(
        max_num_seqs=args.max_num_seqs,
        quantization=args.quantization,
        kernel_backend=args.backend,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    engine = LLMEngine.from_pretrained(args.model, dtype=DTYPES[args.dtype], config=cfg)
    print(f"KV cache: {engine.runner.num_blocks} blocks x {cfg.block_size} tokens")
    # warmup (triton autotuning / compilation)
    engine.generate([r[0] for r in reqs[:8]], SamplingParams(temperature=0, max_tokens=8, ignore_eos=True))
    sync()
    params = [SamplingParams(temperature=0, max_tokens=ol, ignore_eos=True) for _, ol in reqs]
    t0 = time.perf_counter()
    outs = engine.generate([p for p, _ in reqs], params, use_tqdm=True)
    sync()
    return time.perf_counter() - t0, sum(len(o.output_token_ids) for o in outs)


def run_hf(args, reqs, batch_size):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=DTYPES[args.dtype]).cuda().eval()
    pad = model.config.eos_token_id
    pad = pad[0] if isinstance(pad, list) else (pad or 0)
    generated = 0
    sync()
    t0 = time.perf_counter()
    for i in range(0, len(reqs), batch_size):
        batch = reqs[i : i + batch_size]
        L = max(len(p) for p, _ in batch)
        ids = torch.full((len(batch), L), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, (p, _) in enumerate(batch):  # left padding
            ids[j, L - len(p) :] = torch.tensor(p)
            mask[j, L - len(p) :] = 1
        max_new = max(ol for _, ol in batch)
        with torch.no_grad():
            model.generate(
                input_ids=ids.cuda(),
                attention_mask=mask.cuda(),
                max_new_tokens=max_new,
                min_new_tokens=max_new,
                do_sample=False,
                pad_token_id=pad,
            )
        # only the tokens each request actually asked for count as useful work
        generated += sum(ol for _, ol in batch)
    sync()
    return time.perf_counter() - t0, generated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["engine", "hf-static", "hf-sequential"], default="engine")
    ap.add_argument("--num-prompts", type=int, default=512)
    ap.add_argument("--input-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16, help="hf-static batch size")
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--quantization", choices=["fp8"], default=None)
    ap.add_argument("--backend", choices=["triton", "torch"], default=None)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    args = ap.parse_args()

    from transformers import AutoConfig

    vocab = AutoConfig.from_pretrained(args.model).vocab_size
    reqs = synthetic_requests(args.num_prompts, vocab, args.input_len, args.output_len)
    if args.mode == "engine":
        elapsed, toks = run_engine(args, reqs)
    else:
        elapsed, toks = run_hf(args, reqs, args.batch_size if args.mode == "hf-static" else 1)
    total_in = sum(len(p) for p, _ in reqs)
    print(
        f"[{args.mode}] {len(reqs)} requests in {elapsed:.1f}s | "
        f"{toks / elapsed:.1f} output tok/s | {(toks + total_in) / elapsed:.1f} total tok/s | "
        f"{len(reqs) / elapsed:.2f} req/s"
    )


if __name__ == "__main__":
    main()
