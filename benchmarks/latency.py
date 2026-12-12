"""Per-token decode latency: fused Triton kernels vs. the unfused PyTorch path.

    python benchmarks/latency.py --model meta-llama/Llama-3.2-1B --backend torch
    python benchmarks/latency.py --model meta-llama/Llama-3.2-1B --backend triton
    python benchmarks/latency.py --model meta-llama/Llama-3.2-1B --backend triton --quantization fp8
"""

from __future__ import annotations

import argparse
import statistics

import torch

from common import DTYPES, sync


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["triton", "torch"], required=True)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--context-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=16)
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--quantization", choices=["fp8"], default=None)
    args = ap.parse_args()

    from fasterserve import kernels
    from fasterserve.model.loader import load_model
    from fasterserve.model_runner import BatchItem, ModelRunner

    kernels.set_backend(args.backend)
    model = load_model(args.model, dtype=DTYPES[args.dtype], quantization=args.quantization)
    total = args.context_len + args.warmup + args.steps + 1
    bs = 16
    runner = ModelRunner(model, block_size=bs, num_blocks=args.batch_size * (total // bs + 2))

    B = args.batch_size
    prompt = list(range(100, 100 + args.context_len))
    runner.run([BatchItem(i, prompt, 0) for i in range(B)])
    pos = args.context_len
    times = []
    for step in range(args.warmup + args.steps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        sync()
        start.record()
        runner.run([BatchItem(i, [7], pos) for i in range(B)])
        end.record()
        sync()
        if step >= args.warmup:
            times.append(start.elapsed_time(end))
        pos += 1
    med = statistics.median(times)
    print(
        f"[{args.backend}{'+fp8' if args.quantization else ''}] batch={B} ctx={args.context_len}: "
        f"median {med:.2f} ms/token-step, p90 {sorted(times)[int(0.9 * len(times))]:.2f} ms, "
        f"{B * 1000 / med:.1f} tok/s"
    )


if __name__ == "__main__":
    main()
