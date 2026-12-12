"""WikiText-2 perplexity and GPU memory: bf16 vs. FP8 weights.

    python benchmarks/perplexity.py --model meta-llama/Llama-3.1-8B
    python benchmarks/perplexity.py --model meta-llama/Llama-3.1-8B --quantization fp8

Perplexity is computed over non-overlapping ``--seq-len`` windows of the
WikiText-2 (raw) test split, the standard protocol for quantisation papers.
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F

from common import DTYPES, gib, sync


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quantization", choices=["fp8"], default=None)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--backend", choices=["triton", "torch"], default=None)
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    from fasterserve import kernels
    from fasterserve.model.loader import load_model, resolve_model_path
    from fasterserve.model_runner import BatchItem, ModelRunner
    from fasterserve.quant.fp8 import weight_bytes

    kernels.set_backend(args.backend)
    path = resolve_model_path(args.model)
    tok = AutoTokenizer.from_pretrained(path)
    text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]

    torch.cuda.reset_peak_memory_stats()
    model = load_model(path, dtype=DTYPES[args.dtype], quantization=args.quantization)
    sync()
    w_bytes = weight_bytes(model)
    alloc = torch.cuda.memory_allocated()

    bs = 16
    runner = ModelRunner(model, block_size=bs, num_blocks=args.seq_len // bs + 1)
    nll, count = 0.0, 0
    n_windows = (len(ids) - 1) // args.seq_len
    if args.max_windows:
        n_windows = min(n_windows, args.max_windows)
    for w in range(n_windows):
        chunk = ids[w * args.seq_len : (w + 1) * args.seq_len + 1]
        inp, tgt = chunk[:-1].tolist(), chunk[1:].cuda()
        logits = runner.run([BatchItem(0, inp, 0, num_logits=len(inp))])
        nll += F.cross_entropy(logits, tgt, reduction="sum").item()
        count += len(inp)
        runner.block_manager.free(0)
    ppl = math.exp(nll / count)
    print(
        f"[{args.quantization or args.dtype}] WikiText-2 ppl = {ppl:.4f} over {count} tokens | "
        f"weights {gib(w_bytes):.2f} GiB | allocated after load {gib(alloc):.2f} GiB"
    )


if __name__ == "__main__":
    main()
