"""Shared helpers for the benchmark scripts."""

from __future__ import annotations

import random

import torch

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def synthetic_requests(n, vocab_size, input_len, output_len, jitter=0.5, seed=0):
    """``n`` random prompts whose input/output lengths vary uniformly by +-jitter,
    mimicking the length skew of real traffic (which is what static batching
    handles poorly)."""
    rng = random.Random(seed)
    reqs = []
    for _ in range(n):
        il = max(1, int(input_len * rng.uniform(1 - jitter, 1 + jitter)))
        ol = max(1, int(output_len * rng.uniform(1 - jitter, 1 + jitter)))
        reqs.append(([rng.randrange(100, vocab_size - 100) for _ in range(il)], ol))
    return reqs


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def gib(nbytes):
    return nbytes / 2**30
