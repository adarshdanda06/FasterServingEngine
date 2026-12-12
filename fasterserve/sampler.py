"""Batched sampling with per-request temperature / top-k / top-p."""

from __future__ import annotations

import torch

from .config import SamplingParams


def process_logits(logits: torch.Tensor, params: list[SamplingParams]) -> torch.Tensor:
    """Turn raw ``[B, V]`` logits into the probability distribution each request
    samples from. Greedy rows become one-hot on the argmax."""
    device = logits.device
    greedy = torch.tensor([p.greedy for p in params], device=device)
    temps = torch.tensor([max(p.temperature, 1e-5) for p in params], device=device, dtype=logits.dtype)
    logits = logits / temps[:, None]

    top_ks = [p.top_k for p in params]
    if any(k > 0 for k in top_ks):
        V = logits.shape[-1]
        k = torch.tensor([k if k > 0 else V for k in top_ks], device=device)
        kth = torch.sort(logits, dim=-1, descending=True).values.gather(1, (k - 1).clamp(max=V - 1)[:, None])
        logits = logits.masked_fill(logits < kth, float("-inf"))

    top_ps = [p.top_p for p in params]
    if any(p < 1.0 for p in top_ps):
        p = torch.tensor(top_ps, device=device, dtype=logits.dtype)
        sorted_logits, idx = torch.sort(logits, dim=-1, descending=True)
        cum = sorted_logits.softmax(-1).cumsum(-1)
        remove = (cum - sorted_logits.softmax(-1)) > p[:, None]
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.empty_like(logits).scatter_(1, idx, sorted_logits)

    probs = logits.softmax(dim=-1)
    if greedy.any():
        onehot = torch.zeros_like(probs).scatter_(1, logits.argmax(-1, keepdim=True), 1.0)
        probs = torch.where(greedy[:, None], onehot, probs)
    return probs


def sample_from_probs(probs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def sample(logits: torch.Tensor, params: list[SamplingParams], generator=None) -> list[int]:
    if all(p.greedy for p in params):
        return logits.argmax(-1).tolist()
    return sample_from_probs(process_logits(logits, params), generator).tolist()
