"""Draft-model speculative decoding.

Each round a small *draft* model proposes ``k`` tokens autoregressively; the
*target* model then scores all ``k`` proposals (plus one bonus position) in a
single forward pass over the paged KV cache. Proposals are accepted with the
standard speculative-sampling rule (Leviathan et al. 2023, Chen et al. 2023):

    accept x_i  with probability  min(1, p(x_i) / q(x_i))
    on reject   sample from        norm(max(0, p - q))
    all accepted -> sample a bonus token from p_{k+1}

which makes the output distribution *identical* to sampling from the target
alone; under greedy decoding the output tokens are exactly the same. Rejected
positions are rolled back by truncating the sequence's KV cache (freeing whole
blocks that are no longer needed).

Both models keep their own paged KV caches; feeding "all tokens the cache has
not seen yet" means the first draft step after a fully accepted round simply
catches up on two tokens, so no special-casing is needed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from .config import SamplingParams
from .model.llama import LlamaForCausalLM
from .model_runner import BatchItem, ModelRunner
from .sampler import process_logits, sample_from_probs


@dataclass
class _SpecSeq:
    seq_id: int
    tokens: list[int]
    num_prompt: int
    params: SamplingParams
    target_cached: int = 0
    draft_cached: int = 0
    done: bool = False
    finish_reason: Optional[str] = None

    @property
    def output(self) -> list[int]:
        return self.tokens[self.num_prompt :]


@dataclass
class SpecStats:
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    generated: int = 0
    elapsed: float = 0.0
    per_round_accepted: list[int] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / max(self.proposed, 1)

    @property
    def tokens_per_round(self) -> float:
        """Mean tokens a sequence gains per target forward pass (accepted + 1)."""
        n = len(self.per_round_accepted)
        return (sum(self.per_round_accepted) + n) / max(n, 1)


class SpeculativeDecoder:
    def __init__(
        self,
        target: LlamaForCausalLM,
        draft: LlamaForCausalLM,
        num_speculative_tokens: int = 4,
        block_size: int = 16,
        target_blocks: Optional[int] = None,
        draft_blocks: Optional[int] = None,
        eos_token_ids: Optional[list[int]] = None,
        seed: int = 0,
    ):
        assert target.config.vocab_size == draft.config.vocab_size, "draft/target vocab mismatch"
        self.k = num_speculative_tokens
        self.target = ModelRunner(target, block_size, target_blocks, gpu_memory_utilization=0.6)
        self.draft = ModelRunner(draft, block_size, draft_blocks, gpu_memory_utilization=0.85)
        self.eos = set(eos_token_ids if eos_token_ids is not None else target.config.eos_token_ids)
        self.max_len = target.config.max_position_embeddings
        self.generator = torch.Generator(device=self.target.device).manual_seed(seed)
        self._next_id = 0

    def _stop(self, s: _SpecSeq) -> None:
        """Cut the sequence at the first stop condition, if any."""
        p = s.params
        out = s.output
        for i, t in enumerate(out):
            if (not p.ignore_eos and t in self.eos) or t in p.stop_token_ids:
                del s.tokens[s.num_prompt + i + 1 :]
                s.done, s.finish_reason = True, "stop"
                return
        if len(out) >= p.max_tokens or len(s.tokens) >= self.max_len:
            del s.tokens[s.num_prompt + p.max_tokens :]
            s.done, s.finish_reason = True, "length"

    @torch.inference_mode()
    def generate(
        self, prompts: list[list[int]], params: Optional[SamplingParams] = None
    ) -> tuple[list[list[int]], SpecStats]:
        params = params or SamplingParams()
        stats = SpecStats()
        t0 = time.perf_counter()
        seqs = []
        for p in prompts:
            seqs.append(_SpecSeq(self._next_id, list(p), len(p), params))
            self._next_id += 1

        # Prefill the target and sample the first token from it.
        logits = self.target.run([BatchItem(s.seq_id, s.tokens, 0) for s in seqs])
        first = sample_from_probs(process_logits(logits, [s.params for s in seqs]), self.generator).tolist()
        for s, t in zip(seqs, first):
            s.target_cached = len(s.tokens)
            s.tokens.append(t)
            self._stop(s)

        while True:
            active = [s for s in seqs if not s.done]
            if not active:
                break
            k = min(self.k, max(1, self.max_len - max(len(s.tokens) for s in active) - 1))
            sp = [s.params for s in active]

            # ---- draft proposes k tokens --------------------------------------
            proposals: list[list[int]] = [[] for _ in active]
            q_probs: list[torch.Tensor] = []
            for _ in range(k):
                items = []
                for s, prop in zip(active, proposals):
                    full = s.tokens + prop
                    items.append(BatchItem(s.seq_id, full[s.draft_cached :], s.draft_cached))
                q = process_logits(self.draft.run(items), sp)  # [B, V]
                tok = sample_from_probs(q, self.generator).tolist()
                for s, prop, t in zip(active, proposals, tok):
                    s.draft_cached = len(s.tokens) + len(prop)
                    prop.append(t)
                q_probs.append(q)
            q_all = torch.stack(q_probs, dim=1)  # [B, k, V]

            # ---- target scores all proposals in one pass -----------------------
            items = []
            for s, prop in zip(active, proposals):
                full = s.tokens + prop
                items.append(BatchItem(s.seq_id, full[s.target_cached :], s.target_cached, num_logits=k + 1))
            p_logits = self.target.run(items).view(len(active), k + 1, -1)
            p_all = process_logits(p_logits.flatten(0, 1), [x for x in sp for _ in range(k + 1)])
            p_all = p_all.view(len(active), k + 1, -1)

            # ---- accept / reject (vectorised over the batch) -------------------
            prop_t = torch.tensor(proposals, device=p_all.device)  # [B, k]
            p_x = p_all[:, :k].gather(2, prop_t[..., None]).squeeze(-1)
            q_x = q_all.gather(2, prop_t[..., None]).squeeze(-1)
            u = torch.rand(p_x.shape, device=p_x.device, generator=self.generator)
            accept = u * q_x < p_x  # u < p/q; for greedy this is an exact argmax match
            n_acc = torch.cumprod(accept.int(), dim=1).sum(1)  # [B]

            B = len(active)
            rows = torch.arange(B, device=p_all.device)
            n_clamped = n_acc.clamp(max=k - 1)
            residual = (p_all[rows, n_clamped] - q_all[rows, n_clamped]).clamp(min=0)
            residual_sum = residual.sum(-1, keepdim=True)
            # If p == q exactly, the residual is empty; fall back to p.
            residual = torch.where(residual_sum > 0, residual / residual_sum.clamp(min=1e-20), p_all[rows, n_clamped])
            bonus_dist = torch.where((n_acc == k)[:, None], p_all[:, k], residual)
            extra = sample_from_probs(bonus_dist, self.generator).tolist()
            n_acc = n_acc.tolist()

            stats.rounds += 1
            for s, prop, n, x in zip(active, proposals, n_acc, extra):
                base = len(s.tokens)
                s.tokens.extend(prop[:n])
                s.tokens.append(x)
                # target cache is valid for every token except the newly sampled one
                s.target_cached = base + n
                s.draft_cached = min(s.draft_cached, base + n)
                self.target.block_manager.truncate(s.seq_id, s.target_cached)
                self.draft.block_manager.truncate(s.seq_id, s.draft_cached)
                stats.proposed += k
                stats.accepted += n
                stats.per_round_accepted.append(n)
                self._stop(s)
                if s.done:
                    self.target.block_manager.free(s.seq_id)
                    self.draft.block_manager.free(s.seq_id)

        for s in seqs:
            self.target.block_manager.free(s.seq_id)
            self.draft.block_manager.free(s.seq_id)
        if self.target.device.type == "cuda":
            torch.cuda.synchronize()
        stats.elapsed = time.perf_counter() - t0
        stats.generated = sum(len(s.output) for s in seqs)
        return [s.output for s in seqs], stats
