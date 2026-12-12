"""Owns a model plus its paged KV cache and turns a batch of sequences into
one flattened forward pass."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .cache.block_manager import BlockManager
from .model.attention import AttentionMetadata
from .model.llama import LlamaForCausalLM


@dataclass
class BatchItem:
    seq_id: int
    token_ids: list[int]  # tokens to feed this step
    start_pos: int  # position of token_ids[0] (= tokens already cached)
    num_logits: int = 1  # logits wanted for the last `num_logits` fed tokens


def kv_cache_bytes_per_block(model: LlamaForCausalLM, block_size: int, dtype: torch.dtype) -> int:
    cfg = model.config
    elt = torch.tensor([], dtype=dtype).element_size()
    return 2 * cfg.num_hidden_layers * block_size * cfg.num_key_value_heads * cfg.head_dim * elt


class ModelRunner:
    def __init__(
        self,
        model: LlamaForCausalLM,
        block_size: int = 16,
        num_blocks: int | None = None,
        gpu_memory_utilization: float = 0.9,
        kv_dtype: torch.dtype | None = None,
    ):
        self.model = model
        cfg = model.config
        self.device = model.embed_tokens.weight.device
        self.kv_dtype = kv_dtype or model.embed_tokens.weight.dtype
        self.block_size = block_size
        if num_blocks is None:
            num_blocks = self._profile_num_blocks(gpu_memory_utilization)
        self.num_blocks = num_blocks
        shape = (num_blocks, block_size, cfg.num_key_value_heads, cfg.head_dim)
        self.kv_caches = [
            (
                torch.zeros(shape, dtype=self.kv_dtype, device=self.device),
                torch.zeros(shape, dtype=self.kv_dtype, device=self.device),
            )
            for _ in range(cfg.num_hidden_layers)
        ]
        self.block_manager = BlockManager(num_blocks, block_size)

    def _profile_num_blocks(self, util: float) -> int:
        if self.device.type != "cuda":
            return 512
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(self.device)
        used = total - free
        budget = total * util - used
        # leave headroom for activations of a large prefill
        budget -= 1.5 * 2**30
        per_block = kv_cache_bytes_per_block(self.model, self.block_size, self.kv_dtype)
        n = int(budget // per_block)
        if n <= 0:
            raise RuntimeError("not enough GPU memory for the KV cache")
        return n

    @property
    def kv_cache_bytes(self) -> int:
        return sum(k.numel() * k.element_size() * 2 for k, _ in self.kv_caches)

    @torch.inference_mode()
    def run(self, items: list[BatchItem]) -> torch.Tensor:
        """Run one forward pass; returns fp32 logits ``[sum(num_logits), V]`` in
        batch order. Allocates any KV blocks the new tokens need."""
        bm = self.block_manager
        input_ids: list[int] = []
        positions: list[int] = []
        slots: list[int] = []
        q_lens: list[int] = []
        ctx_lens: list[int] = []
        logits_idx: list[int] = []
        tables: list[list[int]] = []
        for it in items:
            n = len(it.token_ids)
            end = it.start_pos + n
            bm.ensure(it.seq_id, end)
            input_ids.extend(it.token_ids)
            positions.extend(range(it.start_pos, end))
            slots.extend(bm.slot(it.seq_id, p) for p in range(it.start_pos, end))
            offset = len(input_ids)
            logits_idx.extend(range(offset - it.num_logits, offset))
            q_lens.append(n)
            ctx_lens.append(end)
            tables.append(bm.block_table(it.seq_id))

        max_blocks = max(len(t) for t in tables)
        table_tensor = torch.zeros((len(tables), max_blocks), dtype=torch.int32)
        for i, t in enumerate(tables):
            table_tensor[i, : len(t)] = torch.tensor(t, dtype=torch.int32)

        dev = self.device
        meta = AttentionMetadata(
            slot_mapping=torch.tensor(slots, dtype=torch.int64).to(dev, non_blocking=True),
            block_tables=table_tensor.to(dev, non_blocking=True),
            ctx_lens=torch.tensor(ctx_lens, dtype=torch.int32).to(dev, non_blocking=True),
            q_lens_cpu=q_lens,
            ctx_lens_cpu=ctx_lens,
            is_decode=all(q == 1 for q in q_lens),
        )
        ids = torch.tensor(input_ids, dtype=torch.int64).to(dev, non_blocking=True)
        pos = torch.tensor(positions, dtype=torch.int64).to(dev, non_blocking=True)
        need_all = len(logits_idx) == len(input_ids)
        idx = None if need_all else torch.tensor(logits_idx, dtype=torch.int64).to(dev, non_blocking=True)
        return self.model(ids, pos, self.kv_caches, meta, idx)
