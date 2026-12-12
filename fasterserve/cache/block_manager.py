"""Paged KV-cache allocator.

GPU memory for the KV cache is carved into fixed-size *blocks* of
``block_size`` token slots. Each sequence owns a *block table* - a list of
physical block ids - that grows one block at a time as the sequence grows,
so memory is reserved for tokens that actually exist instead of for
``max_model_len`` tokens per request. Internal fragmentation is bounded by
``block_size - 1`` slots per sequence, which is what lets many more
sequences share the cache concurrently.
"""

from __future__ import annotations

from collections import deque


class OutOfBlocks(RuntimeError):
    pass


class BlockAllocator:
    """Free-list over physical block ids ``[0, num_blocks)``."""

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self._free: deque[int] = deque(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self._free)

    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocks("KV cache is full")
        return self._free.popleft()

    def free(self, block: int) -> None:
        self._free.append(block)


class BlockManager:
    """Maps sequence ids to block tables and token positions to cache slots."""

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)
        self.tables: dict[int, list[int]] = {}

    # ----------------------------------------------------------------- queries
    @property
    def num_free_blocks(self) -> int:
        return self.allocator.num_free

    @property
    def num_total_blocks(self) -> int:
        return self.allocator.num_blocks

    def blocks_for(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def num_new_blocks(self, seq_id: int, num_tokens: int) -> int:
        have = len(self.tables.get(seq_id, ()))
        return max(0, self.blocks_for(num_tokens) - have)

    def can_fit(self, seq_id: int, num_tokens: int, reserve: int = 0) -> bool:
        return self.num_new_blocks(seq_id, num_tokens) + reserve <= self.num_free_blocks

    def block_table(self, seq_id: int) -> list[int]:
        return self.tables[seq_id]

    def slot(self, seq_id: int, pos: int) -> int:
        table = self.tables[seq_id]
        return table[pos // self.block_size] * self.block_size + pos % self.block_size

    # --------------------------------------------------------------- mutations
    def ensure(self, seq_id: int, num_tokens: int) -> None:
        """Grow ``seq_id``'s table so it can hold ``num_tokens`` tokens."""
        need = self.num_new_blocks(seq_id, num_tokens)
        if need > self.num_free_blocks:
            raise OutOfBlocks(f"need {need} blocks, {self.num_free_blocks} free")
        table = self.tables.setdefault(seq_id, [])
        for _ in range(need):
            table.append(self.allocator.allocate())

    def truncate(self, seq_id: int, num_tokens: int) -> None:
        """Release trailing blocks no longer needed for ``num_tokens`` tokens."""
        table = self.tables.get(seq_id)
        if table is None:
            return
        keep = self.blocks_for(num_tokens)
        while len(table) > keep:
            self.allocator.free(table.pop())

    def free(self, seq_id: int) -> None:
        for b in self.tables.pop(seq_id, ()):
            self.allocator.free(b)
