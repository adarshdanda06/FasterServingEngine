"""Continuous (iteration-level) batching scheduler.

Instead of running a fixed batch until its longest request finishes, the
scheduler re-forms the batch at *every* step:

* finished sequences leave the batch immediately and free their KV blocks;
* waiting requests are admitted as soon as there are free blocks and batch
  slots (prefill steps are prioritised so new requests start quickly);
* when a running sequence needs a new block and the cache is full, the most
  recently admitted sequence is preempted (its blocks are freed and it is
  re-queued to be recomputed later), so older requests always make progress.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .cache.block_manager import BlockManager
from .config import EngineConfig
from .sequence import Sequence, SequenceStatus


@dataclass
class SchedulerOutput:
    seqs: list[Sequence]
    is_prefill: bool
    preempted: list[Sequence]


class Scheduler:
    def __init__(self, cfg: EngineConfig, block_manager: BlockManager):
        self.cfg = cfg
        self.bm = block_manager
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt(self, seq: Sequence) -> None:
        self.bm.free(seq.seq_id)
        seq.num_cached = 0
        seq.status = SequenceStatus.WAITING
        seq.num_preemptions += 1
        self.waiting.appendleft(seq)

    def schedule(self) -> SchedulerOutput:
        # ---- 1. admit new / preempted requests (prefill) --------------------
        prefills: list[Sequence] = []
        num_tokens = 0
        while self.waiting and len(self.running) + len(prefills) < self.cfg.max_num_seqs:
            seq = self.waiting[0]
            n = seq.num_uncached
            if prefills and num_tokens + n > self.cfg.max_num_batched_tokens:
                break
            # keep one free block per running seq as headroom for decoding
            if not self.bm.can_fit(seq.seq_id, len(seq), reserve=len(self.running) // 4):
                if not self.running and not prefills and not self.bm.can_fit(seq.seq_id, len(seq)):
                    raise RuntimeError(
                        f"request of {len(seq)} tokens can never fit in a KV cache of "
                        f"{self.bm.num_total_blocks} x {self.bm.block_size} slots"
                    )
                break
            self.waiting.popleft()
            self.bm.ensure(seq.seq_id, len(seq))
            seq.status = SequenceStatus.RUNNING
            prefills.append(seq)
            num_tokens += n
        if prefills:
            self.running.extend(prefills)
            return SchedulerOutput(list(prefills), True, [])

        # ---- 2. decode every running sequence ------------------------------
        preempted: list[Sequence] = []
        scheduled: list[Sequence] = []
        queue = list(self.running)
        while queue:
            seq = queue.pop(0)
            while not self.bm.can_fit(seq.seq_id, len(seq)):
                if queue:
                    victim = queue.pop()  # newest
                    self._preempt(victim)
                    preempted.append(victim)
                else:
                    self._preempt(seq)
                    preempted.append(seq)
                    seq = None
                    break
            if seq is not None:
                self.bm.ensure(seq.seq_id, len(seq))
                scheduled.append(seq)
        self.running = scheduled
        return SchedulerOutput(list(scheduled), False, preempted)

    def finish(self, seq: Sequence) -> None:
        seq.status = SequenceStatus.FINISHED
        self.bm.free(seq.seq_id)
        self.running.remove(seq)
