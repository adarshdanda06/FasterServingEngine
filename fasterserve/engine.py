"""LLMEngine: continuous batching over a paged KV cache."""

from __future__ import annotations

import time
from typing import Optional, Sequence as Seq, Union

import torch

from . import kernels
from .config import EngineConfig, SamplingParams
from .model.llama import LlamaForCausalLM
from .model_runner import BatchItem, ModelRunner
from .sampler import sample
from .scheduler import Scheduler
from .sequence import RequestOutput, Sequence

Prompt = Union[str, list[int]]


class LLMEngine:
    def __init__(self, model: LlamaForCausalLM, tokenizer=None, config: Optional[EngineConfig] = None):
        self.config = config or EngineConfig()
        kernels.set_backend(self.config.kernel_backend)
        self.model = model
        self.tokenizer = tokenizer
        cfg = model.config
        self.max_model_len = self.config.max_model_len or cfg.max_position_embeddings
        self.runner = ModelRunner(
            model,
            block_size=self.config.block_size,
            num_blocks=self.config.num_kv_blocks,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
        )
        self.scheduler = Scheduler(self.config, self.runner.block_manager)
        self.eos_ids = set(cfg.eos_token_ids)
        if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
            self.eos_ids.add(tokenizer.eos_token_id)
        self.generator = torch.Generator(device=self.runner.device).manual_seed(self.config.seed)
        self.num_steps = 0

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        config: Optional[EngineConfig] = None,
        **engine_kwargs,
    ) -> "LLMEngine":
        from .model.loader import load_model, resolve_model_path

        config = config or EngineConfig(**engine_kwargs)
        path = resolve_model_path(name_or_path)
        model = load_model(path, dtype=dtype, device=device, quantization=config.quantization)
        tokenizer = None
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(path)
        except Exception:
            pass
        return cls(model, tokenizer, config)

    # --------------------------------------------------------------- requests
    def _encode(self, prompt: Prompt) -> list[int]:
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("string prompts need a tokenizer")
            return self.tokenizer.encode(prompt)
        return list(prompt)

    def add_request(self, prompt: Prompt, params: Optional[SamplingParams] = None) -> Sequence:
        ids = self._encode(prompt)
        if len(ids) >= self.max_model_len:
            raise ValueError(f"prompt of {len(ids)} tokens exceeds max_model_len={self.max_model_len}")
        seq = Sequence(ids, params or SamplingParams())
        self.scheduler.add(seq)
        return seq

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    # ------------------------------------------------------------------- step
    def _check_stop(self, seq: Sequence, token: int) -> Optional[str]:
        p = seq.sampling_params
        if not p.ignore_eos and token in self.eos_ids:
            return "stop"
        if token in p.stop_token_ids:
            return "stop"
        if len(seq.output_token_ids) >= p.max_tokens or len(seq) >= self.max_model_len:
            return "length"
        return None

    def step(self) -> list[Sequence]:
        """Run one scheduler iteration; returns sequences that finished."""
        out = self.scheduler.schedule()
        if not out.seqs:
            return []
        items = [BatchItem(s.seq_id, s.token_ids[s.num_cached :], s.num_cached) for s in out.seqs]
        logits = self.runner.run(items)
        tokens = sample(logits, [s.sampling_params for s in out.seqs], self.generator)
        self.num_steps += 1

        now = time.perf_counter()
        finished = []
        for seq, tok in zip(out.seqs, tokens):
            seq.num_cached = len(seq)
            seq.output_token_ids.append(tok)
            if seq.first_token_time is None:
                seq.first_token_time = now
            reason = self._check_stop(seq, tok)
            if reason is not None:
                seq.finish_reason = reason
                seq.finish_time = now
                self.scheduler.finish(seq)
                finished.append(seq)
        return finished

    # --------------------------------------------------------------- generate
    def _to_output(self, seq: Sequence) -> RequestOutput:
        text = None
        if self.tokenizer is not None:
            text = self.tokenizer.decode(seq.output_token_ids, skip_special_tokens=True)
        return RequestOutput(
            seq_id=seq.seq_id,
            prompt_token_ids=seq.prompt_token_ids,
            output_token_ids=list(seq.output_token_ids),
            text=text,
            finish_reason=seq.finish_reason,
            ttft=(seq.first_token_time - seq.arrival_time) if seq.first_token_time else None,
            latency=(seq.finish_time - seq.arrival_time) if seq.finish_time else None,
        )

    def generate(
        self,
        prompts: Seq[Prompt],
        params: Union[SamplingParams, list[SamplingParams], None] = None,
        use_tqdm: bool = False,
    ) -> list[RequestOutput]:
        if params is None or isinstance(params, SamplingParams):
            params = [params or SamplingParams()] * len(prompts)
        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, params)]
        bar = None
        if use_tqdm:
            from tqdm import tqdm

            bar = tqdm(total=len(seqs), desc="generate")
        while self.has_unfinished():
            done = self.step()
            if bar is not None and done:
                bar.update(len(done))
        if bar is not None:
            bar.close()
        return [self._to_output(s) for s in seqs]
