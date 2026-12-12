"""Configuration objects for models, the engine, and sampling."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ModelConfig:
    """Architecture hyper-parameters for a Llama-style decoder-only transformer.

    Covers Llama 2/3, Mistral, TinyLlama, Qwen2 (attention bias) and similar
    checkpoints that share the RMSNorm + RoPE + GQA + SwiGLU layout.
    """

    vocab_size: int = 32000
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    head_dim: Optional[int] = None
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling: Optional[dict] = None
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    bos_token_id: Optional[int] = 1
    eos_token_id: Any = 2

    def __post_init__(self) -> None:
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        assert self.num_attention_heads % self.num_key_value_heads == 0

    @property
    def eos_token_ids(self) -> list[int]:
        if self.eos_token_id is None:
            return []
        if isinstance(self.eos_token_id, (list, tuple)):
            return list(self.eos_token_id)
        return [self.eos_token_id]

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        model_type = d.get("model_type", "llama")
        kwargs = {k: d[k] for k in cls.__dataclass_fields__ if k in d and d[k] is not None}
        if model_type == "qwen2" and "attention_bias" not in d:
            kwargs["attention_bias"] = True  # Qwen2 has q/k/v biases
        kwargs.setdefault("num_key_value_heads", kwargs.get("num_attention_heads", 32))
        return cls(**kwargs)

    @classmethod
    def from_pretrained(cls, path: str) -> "ModelConfig":
        with open(os.path.join(path, "config.json")) as f:
            return cls.from_dict(json.load(f))


@dataclass
class EngineConfig:
    """Knobs for the serving engine (scheduler, KV cache, kernels)."""

    block_size: int = 16
    # Either an explicit number of KV blocks, or a fraction of free GPU memory.
    num_kv_blocks: Optional[int] = None
    gpu_memory_utilization: float = 0.90
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    max_model_len: Optional[int] = None
    # "triton" uses the fused kernels, "torch" the unfused PyTorch reference
    # path, None picks triton whenever CUDA + Triton are available.
    kernel_backend: Optional[str] = None
    # None or "fp8" (weight-only FP8 E4M3 with per-output-channel scales).
    quantization: Optional[str] = None
    seed: int = 0


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 128
    ignore_eos: bool = False
    stop_token_ids: list[int] = field(default_factory=list)

    @property
    def greedy(self) -> bool:
        return self.temperature <= 1e-5
