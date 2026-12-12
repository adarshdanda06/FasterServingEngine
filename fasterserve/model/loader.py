"""Load HuggingFace Llama-family checkpoints (safetensors) into the engine's model."""

from __future__ import annotations

import glob
import os
from typing import Iterable, Iterator

import torch

from ..config import ModelConfig
from .llama import LlamaForCausalLM

# HF name fragment -> (fused param, shard index)
_FUSED = {
    "q_proj": ("qkv_proj", 0),
    "k_proj": ("qkv_proj", 1),
    "v_proj": ("qkv_proj", 2),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
}


def resolve_model_path(name_or_path: str) -> str:
    if os.path.isdir(name_or_path):
        return name_or_path
    from huggingface_hub import snapshot_download

    return snapshot_download(name_or_path, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"])


def iter_safetensors(path: str) -> Iterator[tuple[str, torch.Tensor]]:
    from safetensors import safe_open

    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    for f in files:
        with safe_open(f, framework="pt") as sf:
            for name in sf.keys():
                yield name, sf.get_tensor(name)


def load_weights(model: LlamaForCausalLM, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
    cfg = model.config
    params = dict(model.named_parameters())
    q_size = cfg.num_attention_heads * cfg.head_dim
    kv_size = cfg.num_key_value_heads * cfg.head_dim
    loaded = set()
    for name, w in weights:
        if "rotary_emb" in name:
            continue
        name = name.removeprefix("model.")
        if name == "lm_head.weight" and cfg.tie_word_embeddings:
            continue
        for frag, (fused, shard) in _FUSED.items():
            if f".{frag}." in name:
                target = name.replace(frag, fused)
                p = params[target]
                if fused == "qkv_proj":
                    offs = [0, q_size, q_size + kv_size][shard]
                    size = [q_size, kv_size, kv_size][shard]
                else:
                    size = cfg.intermediate_size
                    offs = shard * size
                p.data[offs : offs + size].copy_(w)
                loaded.add(target)
                break
        else:
            params[name].data.copy_(w)
            loaded.add(name)
    missing = set(params) - loaded
    if cfg.tie_word_embeddings:
        missing.discard("lm_head.weight")
    if missing:
        raise ValueError(f"checkpoint is missing weights: {sorted(missing)[:8]}")


def load_model(
    name_or_path: str,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cuda",
    quantization: str | None = None,
) -> LlamaForCausalLM:
    path = resolve_model_path(name_or_path)
    cfg = ModelConfig.from_pretrained(path)
    with torch.device(device):
        model = LlamaForCausalLM(cfg).to(dtype)
    load_weights(model, iter_safetensors(path))
    if quantization == "fp8":
        from ..quant.fp8 import quantize_model_fp8

        quantize_model_fp8(model)
    elif quantization is not None:
        raise ValueError(f"unknown quantization {quantization!r}")
    return model.eval()


def from_hf_model(hf_model, dtype=None, device=None) -> LlamaForCausalLM:
    """Build an engine model from an in-memory ``transformers`` model (tests, notebooks)."""
    cfg = ModelConfig.from_dict(hf_model.config.to_dict())
    p = next(hf_model.parameters())
    dtype = dtype or p.dtype
    device = device or p.device
    with torch.device(device):
        model = LlamaForCausalLM(cfg).to(dtype)
    load_weights(model, hf_model.state_dict().items())
    return model.eval()
