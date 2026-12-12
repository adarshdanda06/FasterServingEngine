# FasterServe

A compact LLM inference engine in PyTorch and Triton. It serves Llama-family models (Llama 2/3, Mistral, TinyLlama, Qwen2) and includes:

- **Continuous batching with a paged KV cache.** The batch is rebuilt every step. KV memory is handed out in 16-token blocks, so a request only holds memory for the tokens it actually has.
- **Fused Triton kernels** for paged-attention decode, matmul (with FP8 dequantization built in), fused residual-add + RMSNorm, SwiGLU, and the KV-cache write.
- **FP8 (E4M3) weight-only quantization** with a scale per output channel.
- **Draft-model speculative decoding.** Its output distribution is provably the same as the target model's, and its greedy outputs are token-for-token identical.

```
fasterserve/
├── engine.py            LLMEngine: add_request / step / generate
├── scheduler.py         continuous (iteration-level) batching + preemption
├── cache/block_manager.py  paged KV-cache block allocator & block tables
├── model_runner.py      flattens a batch into one forward pass, owns the KV cache
├── model/
│   ├── llama.py         Llama decoder over a paged KV cache (fused QKV / gate-up)
│   ├── attention.py     prefill / decode / chunked-extend attention
│   ├── layers.py        Linear (bf16 or FP8), RMSNorm, RoPE (incl. Llama-3 scaling)
│   └── loader.py        HF safetensors → fused engine weights
├── kernels/             Triton kernels + PyTorch reference implementations
│   ├── paged_attention.py
│   ├── matmul.py
│   ├── rmsnorm.py
│   └── activation.py
├── quant/fp8.py         per-channel FP8 E4M3 weight quantization
├── sampler.py           temperature / top-k / top-p
└── speculative.py       draft-model speculative decoding w/ rejection sampling
```

## Quick start

```bash
pip install -e ".[bench,dev]"
python examples/generate.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

```python
from fasterserve import LLMEngine, EngineConfig, SamplingParams

engine = LLMEngine.from_pretrained("meta-llama/Llama-3.2-1B-Instruct",
                                   config=EngineConfig(quantization="fp8"))
outs = engine.generate(["The capital of France is"], SamplingParams(temperature=0, max_tokens=32))
print(outs[0].text)
```

## Design

### Paged KV cache and continuous batching
After the weights load, the `ModelRunner` finds out how much GPU memory is free and splits it into blocks of `[block_size, num_kv_heads, head_dim]` for each layer. Each sequence keeps a block table that grows one block at a time (`BlockManager.ensure`). It can also shrink, which speculative decoding uses to roll back rejected tokens (`BlockManager.truncate`).

The `Scheduler` decides what runs at every step:
1. It admits waiting requests whenever free blocks and batch slots allow. Prefill gets priority.
2. Otherwise it decodes every running sequence. If the cache runs out, it preempts the newest sequence. That sequence's blocks are freed and it is recomputed later.

Finished requests free their blocks right away, and new requests join in the middle of a run. A batch therefore never waits for its longest request, and memory isn't reserved for tokens that were never generated.

The whole batch is flattened into a single `[T]` token stream with a slot mapping, so prefills of different lengths need no padding.

### Triton kernels (`fasterserve/kernels`)
| kernel | what is fused |
|---|---|
| `paged_attention.py` | Decode attention that walks each sequence's block table with an online softmax. It maps query heads to KV heads for GQA, and needs no padding to the longest context. |
| `matmul.py` | Tiled, autotuned GEMM. FP8 weight tiles are up-cast in registers, and the per-channel scale and bias are applied in the epilogue. |
| `rmsnorm.py` | Residual add + RMSNorm + weight in one pass, which also writes back the updated residual stream. |
| `activation.py` | `silu(gate) * up` on the fused gate/up projection. |
| `write_kv_cache` | Scatters the new K/V into the paged cache. |

Every kernel has a plain PyTorch reference in `kernels/ops.py`. `kernels.set_backend("torch")` switches to them; that path is the baseline for the latency benchmark.

### FP8 weights
`quant/fp8.py` quantizes every attention and MLP projection to `float8_e4m3fn` with a scale per output channel (`amax / 448`). Embeddings and the LM head stay in bf16. Weights stay in FP8 in HBM, and only the matmul kernel dequantizes them on the fly.

### Speculative decoding
`SpeculativeDecoder` runs a small draft model and the target model, each with its own paged KV cache. In each round:
1. The draft proposes `k` tokens.
2. The target scores all `k + 1` positions in a single extend pass.
3. Tokens are accepted with the rule `min(1, p/q)`. On rejection, the replacement is sampled from `norm(max(0, p − q))`.
4. Rejected KV entries are rolled back by truncating the block tables.

## Benchmarks

Each benchmark script reproduces one of the headline claims. Run them on a CUDA GPU; all numbers depend on the GPU, the model and the workload.

| claim | command |
|---|---|
| Throughput: continuous batching + paged KV vs static batching | `python benchmarks/throughput.py --model <m> --mode engine` and `--mode hf-static` |
| Per-token decode latency: Triton vs unfused PyTorch | `python benchmarks/latency.py --model <m> --backend triton` and `--backend torch` |
| FP8 memory and WikiText-2 perplexity | `python benchmarks/perplexity.py --model <m>` and `--quantization fp8` |
| Speculative decoding speed-up and exactness | `python benchmarks/speculative.py --target <big> --draft <small> --k 4` |

## Tests

```bash
pytest -q
```

The test suite runs on CPU. If no GPU is present, it sets `TRITON_INTERPRET=1`, so the real Triton kernels run in Triton's interpreter. It checks:
- every kernel against its reference, including the FP8 matmul;
- prefill, decode and chunked-extend logits against HuggingFace `transformers`;
- engine greedy outputs against HF `generate`, including under heavy KV-cache pressure that forces preemption, and with requests joining mid-run;
- that greedy speculative decoding exactly matches target-only decoding for several values of `k`;
- that speculative *sampling* reproduces the target's next-token distribution (an empirical test on a small vocabulary).
