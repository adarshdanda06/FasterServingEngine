"""Minimal usage example.

    python examples/generate.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
    python examples/generate.py --model meta-llama/Llama-3.2-1B-Instruct --quantization fp8
"""

import argparse

import torch

from fasterserve import EngineConfig, LLMEngine, SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quantization", choices=["fp8"], default=None)
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()

    engine = LLMEngine.from_pretrained(
        args.model, dtype=torch.bfloat16, config=EngineConfig(quantization=args.quantization)
    )
    prompts = [
        "The capital of France is",
        "A haiku about GPUs:\n",
        "def fibonacci(n):",
        "The three laws of thermodynamics are",
    ]
    outputs = engine.generate(prompts, SamplingParams(temperature=0.7, top_p=0.9, max_tokens=args.max_tokens))
    for prompt, out in zip(prompts, outputs):
        print(f"--- {prompt!r}\n{out.text}\n")


if __name__ == "__main__":
    main()
