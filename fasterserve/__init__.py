"""FasterServe: a compact LLM inference engine.

* continuous batching + paged KV cache   (``engine``, ``scheduler``, ``cache``)
* fused Triton kernels                   (``kernels``)
* FP8 weight-only quantisation           (``quant``)
* draft-model speculative decoding       (``speculative``)
"""

from .config import EngineConfig, ModelConfig, SamplingParams
from .engine import LLMEngine
from .speculative import SpeculativeDecoder

__all__ = ["EngineConfig", "ModelConfig", "SamplingParams", "LLMEngine", "SpeculativeDecoder"]
__version__ = "0.1.0"
