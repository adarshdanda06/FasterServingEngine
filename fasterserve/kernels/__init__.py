"""Kernel dispatch.

Every op has two implementations:

* ``triton`` – fused Triton GPU kernels (``rmsnorm.py``, ``matmul.py``,
  ``paged_attention.py``, ``activation.py``).
* ``torch``  – a straightforward, unfused PyTorch reference used as the
  baseline for latency measurements and on machines without a GPU.

The backend is process-global and can be switched with :func:`set_backend`.
Setting ``TRITON_INTERPRET=1`` lets the Triton kernels run on CPU tensors,
which is how the test-suite checks them without a GPU.
"""

from __future__ import annotations

import os

import torch

try:
    import triton  # noqa: F401

    HAS_TRITON = True
except Exception:  # pragma: no cover - triton missing
    HAS_TRITON = False

TRITON_INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"

_BACKEND: str | None = None


def default_backend() -> str:
    if HAS_TRITON and (torch.cuda.is_available() or TRITON_INTERPRET):
        return "triton"
    return "torch"


def set_backend(name: str | None) -> None:
    global _BACKEND
    if name is None:
        name = default_backend()
    if name not in ("triton", "torch"):
        raise ValueError(f"unknown kernel backend {name!r}")
    if name == "triton" and not HAS_TRITON:
        raise RuntimeError("triton backend requested but triton is not installed")
    _BACKEND = name


def get_backend() -> str:
    if _BACKEND is None:
        set_backend(None)
    return _BACKEND  # type: ignore[return-value]


def use_triton(t: torch.Tensor) -> bool:
    return get_backend() == "triton" and (t.is_cuda or TRITON_INTERPRET)


from .ops import linear, paged_attention_decode, rmsnorm, silu_and_mul, write_kv_cache  # noqa: E402

__all__ = [
    "get_backend",
    "set_backend",
    "linear",
    "rmsnorm",
    "silu_and_mul",
    "paged_attention_decode",
    "write_kv_cache",
]
