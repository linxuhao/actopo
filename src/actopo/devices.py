"""Hardware abstraction + multi-GPU load balancing.

Supports CUDA (NVIDIA), ROCm (AMD), MPS (Apple Silicon) and CPU. `torch` is
imported lazily so the scheduling logic (and its tests) run without torch on a
CPU-only box.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional
import os

from .protocol import ProtocolConfig


# --------------------------------------------------------------------------- #
# Backend / dtype / attention resolution
# --------------------------------------------------------------------------- #
def detect_backend(cfg: ProtocolConfig) -> str:
    """Resolve cfg.device == 'auto' to a concrete backend string."""
    if cfg.device != "auto":
        return cfg.device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        # ROCm builds of torch also report cuda.is_available()==True.
        return "rocm" if getattr(torch.version, "hip", None) else "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_attn_implementation(cfg: ProtocolConfig, backend: str) -> str:
    """Pick an attention kernel. RDNA3/ROCm hangs on SDPA → eager."""
    if cfg.attn_implementation != "auto":
        return cfg.attn_implementation
    if backend == "rocm":
        return "eager"
    if backend == "cuda":
        return "sdpa"
    return "eager"


def resolve_torch_dtype(cfg: ProtocolConfig):
    import torch

    return {"float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32}[cfg.dtype]


def torch_device_string(backend: str, gpu_id: int = 0) -> str:
    if backend in ("cuda", "rocm"):
        return f"cuda:{gpu_id}"   # ROCm uses the cuda device namespace in torch
    if backend == "mps":
        return "mps"
    return "cpu"


def setup_environment(cfg: ProtocolConfig, backend: Optional[str] = None) -> str:
    """Set env vars + seeds for reproducibility. Returns the resolved backend."""
    backend = backend or detect_backend(cfg)
    if backend == "rocm" and cfg.rocm_gfx_override:
        os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", cfg.rocm_gfx_override)
    os.environ.setdefault("OMP_NUM_THREADS", str(cfg.cpu_workers))

    try:
        import torch, random
        import numpy as np

        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if cfg.deterministic:
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    except ImportError:
        pass
    return backend


# --------------------------------------------------------------------------- #
# GPU inventory + scheduling
# --------------------------------------------------------------------------- #
@dataclass
class GPUSpec:
    id: int
    vram_gb: float
    label: str = ""


def list_gpus() -> list[GPUSpec]:
    """Enumerate visible GPUs with their total VRAM (CUDA/ROCm)."""
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    gpus = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        gpus.append(GPUSpec(id=i, vram_gb=props.total_memory / 1e9, label=props.name))
    return gpus


@dataclass
class WorkItem:
    """A unit of GPU work (e.g. one model) with an estimated VRAM footprint."""
    key: str
    est_vram_gb: float
    payload: object = None


def estimate_model_vram_gb(n_params_billion: float, dtype: str = "float16",
                           overhead: float = 1.4) -> float:
    """Rough VRAM estimate: params × bytes/param × activation/overhead factor."""
    bytes_per = {"float16": 2, "bfloat16": 2, "float32": 4}[dtype]
    return n_params_billion * 1e9 * bytes_per / 1e9 * overhead


def balance(items: list[WorkItem], gpus: list[GPUSpec]) -> dict[int, list[WorkItem]]:
    """Greedy load-balance: largest items first onto the least-loaded GPU that fits.

    Returns {gpu_id: [WorkItem, ...]}. Raises if an item exceeds every GPU's VRAM.
    """
    if not gpus:
        raise ValueError("no GPUs to schedule on")
    assignment: dict[int, list[WorkItem]] = {g.id: [] for g in gpus}
    load: dict[int, float] = {g.id: 0.0 for g in gpus}
    cap: dict[int, float] = {g.id: g.vram_gb for g in gpus}

    for item in sorted(items, key=lambda w: w.est_vram_gb, reverse=True):
        # candidate GPUs where it currently fits, pick the emptiest
        fits = [g.id for g in gpus if load[g.id] + item.est_vram_gb <= cap[g.id]]
        if fits:
            target = min(fits, key=lambda gid: load[gid])
        else:
            if item.est_vram_gb > max(cap.values()):
                raise ValueError(
                    f"work item {item.key!r} needs {item.est_vram_gb:.1f}GB "
                    f"> largest GPU {max(cap.values()):.1f}GB"
                )
            target = min(load, key=load.get)  # over-subscribe least-loaded
        assignment[target].append(item)
        load[target] += item.est_vram_gb
    return assignment
