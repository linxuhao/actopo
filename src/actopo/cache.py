"""Disk cache for extracted activations, keyed by (model, prompts, config).

Extraction is the expensive GPU stage; topology is cheap CPU. Caching activations
lets you re-measure (new ε, new metric) without re-running models, and makes the
two-stage pipeline skip work that's already done. Keys include the config
fingerprint, so changing the protocol correctly invalidates the cache.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence
import hashlib
import json

import numpy as np

from .protocol import ProtocolConfig, FROZEN_V5


def _prompts_hash(prompts: Sequence[str]) -> str:
    h = hashlib.sha256()
    h.update(str(len(prompts)).encode())
    for p in prompts:
        h.update(b"\x00")
        h.update(p.encode("utf-8", "replace"))
    return h.hexdigest()[:12]


def cache_key(model_id: str, prompts: Sequence[str], cfg: ProtocolConfig) -> str:
    """Stable filename stem for a (model, prompts, protocol) triple."""
    safe_model = model_id.replace("/", "__")
    return f"{safe_model}__{_prompts_hash(prompts)}__{cfg.fingerprint()}"


class ActivationCache:
    """Tiny content-addressed cache of (n, dim) float32 activation arrays."""

    def __init__(self, cache_dir: str | Path = ".actopo_cache"):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.dir / f"{key}.npy", self.dir / f"{key}.json"

    def get(self, key: str) -> Optional[np.ndarray]:
        npy, _ = self._paths(key)
        return np.load(npy) if npy.exists() else None

    def put(self, key: str, acts: np.ndarray, meta: Optional[dict] = None) -> None:
        npy, side = self._paths(key)
        np.save(npy, np.ascontiguousarray(acts, dtype=np.float32))
        with open(side, "w") as f:
            json.dump({"key": key, "shape": list(acts.shape), **(meta or {})}, f, indent=2)

    def get_or_compute(self, model_id: str, prompts: Sequence[str],
                       cfg: ProtocolConfig,
                       compute: Callable[[], np.ndarray]) -> np.ndarray:
        """Return cached activations or compute, store, and return them."""
        key = cache_key(model_id, prompts, cfg)
        hit = self.get(key)
        if hit is not None:
            return hit
        acts = compute()
        self.put(key, acts, meta={"model_id": model_id, "n_prompts": len(prompts),
                                  "config_fingerprint": cfg.fingerprint()})
        return acts
