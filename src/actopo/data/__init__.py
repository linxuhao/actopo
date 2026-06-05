"""Bundled mini example data — doubles as the documented example and as
deterministic integration/regression fixtures.

Contents (shipped in the wheel) — a base vs instruct duo of ONE model, the
paper's core comparison (does alignment reshape reasoning topology?):
  - example_prompts.json  : 40 reasoning + 40 control prompts (subset of paper set)
  - example_base.npy      : 600 reasoning activations, Qwen2.5-0.5B (base), L/2, fp16
  - example_instruct.npy  : 600 reasoning activations, Qwen2.5-0.5B-Instruct, L/2, fp16

These are small subsamples — illustrative and reproducible, NOT the full
1319-point protocol clouds. Use them to learn the API and to smoke-test a build.
"""
from __future__ import annotations

import json
from importlib import resources
from typing import Dict, List

import numpy as np

_PKG = "actopo.data"


def load_example_prompts() -> Dict[str, List[str]]:
    """Return {"reasoning": [...], "control": [...]} example prompt lists."""
    with resources.files(_PKG).joinpath("example_prompts.json").open() as f:
        return json.load(f)


def load_example_cloud(kind: str = "base") -> np.ndarray:
    """Load a bundled example reasoning cloud as float32 (n=600, dim=896).

    kind: "base" (Qwen2.5-0.5B) | "instruct" (Qwen2.5-0.5B-Instruct).
    """
    if kind not in ("base", "instruct"):
        raise ValueError(f"kind must be 'base' or 'instruct', got {kind!r}")
    with resources.files(_PKG).joinpath(f"example_{kind}.npy").open("rb") as f:
        return np.load(f).astype(np.float32)


__all__ = ["load_example_prompts", "load_example_cloud"]
