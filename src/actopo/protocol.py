"""Single source of truth for every measurement constant.

The whole point of this module: there is exactly ONE place where the
measurement protocol is defined. Every function in `actopo` takes a
`ProtocolConfig`, so a constant can never silently diverge between two call
sites (the failure mode that produced inconsistent β₁ across our own scripts).

`FROZEN_V5` is the exact protocol used in the paper. Do not mutate it.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from typing import Optional
import hashlib
import json

# Bump when the *semantics* of a field change in a way that affects numbers.
PROTOCOL_SCHEMA_VERSION = "v5"


@dataclass(frozen=True)
class ProtocolConfig:
    """Frozen, hashable description of how to measure activation topology.

    Two distinct ε thresholds exist on purpose and are named explicitly:
      - `betti_eps_frac`     : a feature counts toward β₁ if its lifetime
                               exceeds this fraction of ε_max.
      - `survival_eps_frac`  : the (more permissive) threshold used for the
                               survival rate that feeds PHI.
    Conflating these two was a real bug; keeping them separate and named
    prevents it.
    """

    # ---- Topology --------------------------------------------------------
    betti_eps_frac: float = 0.03          # β₁ = #(lifetime > betti_eps_frac * eps_max)
    survival_eps_frac: float = 0.01       # survival/PHI threshold
    maxdim: int = 1                       # ripser maxdim (H0..H_maxdim)
    metric: str = "euclidean"             # pairwise distance metric for ε_max
    ph_backend: str = "ripser"            # "ripser" | "gudhi" | "ripserpp"
    n_eps_steps: int = 50                 # resolution of the persistence curve
    eps_max_scope: str = "all"            # "all" points define ε_max (vs subsample)
    union_separate_frac: float = 0.8      # β₁(A∪B) ≥ frac·(β₁A+β₁B) ⇒ SEPARATE
    union_shared_frac: float = 1.2        # β₁(A∪B) ≤ frac·max(β₁A,β₁B) ⇒ SHARED

    # ---- Extraction ------------------------------------------------------
    layer_frac: float = 0.5               # L/2 by default
    layer_index: Optional[int] = None     # explicit layer overrides layer_frac
    token_aggregation: str = "last"       # "last" | "mean" | "index" | "max"
    token_index: int = -1                 # used when token_aggregation == "index"
    use_chat_template: bool = False       # apply tokenizer chat template (instruct)
    max_length: int = 1024
    padding_side: str = "left"            # extraction is mask-based regardless;
                                          # "left" also keeps generation correct
    n_prompts: int = 1319                 # canonical point-cloud size

    # ---- Hardware --------------------------------------------------------
    device: str = "auto"                  # "auto" | "cuda" | "rocm" | "mps" | "cpu"
    dtype: str = "float16"                # "float16" | "bfloat16" | "float32"
    attn_implementation: str = "auto"     # "auto" picks eager on rocm, sdpa on cuda
    rocm_gfx_override: Optional[str] = "11.0.0"  # HSA_OVERRIDE_GFX_VERSION on ROCm

    # ---- Reproducibility / resources ------------------------------------
    seed: int = 0
    deterministic: bool = True
    cpu_workers: int = 4                  # parallelism for the (pure-CPU) topology stage

    # ---- Provenance ------------------------------------------------------
    protocol_version: str = PROTOCOL_SCHEMA_VERSION

    # --------------------------------------------------------------------- #
    def __post_init__(self) -> None:
        if not 0 < self.betti_eps_frac < 1:
            raise ValueError(f"betti_eps_frac must be in (0,1), got {self.betti_eps_frac}")
        if not 0 < self.survival_eps_frac < 1:
            raise ValueError(f"survival_eps_frac must be in (0,1), got {self.survival_eps_frac}")
        if self.token_aggregation not in {"last", "mean", "index", "max"}:
            raise ValueError(f"bad token_aggregation: {self.token_aggregation}")
        if self.device not in {"auto", "cuda", "rocm", "mps", "cpu"}:
            raise ValueError(f"bad device: {self.device}")
        if self.dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError(f"bad dtype: {self.dtype}")
        if self.padding_side not in {"left", "right"}:
            raise ValueError(f"bad padding_side: {self.padding_side}")

    # ---- helpers ---------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def with_(self, **changes) -> "ProtocolConfig":
        """Return a copy with overrides (e.g. cfg.with_(device='cuda'))."""
        return replace(self, **changes)

    def fingerprint(self) -> str:
        """Stable short hash of the config — used in cache keys and provenance."""
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def is_frozen_v5(self) -> bool:
        """True iff this config matches the published frozen protocol exactly."""
        return self.fingerprint() == FROZEN_V5.fingerprint()


# The exact protocol used in the paper. Treat as immutable.
FROZEN_V5 = ProtocolConfig()
