"""actopo — Activation Topology.

Reproducible persistent-homology measurement of LLM activation manifolds.
One protocol object, one extraction function, one topology implementation —
so β₁ / survival / PHI numbers stay consistent across every experiment.

Quickstart (topology only, CPU)::

    import numpy as np
    from actopo import FROZEN_V5, measure

    pts = np.load("reasoning.npy")
    r = measure(pts, FROZEN_V5)
    print(r.beta1, r.beta1_raw, r.eps_pred)
"""

__version__ = "0.1.0"

from .protocol import ProtocolConfig, FROZEN_V5, PROTOCOL_SCHEMA_VERSION
from .topology import (
    measure,
    PersistenceResult,
    eps_max,
    persistence_diagram,
    lifetimes,
    survival_curve,
    phi,
)
from .provenance import stamp, verify, Provenance
from .io import save_result, load_result
from .extract import extract_activations, select_tokens, last_token_indices
from .devices import (
    detect_backend,
    list_gpus,
    balance,
    GPUSpec,
    WorkItem,
    estimate_model_vram_gb,
)
from .metrics import center_distance, bottleneck_distance, union_test, union_verdict
from .cache import ActivationCache, cache_key

__all__ = [
    "__version__",
    "ProtocolConfig",
    "FROZEN_V5",
    "PROTOCOL_SCHEMA_VERSION",
    "measure",
    "PersistenceResult",
    "eps_max",
    "persistence_diagram",
    "lifetimes",
    "survival_curve",
    "phi",
    "stamp",
    "verify",
    "Provenance",
    "save_result",
    "load_result",
    # extraction (GPU stage)
    "extract_activations",
    "select_tokens",
    "last_token_indices",
    # hardware / scheduling
    "detect_backend",
    "list_gpus",
    "balance",
    "GPUSpec",
    "WorkItem",
    "estimate_model_vram_gb",
    # five-dimension metrics
    "center_distance",
    "bottleneck_distance",
    "union_test",
    "union_verdict",
    # caching
    "ActivationCache",
    "cache_key",
]
