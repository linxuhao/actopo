"""Persistent-homology measurement on point clouds. Pure CPU, no torch.

This is the canonical implementation. Every β₁ / survival / PHI number in the
paper comes from here. The functions mirror the original `compute_betti.py`
semantics exactly (validated by the golden tests against `betti_v3.json`),
but are parameterised by a `ProtocolConfig` so the constants live in one place.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Sequence
import os

import numpy as np

from .protocol import ProtocolConfig, FROZEN_V5


# --------------------------------------------------------------------------- #
# ε_max — the scale of the point cloud
# --------------------------------------------------------------------------- #
def eps_max(points: np.ndarray, cfg: ProtocolConfig = FROZEN_V5) -> float:
    """Maximum pairwise distance over the cloud (defines the filtration scale)."""
    from sklearn.metrics import pairwise_distances

    points = np.ascontiguousarray(points, dtype=np.float32)
    # pairwise_distances is exact and matches the original pipeline; for very
    # large n a chunked reduction could be substituted without changing values.
    return float(np.max(pairwise_distances(points, metric=cfg.metric)))


# --------------------------------------------------------------------------- #
# Persistence diagram (pluggable backend)
# --------------------------------------------------------------------------- #
def persistence_diagram(points: np.ndarray, cfg: ProtocolConfig = FROZEN_V5) -> List[np.ndarray]:
    """Return per-dimension persistence diagrams [H0, H1, ...] as (n,2) arrays."""
    points = np.ascontiguousarray(points, dtype=np.float32)
    os.environ.setdefault("OMP_NUM_THREADS", str(cfg.cpu_workers))

    if cfg.ph_backend == "ripser":
        import warnings
        from ripser import ripser

        with warnings.catch_warnings():
            # activation clouds are points-in-high-dim (dim > n is normal);
            # ripser's "more columns than rows" hint is noise for our use.
            warnings.filterwarnings("ignore", message=".*more columns than rows.*")
            return ripser(points, maxdim=cfg.maxdim, metric=cfg.metric)["dgms"]
    elif cfg.ph_backend == "gudhi":
        return _gudhi_diagram(points, cfg)
    elif cfg.ph_backend == "ripserpp":
        return _ripserpp_diagram(points, cfg)
    raise ValueError(f"unknown ph_backend: {cfg.ph_backend}")


def _gudhi_diagram(points: np.ndarray, cfg: ProtocolConfig) -> List[np.ndarray]:
    import gudhi  # optional dependency

    rc = gudhi.RipsComplex(points=points)
    st = rc.create_simplex_tree(max_dimension=cfg.maxdim + 1)
    st.compute_persistence()
    dgms = [[] for _ in range(cfg.maxdim + 1)]
    for dim, (birth, death) in st.persistence():
        if dim <= cfg.maxdim:
            dgms[dim].append([birth, death])
    return [np.array(d, dtype=float).reshape(-1, 2) for d in dgms]


def _ripserpp_diagram(points: np.ndarray, cfg: ProtocolConfig) -> List[np.ndarray]:
    import ripserplusplus as rpp  # optional GPU dependency

    res = rpp.run(f"--dim {cfg.maxdim}", points)
    return [np.asarray([[b, d] for b, d in res[k]], dtype=float).reshape(-1, 2)
            for k in sorted(res)]


# --------------------------------------------------------------------------- #
# Lifetimes / β₁ / survival
# --------------------------------------------------------------------------- #
def lifetimes(diagram_dim: np.ndarray) -> np.ndarray:
    """death - birth for a single-dimension diagram; drops non-positive bars."""
    if diagram_dim.size == 0:
        return np.empty(0, dtype=float)
    lt = diagram_dim[:, 1] - diagram_dim[:, 0]
    return lt[np.isfinite(lt) & (lt > 0)]


@dataclass
class PersistenceResult:
    """β₁ measurement for one point cloud, with everything needed to audit it."""
    n_points: int
    dim: int
    eps_max: float
    eps_pred: float            # betti_eps_frac * eps_max
    beta1_raw: int             # all H1 bars (matches original pipeline)
    beta1: int                 # bars with lifetime > eps_pred
    survival_eps: float        # survival_eps_frac * eps_max
    survival_count: int        # bars with lifetime > survival_eps
    survival_rate: float       # survival_count / beta1_raw * 100
    config_fingerprint: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def measure(points: np.ndarray, cfg: ProtocolConfig = FROZEN_V5,
            dim: int = 1) -> PersistenceResult:
    """Full β₁ + survival measurement for one point cloud.

    Reproduces the original `compute_betti.py` numbers exactly:
        beta1_raw = len(dgms[dim])
        beta1     = #(lifetime > betti_eps_frac * eps_max)
    """
    points = np.ascontiguousarray(points, dtype=np.float32)
    if points.shape[0] < 10:
        raise ValueError(f"too few points: {points.shape[0]}")
    if np.isnan(points).any():
        raise ValueError("point cloud contains NaN")

    emax = eps_max(points, cfg)
    e_pred = cfg.betti_eps_frac * emax
    e_surv = cfg.survival_eps_frac * emax

    dgms = persistence_diagram(points, cfg)
    bars = dgms[dim] if dim < len(dgms) else np.empty((0, 2))

    beta1_raw = int(len(bars))                       # match original: count ALL bars
    lt = lifetimes(bars)
    beta1 = int(np.sum(lt > e_pred))
    surv_count = int(np.sum(lt > e_surv))

    return PersistenceResult(
        n_points=int(points.shape[0]),
        dim=dim,
        eps_max=round(emax, 4),
        eps_pred=round(e_pred, 4),
        beta1_raw=beta1_raw,
        beta1=beta1,
        survival_eps=round(e_surv, 4),
        survival_count=surv_count,
        survival_rate=round(surv_count / beta1_raw * 100, 1) if beta1_raw else 0.0,
        config_fingerprint=cfg.fingerprint(),
    )


def survival_curve(points: np.ndarray, cfg: ProtocolConfig = FROZEN_V5,
                   dim: int = 1) -> dict:
    """β₁(ε) across `n_eps_steps` thresholds from 0 to ε_max (feature lifetimes)."""
    points = np.ascontiguousarray(points, dtype=np.float32)
    emax = eps_max(points, cfg)
    dgms = persistence_diagram(points, cfg)
    lt = lifetimes(dgms[dim] if dim < len(dgms) else np.empty((0, 2)))
    levels = np.linspace(0, emax, cfg.n_eps_steps)
    survival = [int(np.sum(lt > e)) for e in levels]
    return {
        "eps_max": round(emax, 4),
        "beta1_raw": int(len(lt)),
        "eps_levels": [round(float(e), 4) for e in levels],
        "survival": survival,
    }


def phi(points_r: np.ndarray, points_h: np.ndarray,
        cfg: ProtocolConfig = FROZEN_V5) -> Optional[float]:
    """Persistence Hierarchy Index = survival_rate(R) / survival_rate(H).

    Single canonical definition, using `survival_eps_frac`. >1 = healthy
    (reasoning more persistent than hallucination); <1 = structural collapse.
    """
    r = measure(points_r, cfg)
    h = measure(points_h, cfg)
    if h.survival_rate <= 0:
        return None
    return round(r.survival_rate / h.survival_rate, 2)
