"""The five-dimensional characterisation of activation manifolds.

  1. Position  — center_distance      (where in activation space)
  2. Shape     — bottleneck_distance  (barcode similarity, coordinate-free)
  3. Angle     — union_test           (do regions overlap; Iron-Law guarded)
  (Density = β₁ and Persistence = survival/PHI live in topology.py.)

All numbers reproduce the original tools' semantics; the Iron Law is enforced
in code so cross-basis unions can't silently produce false SHARED verdicts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import warnings

import numpy as np

from .protocol import ProtocolConfig, FROZEN_V5
from .topology import eps_max, persistence_diagram, lifetimes


# --------------------------------------------------------------------------- #
# 1. Position — center distance
# --------------------------------------------------------------------------- #
def center_distance(a: np.ndarray, b: np.ndarray, normalized: bool = True) -> float:
    """Distance between cloud centroids, normalised by their mean norm.

    Matches center_distance_all.py: d / ((‖c_a‖+‖c_b‖)/2).
    """
    ca = np.asarray(a, dtype=np.float32).mean(axis=0)
    cb = np.asarray(b, dtype=np.float32).mean(axis=0)
    d = float(np.linalg.norm(ca - cb))
    if not normalized:
        return round(d, 6)
    denom = (np.linalg.norm(ca) + np.linalg.norm(cb)) / 2
    return round(d / denom, 4) if denom > 0 else 0.0


# --------------------------------------------------------------------------- #
# 2. Shape — bottleneck distance
# --------------------------------------------------------------------------- #
def _h1(points: np.ndarray, cfg: ProtocolConfig):
    points = np.ascontiguousarray(points, dtype=np.float32)
    emax = eps_max(points, cfg)
    dgms = persistence_diagram(points, cfg)
    h1 = dgms[1] if len(dgms) > 1 else np.zeros((0, 2))
    return h1, emax, cfg.betti_eps_frac * emax


def _filter(diag: np.ndarray, eps_pred: Optional[float]) -> np.ndarray:
    if diag.size == 0:
        return np.zeros((0, 2))
    if eps_pred is None:
        return np.asarray(diag, dtype=float)
    keep = (diag[:, 1] - diag[:, 0]) > eps_pred
    out = diag[keep]
    return out if out.size else np.zeros((0, 2))


def bottleneck_distance(a: np.ndarray, b: np.ndarray,
                        cfg: ProtocolConfig = FROZEN_V5,
                        filtered: bool = True) -> dict:
    """Bottleneck distance between H₁ barcodes (coordinate-free shape metric).

    Returns raw + filtered (ε_pred per cloud) + scale-normalised distances.
    """
    from persim import bottleneck

    h1_a, _, ep_a = _h1(a, cfg)
    h1_b, _, ep_b = _h1(b, cfg)

    raw = float(bottleneck(_filter(h1_a, None), _filter(h1_b, None)))
    filt = float(bottleneck(_filter(h1_a, ep_a), _filter(h1_b, ep_b)))
    max_eps = max(ep_a, ep_b)
    return {
        "bottleneck_raw": round(raw, 6),
        "bottleneck_filtered": round(filt, 6),
        "bottleneck_normalized": round(filt / max_eps, 4) if max_eps > 0 else filt,
        "eps_pred_a": round(ep_a, 4),
        "eps_pred_b": round(ep_b, 4),
    }


# --------------------------------------------------------------------------- #
# 3. Angle — union test (with the Iron Law)
# --------------------------------------------------------------------------- #
def _betti1_at(points: np.ndarray, cfg: ProtocolConfig,
               eps_pred: Optional[float]) -> tuple[int, float]:
    points = np.ascontiguousarray(points, dtype=np.float32)
    emax = eps_max(points, cfg)
    ep = cfg.betti_eps_frac * emax if eps_pred is None else eps_pred
    dgms = persistence_diagram(points, cfg)
    h1 = dgms[1] if len(dgms) > 1 else np.zeros((0, 2))
    lt = lifetimes(h1)
    return int(np.sum(lt > ep)), emax


def union_test(a: np.ndarray, b: np.ndarray,
               cfg: ProtocolConfig = FROZEN_V5,
               independent_eps: bool = False,
               same_basis: bool = True) -> dict:
    """β₁(A), β₁(B), β₁(A∪B) → SEPARATE / SHARED / MIXED.

    THE IRON LAW: manifold union via point-cloud concatenation is only valid
    when A and B share a coordinate basis (same model, same weights, same
    hidden dim). Cross-basis unions inflate ε_max → false SHARED. This function
    refuses mismatched dims and warns unless you assert `same_basis=True`.

    independent_eps=False (same-model prompt pairs): all clouds use A's ε_pred.
    independent_eps=True  (same-dim, different model): each cloud uses its own.
    """
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    if a.shape[1] != b.shape[1]:
        raise ValueError(
            f"Iron Law violation: hidden dims differ ({a.shape[1]} vs {b.shape[1]}). "
            "Union is invalid across bases; use bottleneck_distance instead."
        )
    if not same_basis and not independent_eps:
        warnings.warn(
            "union_test on clouds you did not assert as same-basis: cross-model "
            "union can produce false SHARED via ε_pred inflation (Iron Law). "
            "Pass independent_eps=True and interpret with care, or use bottleneck.",
            stacklevel=2,
        )

    union = np.concatenate([a, b], axis=0)
    if independent_eps:
        ba, _ = _betti1_at(a, cfg, None)
        bb, _ = _betti1_at(b, cfg, None)
        bu, _ = _betti1_at(union, cfg, None)
        eps_mode = "independent"
    else:
        _, emax_a = _betti1_at(a, cfg, None)
        ref = cfg.betti_eps_frac * emax_a
        ba, _ = _betti1_at(a, cfg, ref)
        bb, _ = _betti1_at(b, cfg, ref)
        bu, _ = _betti1_at(union, cfg, ref)
        eps_mode = f"shared({round(ref, 4)})"

    verdict = union_verdict(ba, bb, bu, cfg)
    intersection = ba + bb - bu                         # Mayer–Vietoris estimate
    overlap_pct = round(intersection / max(ba, bb) * 100, 1) if max(ba, bb) > 0 else 0.0
    return {
        "beta1_a": ba, "beta1_b": bb, "beta1_union": bu,
        "verdict": verdict, "overlap_pct": overlap_pct, "eps_mode": eps_mode,
    }


def union_verdict(ba: int, bb: int, bu: int, cfg: ProtocolConfig = FROZEN_V5) -> str:
    """SEPARATE if union preserves both; SHARED if it collapses; else MIXED."""
    if bu >= cfg.union_separate_frac * (ba + bb):
        return "SEPARATE"
    if bu <= cfg.union_shared_frac * max(ba, bb):
        return "SHARED"
    return "MIXED"
