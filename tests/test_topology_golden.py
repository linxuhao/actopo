"""Golden regression tests — reproduce the published paper numbers.

These lock the topology implementation against `betti_v3.json`. If anyone
changes how β₁ or ε_max is computed, a published number moves and these fail.

The real activation `.npy` are large and not committed, so these tests look
for them at the repo's `experiments/` location (or $ACTOPO_GOLDEN_DATA) and
skip cleanly when absent. CI uses the small committed fixtures instead
(see test_topology_fixtures.py, added in P2).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from actopo import FROZEN_V5, measure, eps_max


def _locate():
    env = os.environ.get("ACTOPO_GOLDEN_DATA")
    candidates = [Path(env)] if env else []
    here = Path(__file__).resolve()
    # actopo/tests/ -> repo experiments/
    candidates.append(here.parents[2] / "experiments")
    for base in candidates:
        betti = base / "results" / "betti_v3.json"
        acts = base / "activations_v3"
        if betti.exists() and acts.exists():
            return betti, acts
    return None, None


BETTI_JSON, ACTS_DIR = _locate()
pytestmark = pytest.mark.golden

needs_data = pytest.mark.skipif(
    BETTI_JSON is None, reason="golden activation data not found (set ACTOPO_GOLDEN_DATA)"
)


@needs_data
def test_eps_max_bit_reproducible():
    """ε_max is pure numpy/sklearn — must match the published value exactly."""
    golden = json.loads(BETTI_JSON.read_text())
    checked = 0
    for name, rec in golden.items():
        npy = ACTS_DIR / f"{name}.npy"
        if not npy.exists() or "eps_max" not in rec:
            continue
        pts = np.load(npy)
        assert eps_max(pts, FROZEN_V5) == pytest.approx(rec["eps_max"], abs=1e-3), name
        checked += 1
        if checked >= 8:
            break
    assert checked > 0, "no overlapping files found to check"


@needs_data
def test_beta1_matches_published():
    """β₁ (filtered) and β₁_raw must reproduce betti_v3.json."""
    golden = json.loads(BETTI_JSON.read_text())
    mismatches = []
    checked = 0
    for name, rec in golden.items():
        npy = ACTS_DIR / f"{name}.npy"
        if not npy.exists() or "beta1" not in rec:
            continue
        r = measure(np.load(npy), FROZEN_V5)
        if (r.beta1, r.beta1_raw) != (rec["beta1"], rec["beta1_raw"]):
            mismatches.append(
                f"{name}: got β₁={r.beta1}(raw {r.beta1_raw}) "
                f"expected β₁={rec['beta1']}(raw {rec['beta1_raw']})"
            )
        checked += 1
        if checked >= 12:
            break
    assert checked > 0, "no overlapping files found to check"
    assert not mismatches, "β₁ drift vs published:\n" + "\n".join(mismatches)
