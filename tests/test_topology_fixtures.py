"""CI-safe golden tests: deterministic synthetic clouds with known homology.

No external data needed, so these run in CI on CPU. They lock the measurement
math AND encode the paper's Experiment-0 baseline (Gaussian noise → β₁ = 0).
"""
import numpy as np
import pytest

from actopo import FROZEN_V5, measure

pytestmark = pytest.mark.golden


def _circle(n=200, r=1.0, dim=16, center=0.0, seed=0, noise=0.01):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.zeros((n, dim), dtype=np.float32)
    pts[:, 0], pts[:, 1] = r * np.cos(t), r * np.sin(t)
    return pts + center + noise * rng.standard_normal((n, dim)).astype(np.float32)


def test_gaussian_noise_has_no_loops():
    """Paper baseline (Exp-0): isotropic Gaussian at realistic activation
    dimensionality → β₁ = 0. The effect is dimension-dependent — at high dim
    points are near-equidistant so no loop survives the 0.03·ε_max filter.
    (At low dim, random data *does* produce spurious loops; see below.)"""
    rng = np.random.default_rng(42)
    pts = rng.standard_normal((500, 2048)).astype(np.float32)
    assert measure(pts, FROZEN_V5).beta1 == 0


def test_low_dim_gaussian_is_not_zero():
    """Guard the subtlety: the β₁=0 baseline is NOT true at low dimension."""
    rng = np.random.default_rng(42)
    pts = rng.standard_normal((400, 16)).astype(np.float32)
    assert measure(pts, FROZEN_V5).beta1 > 0


def test_single_circle_is_one_loop():
    assert measure(_circle(seed=1), FROZEN_V5).beta1 == 1


def test_two_separated_circles_are_two_loops():
    # Separation must be comparable to the loop scale: a huge gap would inflate
    # ε_max and filter the loops away (the same ε-inflation behind the Iron Law).
    a = _circle(seed=2, center=0.0)
    b = _circle(seed=3, center=4.0)
    pts = np.concatenate([a, b], axis=0)
    assert measure(pts, FROZEN_V5).beta1 == 2


def test_betti_is_deterministic():
    pts = _circle(seed=7)
    r1 = measure(pts, FROZEN_V5)
    r2 = measure(pts, FROZEN_V5)
    assert (r1.beta1, r1.beta1_raw, r1.eps_max) == (r2.beta1, r2.beta1_raw, r2.eps_max)


def test_threshold_semantics_are_named_and_distinct():
    """β₁ uses 0.03·ε_max; survival uses 0.01·ε_max — never conflated."""
    pts = _circle(seed=9)
    r = measure(pts, FROZEN_V5)
    assert r.eps_pred == pytest.approx(0.03 * r.eps_max, rel=1e-3)
    assert r.survival_eps == pytest.approx(0.01 * r.eps_max, rel=1e-3)
    assert r.survival_eps < r.eps_pred
