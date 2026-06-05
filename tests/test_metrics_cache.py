"""Metrics (center/bottleneck/union + Iron Law) and the activation cache."""
import numpy as np
import pytest

from actopo import FROZEN_V5
from actopo.metrics import center_distance, bottleneck_distance, union_test, union_verdict
from actopo.cache import ActivationCache, cache_key


def _two_loops(dim=8, seed=0):
    """Two clearly distinct circular point clouds embedded in `dim` dims."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    a = np.zeros((120, dim), dtype=np.float32)
    a[:, 0], a[:, 1] = np.cos(t), np.sin(t)
    b = np.zeros((120, dim), dtype=np.float32)
    b[:, 2], b[:, 3] = np.cos(t), np.sin(t)
    b += 10.0  # shift far away
    return a + 0.01 * rng.standard_normal(a.shape), b + 0.01 * rng.standard_normal(b.shape)


def test_center_distance_normalized_symmetry():
    a, b = _two_loops()
    assert center_distance(a, b) == center_distance(b, a)
    assert center_distance(a, a) == pytest.approx(0.0, abs=1e-6)


def test_union_verdict_thresholds():
    # union preserves both loops → SEPARATE
    assert union_verdict(5, 5, 9, FROZEN_V5) == "SEPARATE"
    # union collapses to ~max → SHARED
    assert union_verdict(5, 5, 5, FROZEN_V5) == "SHARED"
    # in between → MIXED
    assert union_verdict(5, 5, 7, FROZEN_V5) == "MIXED"


def test_union_iron_law_raises_on_dim_mismatch():
    a = np.zeros((50, 8), dtype=np.float32)
    b = np.zeros((50, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="Iron Law"):
        union_test(a, b, FROZEN_V5)


def test_union_warns_when_not_same_basis():
    a, b = _two_loops()
    with pytest.warns(UserWarning, match="Iron Law"):
        union_test(a, b, FROZEN_V5, same_basis=False)


def test_bottleneck_self_is_zero():
    a, _ = _two_loops()
    out = bottleneck_distance(a, a, FROZEN_V5)
    assert out["bottleneck_raw"] == pytest.approx(0.0, abs=1e-6)


def test_cache_roundtrip_and_key_depends_on_config(tmp_path):
    c = ActivationCache(tmp_path)
    prompts = ["a", "b", "c"]
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return arr

    out1 = c.get_or_compute("org/model", prompts, FROZEN_V5, compute)
    out2 = c.get_or_compute("org/model", prompts, FROZEN_V5, compute)
    assert np.array_equal(out1, arr) and np.array_equal(out2, arr)
    assert calls["n"] == 1  # second call served from cache

    # changing the protocol changes the key (invalidates cache)
    k1 = cache_key("org/model", prompts, FROZEN_V5)
    k2 = cache_key("org/model", prompts, FROZEN_V5.with_(betti_eps_frac=0.05))
    assert k1 != k2
