"""Integration of the topology + metrics layer on the bundled REAL duo.

Offline, CPU-only — runs everywhere. The bundled clouds are a base vs instruct
duo of one model (Qwen2.5-0.5B), so this both locks regression numbers AND is
the executable form of the README example: alignment EXPANDS β₁ here, while
base and instruct stay in the same topological region (Base∪Inst SHARED).
"""
import numpy as np
import pytest

from actopo import FROZEN_V5, measure
from actopo.metrics import center_distance, union_test, bottleneck_distance
from actopo.data import load_example_prompts, load_example_cloud

pytestmark = pytest.mark.golden


def test_bundled_prompts_shape():
    p = load_example_prompts()
    assert set(p) == {"reasoning", "control"}
    assert len(p["reasoning"]) == 40 and len(p["control"]) == 40
    assert all(isinstance(s, str) and s for s in p["reasoning"])


def test_bundled_clouds_shape_and_dtype():
    base = load_example_cloud("base")
    inst = load_example_cloud("instruct")
    assert base.shape == (600, 896) and inst.shape == (600, 896)
    assert base.dtype == np.float32          # loader upcasts from stored fp16
    with pytest.raises(ValueError):
        load_example_cloud("nope")


def test_betti_regression_locked():
    """Exact β₁ the bundled duo yields under FROZEN_V5 (catches any drift)."""
    b = measure(load_example_cloud("base"), FROZEN_V5)
    i = measure(load_example_cloud("instruct"), FROZEN_V5)
    assert (b.beta1, b.beta1_raw) == (12, 452)
    assert (i.beta1, i.beta1_raw) == (50, 617)
    assert b.eps_max == pytest.approx(11.4204, abs=1e-3)
    assert i.eps_max == pytest.approx(5.5587, abs=1e-3)


def test_alignment_expands_topology():
    """Paper finding (Qwen2.5-0.5B): instruct β₁ > base β₁ — alignment EXPANDS."""
    b = measure(load_example_cloud("base"), FROZEN_V5)
    i = measure(load_example_cloud("instruct"), FROZEN_V5)
    assert i.beta1 > b.beta1


def test_base_and_instruct_share_region():
    """Base∪Inst is SHARED (independent ε per cloud): alignment changes β₁
    WITHIN the same topological region rather than relocating it."""
    base, inst = load_example_cloud("base"), load_example_cloud("instruct")
    u = union_test(base, inst, FROZEN_V5, independent_eps=True, same_basis=True)
    assert u["verdict"] == "SHARED"
    assert center_distance(base, inst) == pytest.approx(0.6204, abs=1e-3)


def test_measure_is_deterministic_on_example():
    base = load_example_cloud("base")
    a, b = measure(base, FROZEN_V5), measure(base, FROZEN_V5)
    assert (a.beta1, a.beta1_raw, a.eps_max) == (b.beta1, b.beta1_raw, b.eps_max)
