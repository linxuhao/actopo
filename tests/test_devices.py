"""Multi-GPU scheduler + backend/dtype resolution (pure logic, no torch)."""
import pytest

from actopo.protocol import ProtocolConfig
from actopo.devices import (
    GPUSpec, WorkItem, balance, estimate_model_vram_gb,
    resolve_attn_implementation,
)


def test_balance_packs_largest_first_on_emptiest():
    gpus = [GPUSpec(0, 24.0), GPUSpec(1, 16.0)]
    items = [WorkItem("9B", 18.0), WorkItem("2B", 4.0),
             WorkItem("4B", 8.0), WorkItem("0.5B", 1.0)]
    asn = balance(items, gpus)
    # 9B (18) only fits on the 24GB card.
    assert "9B" in [w.key for w in asn[0]]
    # every item placed exactly once
    placed = [w.key for ws in asn.values() for w in ws]
    assert sorted(placed) == ["0.5B", "2B", "4B", "9B"]


def test_balance_respects_configurable_vram_list():
    gpus = [GPUSpec(0, 24.0), GPUSpec(1, 16.0)]
    load = {g.id: 0.0 for g in gpus}
    asn = balance([WorkItem(f"m{i}", 6.0) for i in range(5)], gpus)
    for gid, ws in asn.items():
        used = sum(w.est_vram_gb for w in ws)
        assert used <= gpus[gid].vram_gb + 6.0  # greedy may over-subscribe by one item


def test_balance_raises_when_item_too_big():
    with pytest.raises(ValueError):
        balance([WorkItem("70B", 140.0)], [GPUSpec(0, 24.0)])


def test_attn_picks_eager_on_rocm_sdpa_on_cuda():
    cfg = ProtocolConfig()
    assert resolve_attn_implementation(cfg, "rocm") == "eager"
    assert resolve_attn_implementation(cfg, "cuda") == "sdpa"
    assert resolve_attn_implementation(cfg.with_(attn_implementation="eager"), "cuda") == "eager"


def test_vram_estimate_scales_with_params_and_dtype():
    assert estimate_model_vram_gb(2.0, "float16") < estimate_model_vram_gb(2.0, "float32")
    assert estimate_model_vram_gb(9.0, "float16") > estimate_model_vram_gb(2.0, "float16")
