"""End-to-end integration on real small models: load → extract → topology.

Uses genuine small Qwen checkpoints (the paper's families) as both example and
test subjects. Needs `actopo[extract]` (torch + transformers) and the Hub;
skips cleanly when torch is missing or a download fails (e.g. offline CI).

The headline test reproduces THE padding bug end-to-end on a real model:
batched (padded) extraction must equal per-prompt (unpadded) extraction.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from actopo import FROZEN_V5, measure
from actopo.models import load_model, resolve_layer
from actopo.extract import extract_activations
from actopo.data import load_example_prompts

pytestmark = pytest.mark.integration

# A base vs instruct duo of ONE model — the paper's core comparison, and the
# instruct member exercises the chat-template extraction path. Both rotary, so
# batched extraction is exact. Swap freely (e.g. Qwen3-0.6B, Qwen3.5-0.8B).
BASE = "Qwen/Qwen2.5-0.5B"
INSTRUCT = "Qwen/Qwen2.5-0.5B-Instruct"

CPU = FROZEN_V5.with_(device="cpu", dtype="float32")
CPU_CHAT = CPU.with_(use_chat_template=True)   # for instruct extraction


@pytest.fixture(scope="module")
def prompts():
    return load_example_prompts()["reasoning"][:5]


def _load(model_id):
    try:
        return load_model(model_id, CPU)
    except Exception as e:  # offline / hub failure → skip, don't fail
        pytest.skip(f"could not load {model_id}: {e}")


@pytest.mark.parametrize("model_id,cfg", [(BASE, CPU), (INSTRUCT, CPU_CHAT)])
def test_pipeline_runs_end_to_end(model_id, cfg, prompts):
    model, tok = _load(model_id)
    layer = resolve_layer(model, cfg)              # exercises model.model.layers
    assert 0 <= layer <= model.config.num_hidden_layers
    acts = extract_activations(model, tok, prompts, cfg, batch_size=3)
    assert acts.shape == (len(prompts), model.config.hidden_size)
    assert acts.dtype == np.float32 and np.isfinite(acts).all()
    # topology layer consumes the cloud (inflate so ripser has ≥10 points)
    assert measure(np.repeat(acts, 30, axis=0), CPU).beta1_raw >= 0


def test_instruct_uses_chat_template(prompts):
    """The instruct member runs the chat-template path; base runs raw text.
    They must produce different activations for the same prompts."""
    bm, bt = _load(BASE)
    im, it = _load(INSTRUCT)
    base_acts = extract_activations(bm, bt, prompts, CPU, batch_size=3)
    inst_acts = extract_activations(im, it, prompts, CPU_CHAT, batch_size=3)
    assert base_acts.shape == inst_acts.shape
    assert not np.allclose(base_acts, inst_acts)


def test_extraction_is_deterministic(prompts):
    model, tok = _load(BASE)
    a = extract_activations(model, tok, prompts, CPU, batch_size=3)
    b = extract_activations(model, tok, prompts, CPU, batch_size=3)
    assert np.allclose(a, b, atol=1e-5)


def test_batched_equals_unbatched_THE_padding_bug(prompts):
    """Core regression, end-to-end on a real model: batched (padded) extraction
    must equal per-prompt (unpadded) extraction. The old `hidden[:, -1, :]`
    read PAD states for short prompts and would FAIL this."""
    model, tok = _load(BASE)
    batched = extract_activations(model, tok, prompts, CPU, batch_size=len(prompts))
    single = np.concatenate(
        [extract_activations(model, tok, [p], CPU, batch_size=1) for p in prompts],
        axis=0,
    )
    assert batched.shape == single.shape
    assert np.allclose(batched, single, atol=1e-3), "padding handling diverged"
