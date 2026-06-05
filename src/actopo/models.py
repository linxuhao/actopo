"""Canonical model loading — one place that knows about dtype/attention/device.

Keeps the ROCm/CUDA/MPS specifics out of every experiment script.
"""
from __future__ import annotations

from typing import Optional, Tuple

from .protocol import ProtocolConfig, FROZEN_V5
from .devices import (
    detect_backend,
    resolve_attn_implementation,
    resolve_torch_dtype,
    torch_device_string,
    setup_environment,
)


def load_model(hf_id: str, cfg: ProtocolConfig = FROZEN_V5,
               gpu_id: int = 0) -> Tuple[object, object]:
    """Load (model, tokenizer) with the protocol's dtype/attention/device.

    Sets pad_token, padding_side and eval mode. Honours ROCm env + determinism.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    backend = setup_environment(cfg)
    attn = resolve_attn_implementation(cfg, backend)
    dtype = resolve_torch_dtype(cfg)
    device = torch_device_string(backend, gpu_id)

    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = cfg.padding_side

    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        torch_dtype=dtype,
        attn_implementation=attn,
        trust_remote_code=True,
    )
    if backend != "cpu":
        model = model.to(device)
    model.eval()
    return model, tokenizer


def resolve_layer(model, cfg: ProtocolConfig = FROZEN_V5) -> int:
    """Which hidden_states index to read. Explicit layer_index wins over L·frac.

    hidden_states has n_layers+1 entries (embeddings at 0); we index into the
    transformer block outputs, so L/2 maps to index n_layers//2.
    """
    if cfg.layer_index is not None:
        return cfg.layer_index
    n_layers = _count_layers(model)
    return int(round(n_layers * cfg.layer_frac))


def _count_layers(model) -> int:
    for attr in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        obj = model
        try:
            for part in attr.split("."):
                obj = getattr(obj, part)
            return len(obj)
        except AttributeError:
            continue
    cfg = getattr(model, "config", None)
    for key in ("num_hidden_layers", "n_layer", "num_layers"):
        if cfg is not None and hasattr(cfg, key):
            return int(getattr(cfg, key))
    raise ValueError("could not determine layer count for model")
