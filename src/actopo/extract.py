"""Activation extraction — the ONE correct implementation.

The bug that motivated this package: a copy of this logic used
`hidden_states[:, -1, :]`, i.e. the last *padded* position, which is a PAD
token for every prompt shorter than the batch max. The correct last token is
found via the attention mask. That arithmetic lives here, once.

`torch` is imported lazily so `select_tokens` (and its regression test) run on
a CPU box with only numpy. Users who already have raw hidden states as numpy
can call `select_tokens` directly.
"""
from __future__ import annotations

from typing import List, Optional, Sequence
import numpy as np

from .protocol import ProtocolConfig, FROZEN_V5


def last_token_indices(attention_mask):
    """Index of the last real (non-pad) token per row. Works on numpy or torch.

    Padding-agnostic: returns the position of the last 1 in each mask row, so it
    is correct for both left- and right-padded batches. (The buggy script used
    a constant `-1`, grabbing a PAD position for every short sequence; even
    `mask.sum(-1)-1` is only right for right-padding, hence this.)
    """
    if isinstance(attention_mask, np.ndarray):
        seq = attention_mask.shape[1]
        rev = attention_mask[:, ::-1]
        return (seq - 1 - rev.argmax(axis=1)).astype(np.int64)
    if hasattr(attention_mask, "flip"):  # torch
        seq = attention_mask.shape[1]
        return (seq - 1 - attention_mask.flip(dims=[1]).argmax(dim=1)).long()
    raise TypeError("attention_mask must be numpy or torch")


def select_tokens(hidden, attention_mask, cfg: ProtocolConfig = FROZEN_V5):
    """Aggregate per-sequence hidden states into one vector per prompt.

    hidden: (batch, seq, dim); attention_mask: (batch, seq). Returns (batch, dim).
    Supports numpy or torch arrays identically.
    """
    is_torch = not isinstance(hidden, np.ndarray)
    agg = cfg.token_aggregation

    if agg == "last":
        idx = last_token_indices(attention_mask)
        if is_torch:
            import torch
            rows = torch.arange(hidden.shape[0])
            return hidden[rows, idx]
        return hidden[np.arange(hidden.shape[0]), idx]

    if agg == "index":
        return hidden[:, cfg.token_index, :]

    # mean / max over real tokens only (mask out padding)
    if is_torch:
        import torch
        m = attention_mask.unsqueeze(-1).to(hidden.dtype)
        if agg == "mean":
            return (hidden * m).sum(1) / m.sum(1).clamp(min=1)
        if agg == "max":
            neg = torch.finfo(hidden.dtype).min
            return (hidden.masked_fill(m == 0, neg)).max(1).values
    else:
        m = attention_mask[..., None].astype(hidden.dtype)
        if agg == "mean":
            return (hidden * m).sum(1) / np.clip(m.sum(1), 1, None)
        if agg == "max":
            return np.where(m == 0, -np.inf, hidden).max(1)
    raise ValueError(f"bad token_aggregation: {agg}")


def _format_batch(tokenizer, batch: Sequence[str], cfg: ProtocolConfig):
    """Tokenise a batch, applying the chat template iff cfg.use_chat_template."""
    if cfg.use_chat_template and getattr(tokenizer, "chat_template", None):
        msgs = [[{"role": "user", "content": p}] for p in batch]
        return tokenizer.apply_chat_template(
            msgs, add_generation_prompt=False, tokenize=True,
            return_tensors="pt", return_dict=True,
            padding=True, truncation=True, max_length=cfg.max_length,
        )
    return tokenizer(
        list(batch), return_tensors="pt", padding=True,
        truncation=True, max_length=cfg.max_length,
    )


def extract_activations(model, tokenizer, prompts: Sequence[str],
                        cfg: ProtocolConfig = FROZEN_V5,
                        layer: Optional[int] = None,
                        batch_size: int = 8,
                        device: Optional[str] = None) -> np.ndarray:
    """Extract one activation vector per prompt at the configured layer/token.

    Returns float32 array (n_prompts, hidden_dim). GPU stage; needs torch.
    """
    import torch

    if layer is None:
        from .models import resolve_layer
        layer = resolve_layer(model, cfg)
    if device is None:
        device = next(model.parameters()).device

    out: List[np.ndarray] = []
    model.eval()
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        toks = _format_batch(tokenizer, batch, cfg)
        toks = {k: v.to(device) for k, v in toks.items()}
        with torch.no_grad():
            hs = model(**toks, output_hidden_states=True).hidden_states[layer]
        vec = select_tokens(hs, toks["attention_mask"], cfg)
        out.append(vec.detach().cpu().to(torch.float32).numpy())
        if (i // batch_size) % 20 == 0:
            if hasattr(torch.cuda, "empty_cache"):
                torch.cuda.empty_cache()
    return np.concatenate(out, axis=0)
