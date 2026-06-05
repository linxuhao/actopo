"""Regression test for THE bug: last *real* token, not last *padded* position.

Encodes the exact failure that made β₁ collapse (51 → ~1) in a copied script.
Runs on numpy alone — no torch, no GPU.
"""
import numpy as np
import pytest

from actopo import FROZEN_V5
from actopo.extract import select_tokens, last_token_indices


def _toy(padding="right"):
    # 3 prompts of real-length 4, 2, 3 in a padded width-5 batch, dim=2.
    batch, seq, dim = 3, 5, 2
    lengths = [4, 2, 3]
    hidden = np.zeros((batch, seq, dim), dtype=np.float32)
    mask = np.zeros((batch, seq), dtype=np.int64)
    for r, L in enumerate(lengths):
        for t in range(L):
            pos = t if padding == "right" else seq - L + t
            hidden[r, pos] = [r + 1, t + 1]   # encode (row, token position)
            mask[r, pos] = 1
    return hidden, mask, lengths


def test_last_token_index_uses_mask_right_padding():
    hidden, mask, lengths = _toy("right")
    idx = last_token_indices(mask)
    assert list(idx) == [L - 1 for L in lengths]      # 3, 1, 2 — NOT 4,4,4


def test_last_token_differs_from_naive_last_position():
    """The naive `[:, -1]` grabs PAD for short rows; select_tokens must not."""
    hidden, mask, _ = _toy("right")
    correct = select_tokens(hidden, mask, FROZEN_V5)        # token_aggregation="last"
    naive = hidden[:, -1, :]                                # the old bug
    # Row 0 happens to end at the last column; rows 1,2 are padded there.
    assert not np.allclose(correct, naive)
    # Correct picks the real last token: second component == real length.
    assert correct[1, 1] == 2.0 and correct[2, 1] == 3.0
    # Naive picks padding (zeros) for the short rows.
    assert naive[1, 1] == 0.0 and naive[2, 1] == 0.0


def test_left_padding_also_correct():
    hidden, mask, lengths = _toy("left")
    correct = select_tokens(hidden, mask, FROZEN_V5)
    assert correct[1, 1] == 2.0 and correct[2, 1] == 3.0   # real last token regardless


def test_mean_aggregation_ignores_padding():
    hidden, mask, lengths = _toy("right")
    cfg = FROZEN_V5.with_(token_aggregation="mean")
    out = select_tokens(hidden, mask, cfg)
    # row 0: token-position component mean of [1,2,3,4] = 2.5
    assert out[0, 1] == pytest.approx(2.5)
    assert out[1, 1] == pytest.approx(1.5)   # [1,2] -> 1.5, padding excluded
