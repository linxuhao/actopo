"""Versioned, provenance-stamped result I/O.

Every result file actopo writes carries a `provenance` block and a
`schema_version`, so results are self-describing and auditable.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import json

from .protocol import ProtocolConfig
from .provenance import stamp

RESULT_SCHEMA_VERSION = 1


def save_result(path: str | Path, payload: dict[str, Any],
                cfg: ProtocolConfig) -> Path:
    """Write `payload` wrapped with schema version + provenance stamp."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "provenance": stamp(cfg).to_dict(),
        "data": payload,
    }
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)
    return path


def load_result(path: str | Path) -> dict:
    """Load a stamped result document (with `provenance` and `data` keys)."""
    with open(path) as f:
        return json.load(f)
