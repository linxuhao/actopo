"""Stamp every result with enough metadata to diagnose a future mismatch.

If two runs ever disagree (our "β₁=51 vs β₁=1" incident), the stamp tells you
immediately which protocol, library version, code revision and hardware
produced each number.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional
import platform
import subprocess

from .protocol import ProtocolConfig
from . import __version__


def _git_sha() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return None


@dataclass
class Provenance:
    actopo_version: str
    protocol_version: str
    config_fingerprint: str
    git_sha: Optional[str]
    python: str
    platform: str
    config: dict

    def to_dict(self) -> dict:
        return asdict(self)


def stamp(cfg: ProtocolConfig) -> Provenance:
    return Provenance(
        actopo_version=__version__,
        protocol_version=cfg.protocol_version,
        config_fingerprint=cfg.fingerprint(),
        git_sha=_git_sha(),
        python=platform.python_version(),
        platform=platform.platform(),
        config=cfg.to_dict(),
    )


def verify(result: dict, expect: ProtocolConfig) -> list[str]:
    """Return a list of human-readable warnings if a result is off-protocol.

    Empty list == result was produced with exactly the expected config.
    """
    warnings: list[str] = []
    prov = result.get("provenance")
    if prov is None:
        return ["no provenance stamp — result is unverifiable"]
    if prov.get("config_fingerprint") != expect.fingerprint():
        warnings.append(
            f"config fingerprint {prov.get('config_fingerprint')} "
            f"!= expected {expect.fingerprint()} (numbers may be incomparable)"
        )
    if prov.get("actopo_version") != __version__:
        warnings.append(
            f"produced by actopo {prov.get('actopo_version')}, "
            f"current is {__version__}"
        )
    return warnings
