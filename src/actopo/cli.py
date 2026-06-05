"""Thin CLI over the library — replaces the dozens of ad-hoc analysis scripts.

    actopo betti       a.npy b.npy ...      -> β₁ table
    actopo curve       a.npy ...            -> persistence curves
    actopo bottleneck  a.npy b.npy          -> shape distance
    actopo union       a.npy b.npy          -> SEPARATE/SHARED/MIXED (Iron-Law guarded)
    actopo verify      result.json          -> check a result's provenance vs FROZEN_V5

Every command takes the same protocol knobs (--eps, --survival-eps, --backend),
so there is exactly one place a constant can be set.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .protocol import FROZEN_V5, ProtocolConfig
from . import topology, metrics, io as aio, provenance


def _cfg_from_args(a) -> ProtocolConfig:
    return FROZEN_V5.with_(
        betti_eps_frac=a.eps,
        survival_eps_frac=a.survival_eps,
        ph_backend=a.backend,
    )


def _add_protocol_args(p):
    p.add_argument("--eps", type=float, default=FROZEN_V5.betti_eps_frac,
                   help="β₁ threshold as fraction of ε_max (default 0.03)")
    p.add_argument("--survival-eps", type=float, default=FROZEN_V5.survival_eps_frac,
                   help="survival/PHI threshold fraction (default 0.01)")
    p.add_argument("--backend", default=FROZEN_V5.ph_backend,
                   choices=["ripser", "gudhi", "ripserpp"])
    p.add_argument("-o", "--output", help="write stamped JSON result here")


def _cmd_betti(a):
    cfg = _cfg_from_args(a)
    rows = []
    for f in a.files:
        r = topology.measure(np.load(f), cfg)
        rows.append({"file": f, **r.to_dict()})
        print(f"{Path(f).name:<48s} β₁={r.beta1:<4d} raw={r.beta1_raw:<5d} "
              f"surv={r.survival_rate:>5.1f}% ε_pred={r.eps_pred}")
    if a.output:
        aio.save_result(a.output, {"betti": rows}, cfg)
    return 0


def _cmd_curve(a):
    cfg = _cfg_from_args(a)
    out = [{"file": f, **topology.survival_curve(np.load(f), cfg)} for f in a.files]
    if a.output:
        aio.save_result(a.output, {"curves": out}, cfg)
    for r in out:
        print(f"{Path(r['file']).name:<48s} raw={r['beta1_raw']:<5d} ε_max={r['eps_max']}")
    return 0


def _cmd_bottleneck(a):
    cfg = _cfg_from_args(a)
    res = metrics.bottleneck_distance(np.load(a.a), np.load(a.b), cfg)
    print(json.dumps(res, indent=2))
    if a.output:
        aio.save_result(a.output, res, cfg)
    return 0


def _cmd_union(a):
    cfg = _cfg_from_args(a)
    res = metrics.union_test(np.load(a.a), np.load(a.b), cfg,
                             independent_eps=a.independent_eps,
                             same_basis=not a.cross_basis)
    print(json.dumps(res, indent=2))
    if a.output:
        aio.save_result(a.output, res, cfg)
    return 0


def _cmd_verify(a):
    doc = aio.load_result(a.result)
    warns = provenance.verify(doc, FROZEN_V5)
    if not warns:
        print(f"OK — {a.result} produced with FROZEN_V5")
        return 0
    print(f"WARNINGS for {a.result}:")
    for w in warns:
        print(f"  - {w}")
    return 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="actopo", description="Activation Topology toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("betti", help="β₁ table for point clouds")
    pb.add_argument("files", nargs="+"); _add_protocol_args(pb); pb.set_defaults(fn=_cmd_betti)

    pc = sub.add_parser("curve", help="persistence/survival curves")
    pc.add_argument("files", nargs="+"); _add_protocol_args(pc); pc.set_defaults(fn=_cmd_curve)

    pbn = sub.add_parser("bottleneck", help="barcode shape distance")
    pbn.add_argument("a"); pbn.add_argument("b"); _add_protocol_args(pbn)
    pbn.set_defaults(fn=_cmd_bottleneck)

    pu = sub.add_parser("union", help="region-overlap test (Iron-Law guarded)")
    pu.add_argument("a"); pu.add_argument("b")
    pu.add_argument("--independent-eps", action="store_true")
    pu.add_argument("--cross-basis", action="store_true",
                    help="acknowledge clouds are not same-basis (warns)")
    _add_protocol_args(pu); pu.set_defaults(fn=_cmd_union)

    pv = sub.add_parser("verify", help="check a result's provenance vs FROZEN_V5")
    pv.add_argument("result"); pv.set_defaults(fn=_cmd_verify)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
