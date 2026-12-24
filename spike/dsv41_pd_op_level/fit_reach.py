# SPDX-License-Identifier: MIT
"""fit_reach.py LO HI fit ops DIR... --store S --out D: `compass fit ops` with the uniform fused_moe_ prefill points
of a leaf the units also measured at a reach table (#5384 (b): P's live prefill reach) left out where the rows their
MoE routes, G or else T, lie in LO..HI: there the reach points price the leaf alone, not averaged with uniform ones
at one coordinate. A leaf is matched by its experts' weights (`w1`'s shape), so the drafter's MoE keeps its points.
Prints what it left out. A spike's fit, not the law.
"""

import json
import sys

import compass.pricing.op.fit.ops as fo

LO, HI = int(sys.argv[1]), int(sys.argv[2])
MOE = "fused_moe_"
plain = fo.fit


def _weights(p) -> str:
    return json.dumps(json.loads(p["leaf"])["args"].get("w1", {}).get("shape"))


def _rows(p) -> int:
    n = fo.shape_counts(p["shape"])
    return n.get("G") or n["T"]


def fit(points):
    reached = {_weights(p) for p in points if p.get("reach") and MOE in p["op"]}
    kept = [
        p
        for p in points
        if not (
            MOE in p["op"]
            and not p.get("reach")
            and p["shape"].startswith("prefill")
            and _weights(p) in reached
            and LO <= _rows(p) <= HI
        )
    ]
    reach = sum(1 for p in points if p.get("reach"))
    print(
        f"fit_reach: {len(points) - len(kept)} uniform {MOE} prefill points at rows {LO}-{HI} "
        f"left out beside {reach} reach points",
        file=sys.stderr,
        flush=True,
    )
    return plain(kept)


fo.fit = fit
from compass.tools.cli import main

main(sys.argv[3:])
