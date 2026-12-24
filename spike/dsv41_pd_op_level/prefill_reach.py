# SPDX-License-Identifier: MIT
"""prefill_reach.py STEPS OUT --model DIGEST [--edges E,E,...] [--drafts N]: P's prefill reach table from a routing
capture (#5075's reach probe, `reach_probe5075.py` probe4: STEPS/dp<r>.ids and dp<r>.ids.jsonl, each rank's MoE calls'
top-k expert ids per step and layer), in `bench.routing.Reach`'s format: per bin of G, the rows the EP group's MoE
routes in a step, live routing's mean experts reached per rank and uniform routing's at the same routes.

P runs EP 2 over MoRI with no DP gather: each rank's ids are its own rows', on global expert ids, so a step's routes
are both ranks' summed. A rank's experts are its `EXPERTS // EP` in order; per target MoE layer it reaches the
distinct ones any route lands on; live is that count's mean over layers and ranks. Uniform is `routing.reach` at the
step's routes per rank. Only steps whose every rank kept its ids (the probe keeps ids for calls of up to 2048 rows,
counts past that) are read, so bins past 4096 rows are not built here. Bins (EDGES, each the next one's least) with
no step are left out. numpy; prints the table's bins.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

EXPERTS, TOP_K, EP = 384, 6, 2


def reach(pool: int, routes: float) -> float:
    return pool * (1 - (1 - 1 / pool) ** routes)


def steps_reach(steps: Path):
    """Each step both ranks kept ids at: its routed rows and live experts reached per rank."""
    local = EXPERTS // EP
    index = []
    for k in range(EP):
        with open(steps / f"dp{k}.ids.jsonl") as f:
            index.append({r["step"]: r for r in map(json.loads, f)})
    ids = [np.memmap(steps / f"dp{k}.ids", dtype=np.int16, mode="r") for k in range(EP)]
    for step in sorted(set.intersection(*map(set, index))):
        lines = [index[k][step] for k in range(EP)]
        if not all(line["kept"] for line in lines):
            continue
        slots = min(line["slots"] for line in lines)
        held = []
        for k, line in enumerate(lines):
            n = line["slots"] * line["kept"] * TOP_K
            at = line["off"] // 2
            held.append(
                np.asarray(ids[k][at : at + n]).reshape(
                    line["slots"], line["kept"], TOP_K
                )[:slots]
            )
        routed = np.concatenate(held, axis=1)  # [layers, rows, k]
        valid = (routed >= 0) & (routed < EXPERTS)
        rows = int(valid.all(axis=2)[0].sum())
        if not rows:
            continue
        live = []
        for layer in range(slots):
            hit = (
                np.bincount(
                    routed[layer][valid[layer]].astype(np.int64), minlength=EXPERTS
                )
                > 0
            )
            live += [int(hit[k * local : (k + 1) * local].sum()) for k in range(EP)]
        yield step, rows, float(np.mean(live)), reach(local, rows * TOP_K / EP)


def main(argv):
    p = argparse.ArgumentParser(prog="prefill_reach.py")
    p.add_argument("steps", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--model", required=True, help="the model's config.json digest, sha256:<hex>"
    )
    p.add_argument("--edges", default="128,192,256,320,384,448,512")
    p.add_argument(
        "--drafts",
        type=int,
        default=5,
        help="the drafts a decode row verifies, as the run states",
    )
    p.add_argument("--run", default="", help="the capture's name, written in each bin")
    args = p.parse_args(argv)
    edges = [int(e) for e in args.edges.split(",")]
    got = list(steps_reach(args.steps))
    bins = []
    for lo, hi in itertools.pairwise(edges):
        held = [g for g in got if lo <= g[1] < hi]
        if not held:
            continue
        live = float(np.mean([g[2] for g in held]))
        uniform = float(np.mean([g[3] for g in held]))
        bins.append(
            {
                "rows": [lo, hi - 1],
                "live": round(live, 2),
                "uniform": round(uniform, 2),
                "steps": len(held),
                "run": args.run,
            }
        )
        print(
            f"G {lo}-{hi - 1}: {len(held)} steps, live {live:.1f}, uniform {uniform:.1f}, share {live / uniform:.3f}"
        )
    table = {
        "model": args.model,
        "experts": EXPERTS,
        "top_k": TOP_K,
        "ep": EP,
        "drafts": args.drafts,
        "measured": {
            "command": "python3 spike/dsv41_pd_op_level/prefill_reach.py "
            + " ".join(argv),
            "sha": "",
            "prompts": "#5384's c128 P routing capture (probe4), the pair's AgentX client",
            "issues": ["https://github.com/jgong5/ATOM/issues/5384"],
        },
        "bins": bins,
    }
    args.out.write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
