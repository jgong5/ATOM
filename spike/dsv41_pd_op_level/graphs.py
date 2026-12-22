# SPDX-License-Identifier: MIT
"""Copy the `op_graph` entries a measure-ops unit reads into a store of its
own, so a unit on another cluster reads only what it needs.

    python3 graphs.py STORE OUT SIDE SHAPE...

Each entry of STORE's op_graph whose key states one of the SHAPEs (``prefill
T=1531 B=1``, ``decode B=16``: a shape a graph is keyed at) under SIDE's
structure (P: DP 2 with expert parallelism; D: DP 4 without), its target's
and its drafter's alike, goes to OUT/op_graph/. Prints each entry copied.
Stdlib only.
"""

import json
import shutil
import sys
from pathlib import Path

#: What a side's graphs' structure states.
SIDES = {
    "P": ('"data_parallel_size":2', '"enable_expert_parallel":true'),
    "D": ('"data_parallel_size":4', '"enable_expert_parallel":false'),
}


def main(store: str, out: str, side: str, *shapes: str) -> None:
    marks, want = SIDES[side], set(shapes)
    dest = Path(out, "op_graph")
    dest.mkdir(parents=True, exist_ok=True)
    held = set()
    for entry in Path(store, "op_graph").iterdir():
        key = json.loads((entry / "entry.json").read_text())["key"]
        if key["shape"] in want and all(m in key["structure"] for m in marks):
            shutil.copytree(entry, dest / entry.name, dirs_exist_ok=True)
            held.add(key["shape"])
            print(f"{entry.name} {key['shape']} {key['structure'].rsplit('} ', 1)[-1]}")
    if missed := want - held:
        raise SystemExit(f"no {side} graph at {sorted(missed)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
