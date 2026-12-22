# SPDX-License-Identifier: MIT
"""Which of a side's leaves another layout's price list already answers by
signature: per op kind, the leaves of the store's graphs at the named shapes
(target and drafter) whose family the list holds, and those it holds none of,
the kinds to measure at this side's rows.

    PYTHONPATH=<tree> python3 -P gaps.py --store S --params PARAMS [--prefill T B ...]
        [--width W ...] [--out JSON] -- <ATOM args>

PARAMS is a `price_list` entry's params member (`compass fit ops`'s output).
A collective is held when the list holds its family (`bench.ops.exchange`);
any other leaf when `PriceList` finds its family at the shape (as a run asks
it at a step stating no G). Runs off the card: gfx950 declared, as `trace ops
--arch gfx950` traced the graphs. Prints one line a kind, most missing first.
"""

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path


def main(argv):
    cut = argv.index("--")
    p = argparse.ArgumentParser(prog="gaps.py")
    p.add_argument("--store", required=True)
    p.add_argument("--params", required=True)
    p.add_argument("--prefill", type=int, nargs=2, action="append", default=[])
    p.add_argument("--width", type=int, action="append", default=[])
    p.add_argument("--out")
    args = p.parse_args(argv[:cut])

    from compass.engines.atom.capture import driverless

    driverless.install(tempfile.mkdtemp(), "gfx950")
    from compass.cost.artifacts import ArtifactStore
    from compass.engines.atom.bench import ops, ranks
    from compass.engines.atom.bench.measure import atom_config
    from compass.engines.atom.capture.forward import decode, prefill
    from compass.pricing.op.fit.ops import PriceList

    config = atom_config([*argv[cut + 1 :], "--load_dummy", "empty"])
    ranks.layout(config)
    store = ArtifactStore(args.store)
    params = json.loads(Path(args.params).read_text())
    listed = PriceList(params)
    shapes = [prefill(*s) for s in args.prefill] + [decode(w) for w in args.width]
    held, missing, rows = Counter(), Counter(), []
    for shape in shapes:
        phase = shape.phase
        asked = f"{phase} T={shape.tokens}" if phase == "prefill" else phase
        for sig, (op, _) in ops.leaves_at(store, config, shape).items():
            kind = op["op"] + (" (drafter)" if op.get("drafted") else "")
            ex = ops.exchange(op)
            if ex:
                name = ex[0] if ex[0] in params["families"] else None
            else:
                name = listed._family(asked, sig)
            (held if name else missing)[kind] += 1
            rows.append(
                {"shape": str(shape), "kind": kind, "held": bool(name), "leaf": sig}
            )
    kinds = sorted(set(held) | set(missing), key=lambda k: (-missing[k], k))
    print(f"{'kind':<70} {'held':>5} {'missing':>7}")
    for k in kinds:
        print(f"{k:<70} {held[k]:>5} {missing[k]:>7}")
    print(
        f"total: {sum(held.values())} held, {sum(missing.values())} missing, "
        f"{len(kinds)} kinds, {sum(1 for k in kinds if missing[k])} with a missing leaf"
    )
    if args.out:
        Path(args.out).write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[1:])
