"""#5384: reprice.py as it runs, each priced target step's terms also written per kind.

    python3 -P steps_kinds.py REPRICE_PY <reprice.py's arguments>

For each step a gate prices (label target), OUT/NAME.steps.jsonl gets: step, band, tokens (the priced rank's rows'
query tokens), rows, real and priced seconds, and per op kind the priced seconds, the roofline's part of them and the
term count, at the rank `run_accuracy` prices the step as.
"""
import importlib.util
import json
import sys
from pathlib import Path


def main(argv):
    path, args = Path(argv[0]), argv[1:]
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("reprice", path)
    rp = importlib.util.module_from_spec(spec)
    sys.modules["reprice"] = rp
    spec.loader.exec_module(rp)
    from compass.pricing.op.op_graph import LISTED

    out = Path(args[args.index("--out") + 1])
    rows = []
    orig_tally, orig_reprice = rp.tally, rp.reprice

    def tally(terms, into):
        f = sys._getframe(1).f_locals
        gate = f.get("gate")
        if gate is not None and into is gate.get("methods") and f.get("label") == "target":
            kinds = {}
            for t in terms:
                k = kinds.setdefault(rp.kind_of(t.name), [0.0, 0.0, 0])
                k[0] += t.seconds
                k[1] += 0.0 if t.provenance.source == LISTED else t.seconds
                k[2] += 1
            line = f["lines"][f["step"]][f["top"]]
            rows.append({
                "step": f["step"], "band": f["band"], "stage": f.get("stage"),
                "tokens": sum(r[0] for r in line.get("rows", ())), "rows": len(line.get("rows", ())),
                "real": f["real"], "priced": f["price_s"], "kinds": kinds,
            })
        return orig_tally(terms, into)

    def reprice(name, *a, **k):
        rows.clear()
        result = orig_reprice(name, *a, **k)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / f"{name}.steps.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        return result

    rp.tally, rp.reprice = tally, reprice
    rp.main(args)


if __name__ == "__main__":
    main(sys.argv[1:])
