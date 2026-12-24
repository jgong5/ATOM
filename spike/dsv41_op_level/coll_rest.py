# SPDX-License-Identifier: MIT
"""#5568: do DeepSeek-V4.1-Flash's DPA4 prefill collectives price as they run
in situ once #5528's split keying (ported) and the rests the graded steps send
are measured?

    PYTHONPATH=<tree> python3 coll_rest.py rests --out FILE --points DIR...
        --real NAME=RECORD...
    PYTHONPATH=<tree> python3 coll_rest.py measure --rests FILE [--experiment]
        MEASURE_FLAGS... -- ATOM_ARGS...
    PYTHONPATH=<tree> python3 coll_rest.py priced --rests FILE --out DIR
        --real NAME=RECORD... RUN_FLAGS... -- ATOM_ARGS...
    PYTHONPATH=<tree> python3 coll_rest.py situ --window NAME=ATTR_JSON=RECORD...
    PYTHONPATH=<tree> python3 coll_rest.py spread EXPERIMENT_DIR RESTS_DIR
    PYTHONPATH=<tree> python3 coll_rest.py norest --out FILE [--per-t N] [--most M]
        (--template FILE --real NAME=RECORD... | --splits FILE)

The DP group's MoE exchanges (`bench.ops.DP_GROUP`) of a prefill step are read
at the rows its ranks send (`step_labels.group_rows`, #5528's) as `fit ops`
keys them (`bench.ops.exchange` of a template leaf at those rows, `at_rows`):
aiter's gather by its bytes, RCCL's gather and every reduce-scatter by their
split's rest (`rest`) and bytes. A template leaf of each op is a prefill
point's of its most common family.

``rests``: per real and op, each prefill step's exchange as ``aiter``, ``no
rest`` (a split setting no rank apart, which the price list refuses by name),
``on a point`` of its family among the points the DIRs list, ``in range``
between two, ``off range`` or ``unmeasured rest``. FILE gets the templates and
the splits to measure: of each family (op and rest) the last two classes reach
on `MIN_STEPS` steps or more, its steps' one sum of rows, or a ladder of
`LADDER` sums over theirs, each split as `peers.split` splits the rest past
its first rank; and, as an experiment no fit reads, `LADDER` of the splits
with no rest the steps send, at quantiles of their sums.

``measure``: each split timed as `measure ops` times a point (MEASURE_FLAGS:
its ``--llc-mib --gpu --store --out``), the DP exchange leaves its family needs
alone, at a prefill shape of its largest rank's rows, the split turned to
start there, and its sum as G.

``priced``: `reprice.py`'s re-pricing of each real (its gates and cost text,
into DIR), and per graded prefill step and op how the price list answers its
exchange at the rows it sends: ``measured``, ``estimated``, or its refusal.

``situ``: over each traced window's prefilling rank-steps (`trace_attr.py`'s
output on the store graded, and its record), the collective kernels' seconds
in situ, less the wait for the peers, beside that wait and their price, by the
step's split: with no rest, or with one.

``norest`` (#5641): every split with no rest the reals' prefill steps send,
from its largest rank as `measure` times it and the price list keys it
(`bench.ops.split_rows`), once, with the ops of FILE's templates keyed so; for
``measure``, whole and in files of at most M splits, N (`PER_T`) of one
largest rank's rows, each its own ``measure``.

``spread``: each point ``measure --experiment`` timed, a split with no rest,
beside the point of the same op ``measure`` timed nearest it in bytes, and
their time a byte over that point's.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

LADDER = 8
#: The most splits of one largest rank's rows one `measure` takes: it tells
#: them apart by B, and a prefill shape at B = --max-num-seqs (64) faults the
#: GPU (#5641's first unit, every chunk at "prefill T=32768 B=64").
PER_T = 48
MIN_STEPS = 4
#: trace_attr.py's wait, and its kinds that are collectives' kernels.
WAIT = "(collective wait for the peers)"
COLLECTIVE = re.compile(
    r"nccl|rccl|moe:all_gatherv|moe:reduce_scatter|_c10d_functional|all_gather"
    r"|reduce_scatter|all_to_all",
    re.IGNORECASE,
)


def lines_of(unit: Path):
    """The DP exchange lines of a `measure ops --out` DIR: each round's
    ops.jsonl, else its ops.jsonl, and its plan.jsonl."""
    files = sorted(unit.glob("round*/ops.jsonl")) or [unit / "ops.jsonl"]
    files += [unit / "plan.jsonl"] if (unit / "plan.jsonl").is_file() else []
    for f in files:
        with open(f) as held:
            for text in held:
                if "moe:all_gatherv" in text or "moe:reduce_scatterv" in text:
                    yield json.loads(text)


def held_points(units) -> tuple[dict, dict]:
    """{family: sorted bytes} of every DP exchange point `units` list, and the
    template leaf of each op."""
    from compass.engines.atom.bench.ops import DP_GROUP, exchange

    held, seen, leaves = defaultdict(set), set(), defaultdict(Counter)
    for unit in units:
        for p in lines_of(Path(unit)):
            if p["op"] not in DP_GROUP or "refused" in p or p["token"] in seen:
                continue
            seen.add(p["token"])
            fam, nbytes = exchange(json.loads(p["leaf"]))
            held[fam].add(nbytes)
            if p["shape"].startswith("prefill"):
                base = json.loads(fam)[1]
                base.pop("rest", None), base.pop("path", None), base.pop("split", None)
                leaves[p["op"]][json.dumps(base, sort_keys=True)] += 1
                leaves[p["op"], json.dumps(base, sort_keys=True)] = p["leaf"]
    template = {
        op: json.loads(leaves[op, leaves[op].most_common(1)[0][0]])
        for op in DP_GROUP
        if leaves[op]
    }
    return {f: sorted(b) for f, b in held.items()}, template


def sent(record: Path) -> dict:
    """{step: rows each rank sends} of `record`'s prefill steps, as
    `label_run` states them (`step_labels.group_rows`)."""
    from compass.cost.json_file import read_jsonl
    from compass.pricing.step import step_labels

    ranks = sorted((record / "steps").glob("dp*[0-9].jsonl"))
    rows = step_labels.group_rows(
        [read_jsonl(r) for r in ranks], step_labels._engine(ranks[0])
    )
    return {step: tuple(r) for step, r in rows.items()}


def classify(fam: str, nbytes: int, held: dict) -> str:
    split = json.loads(fam)[1]
    if split.get("path") == "aiter":
        return "aiter"
    if split["rest"] is None:
        return "no rest"
    if fam not in held:
        return "unmeasured rest"
    at = held[fam]
    if nbytes in at:
        return "on a point"
    return "in range" if at[0] < nbytes < at[-1] else "off range"


def ladder(sums: list, n: int = LADDER) -> list:
    """`n` of the sorted `sums` at even quantiles, their ends among them."""
    sums = sorted(set(sums))
    if len(sums) <= n:
        return sums
    return sorted({sums[round(i * (len(sums) - 1) / (n - 1))] for i in range(n)})


def rests(argv) -> None:
    from compass.engines.atom.bench.ops import at_rows, exchange, rest
    from compass.pricing.op.capture.peers import split

    p = argparse.ArgumentParser(prog="coll_rest.py rests")
    p.add_argument("--out", required=True)
    p.add_argument("--points", nargs="+", required=True)
    p.add_argument("--real", action="append", required=True)
    args = p.parse_args(argv)
    held, template = held_points(args.points)
    print(f"{len(held)} DP exchange families held")
    need, spread = defaultdict(Counter), {}  # (op, rest) -> sum -> steps
    for named in args.real:
        name, record = named.split("=", 1)
        counts, steps = Counter(), sent(Path(record))
        for rows in steps.values():
            for op, leaf in template.items():
                fam, nbytes = exchange(at_rows(leaf, rows))
                why = classify(fam, nbytes, held)
                counts[op.split(":")[1], why] += 1
                if why in ("unmeasured rest", "off range"):
                    need[op, json.loads(fam)[1]["rest"]][sum(rows)] += 1
            if rest(rows) is None:
                spread[sum(rows)] = rows
        print(f"== {name}: {len(steps)} prefill steps")
        for (op, why), n in sorted(counts.items()):
            print(f"  {op} {why}: {n}")
    splits = defaultdict(set)
    for (op, r), sums in sorted(need.items(), key=lambda kv: -sum(kv[1].values())):
        taken = ladder(list(sums)) if sum(sums.values()) >= MIN_STEPS else []
        print(
            f"{op.split(':')[1]} rest {r}: {sum(sums.values())} steps, sums "
            f"{min(sums)}-{max(sums)}, measured at {taken}"
        )
        for total in taken:
            rows = tuple(split(total, total - r, 4))
            assert rest(rows) == r, (rows, r)
            splits[rows].add(op)
    measure_ = [{"rows": list(r), "ops": sorted(o)} for r, o in sorted(splits.items())]
    experiment = []
    for total in ladder(list(spread)):
        experiment.append({"rows": list(spread[total]), "ops": sorted(template)})
    out = {"template": template, "measure": measure_, "experiment": experiment}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"{len(measure_)} splits to measure, {len(experiment)} as an experiment")


def norest(argv) -> None:
    p = argparse.ArgumentParser(prog="coll_rest.py norest")
    p.add_argument("--out", required=True)
    p.add_argument("--template", help="a rests FILE: the templates (with --real)")
    p.add_argument("--real", action="append", default=[])
    p.add_argument("--splits", help="an earlier norest --out FILE, in place of --real")
    p.add_argument("--per-t", type=int, default=PER_T)
    p.add_argument("--most", type=int, default=400)
    args = p.parse_args(argv)
    if args.splits:
        given = json.loads(Path(args.splits).read_text())
        template, measure_ = given["template"], given["measure"]
    else:
        template, measure_ = _norest(args)
    points = sum(len(m["ops"]) for m in measure_)
    print(f"{len(measure_)} splits to measure, {points} points")
    out = Path(args.out)
    out.write_text(json.dumps({"template": template, "measure": measure_}, indent=1))
    # as few files as hold every split at most `per_t` of one largest rank's
    # rows (B past them reaches --max-num-seqs) and `most` in all, even in size
    by_t = Counter(max(m["rows"]) for m in measure_)
    n = max(-(-max(by_t.values()) // args.per_t), -(-len(measure_) // args.most))
    files, held = [[] for _ in range(n)], [Counter() for _ in range(n)]
    for m in measure_:
        t = max(m["rows"])
        k = min(
            (i for i in range(n) if held[i][t] < args.per_t),
            key=lambda i: len(files[i]),
        )
        files[k].append(m)
        held[k][t] += 1
    for k, part in enumerate(files):
        each = {"template": template, "measure": part}
        out.with_suffix(f".{k}.json").write_text(json.dumps(each, indent=1))
        most = max(held[k].values())
        print(
            f"  {out.with_suffix(f'.{k}.json').name}: {len(part)} splits, B at most {most}"
        )


def _norest(args) -> tuple[dict, list]:
    """The templates of `args.template` and every split with no rest the
    `args.real` records' prefill steps send, from its largest rank, once."""
    from compass.engines.atom.bench.ops import at_rows, exchange, split_rows

    template = json.loads(Path(args.template).read_text())["template"]
    splits = defaultdict(set)  # its rows from its largest rank -> its ops
    for named in args.real:
        name, record = named.split("=", 1)
        steps, own = 0, set()
        for rows in sent(Path(record)).values():
            keyed = [
                op
                for op, leaf in template.items()
                if "split" in json.loads(exchange(at_rows(leaf, rows))[0])[1]
            ]
            if keyed:
                steps += 1
                own.add(tuple(split_rows(rows)))
                splits[tuple(split_rows(rows))].update(keyed)
        print(f"== {name}: {steps} prefill steps with no rest, {len(own)} splits")
    return template, [
        {"rows": list(r), "ops": sorted(o)} for r, o in sorted(splits.items())
    ]


def measure(argv) -> None:
    from unittest.mock import patch

    from compass.engines.atom.bench import ops
    from compass.engines.atom.capture import forward

    cut = argv.index("--rests")
    given = json.loads(Path(argv[cut + 1]).read_text())
    rest = [a for a in argv[:cut] + argv[cut + 2 :] if a != "--experiment"]
    by_shape = {}  # (T, B): its G and its leaves; B tells splits of one T apart
    for each in given["experiment" if "--experiment" in argv else "measure"]:
        rows = each["rows"]  # from its largest rank: one row names no drafter pass
        rows = rows[rows.index(max(rows)) :] + rows[: rows.index(max(rows))]
        b = 1 + sum(t == rows[0] for t, _ in by_shape)
        if b > PER_T:
            sys.exit(
                f"over {PER_T} splits of T={rows[0]}: split the list (norest --per-t)"
            )
        found = {}
        for op in each["ops"]:
            at = ops.at_rows(given["template"][op], rows)
            found[ops.signature(at)] = (at | {"occurrences": 1}, [{}])
        by_shape[rows[0], b] = (sum(rows), found)
    real_prefill = forward.prefill

    def prefill(t, b):
        g = by_shape[t, b][0]
        return real_prefill(t, b, None if g == 4 * t else g)

    def leaves_at(store, config, shape, *a, **k):
        return dict(by_shape[shape.tokens, shape.seqs][1])

    shapes = [x for t, b in by_shape for x in ("--prefill", str(t), str(b))]
    with (
        patch.object(forward, "prefill", prefill),
        patch.object(ops, "leaves_at", leaves_at),
    ):
        ops.main(shapes + rest)


def answer(got) -> str:
    from compass.cost.provenance import Refusal

    if isinstance(got, Refusal):
        return re.sub(r"\[[^]]*\]|\d+", "#", got.reason.split(": ", 1)[1])
    return got.provenance.method.value


def priced(argv) -> None:
    from unittest.mock import patch

    from compass.engines.atom import run as compass_run
    from compass.engines.atom.drive import run as drive_run
    from compass.engines.atom.drive import runfile

    sys.path.insert(0, str(Path(__file__).parent))
    import reprice

    cut = argv.index("--")
    p = argparse.ArgumentParser(prog="coll_rest.py priced")
    p.add_argument("--out", required=True)
    p.add_argument("--rests", required=True)
    p.add_argument("--real", action="append", required=True)
    runfile.add_arguments(p)
    args, atom_args = p.parse_args(argv[:cut]), argv[cut + 1 :]
    run = runfile.build(args, atom_args)
    machine = compass_run._machine(run)
    config = drive_run._config(atom_args, machine.value("device.arch"))
    listed = compass_run._price_list(run, config, machine)
    template = json.loads(Path(args.rests).read_text())["template"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for named in args.real:
        name, record = named.split("=", 1)
        graded = set()

        def stage_of(lines, _real=reprice.stage_of, graded=graded):
            stage = _real(lines)
            graded.update([lines[0]["step"]] if stage == "prefill" else [])
            return stage

        with patch.object(reprice, "stage_of", stage_of):
            result, text = reprice.reprice(
                name, Path(record), run, config, machine, {}, False
            )
        steps, counts = sent(Path(record)), Counter()
        for step in graded:
            for op, leaf in template.items():
                bound = ("prefill", *[None] * 8, steps[step])
                got = listed.price((leaf, bound, None))
                counts[f"{op.split(':')[1]}: {answer(got)}"] += 1
        result["dp_exchanges"] = dict(sorted(counts.items()))
        (out / f"{name}.json").write_text(json.dumps(result, indent=1, default=str))
        (out / f"{name}.cost.txt").write_text(text)
        print(reprice.table(name, result), flush=True)
        for what, n in sorted(counts.items()):
            print(f"  graded prefill steps, {what}: {n}", flush=True)


def situ(argv) -> None:
    from compass.engines.atom.bench.ops import rest

    p = argparse.ArgumentParser(prog="coll_rest.py situ")
    p.add_argument("--window", action="append", required=True)
    args = p.parse_args(argv)
    for named in args.window:
        name, attr, record = named.split("=", 2)
        steps, rows = json.loads(Path(attr).read_text())["prefill_steps"], sent(
            Path(record)
        )
        got = defaultdict(lambda: Counter())
        for s in steps:
            sent_ = rows.get(s["step"])
            split = (
                "unstated"
                if sent_ is None
                else "no rest" if rest(sent_) is None else "a rest"
            )
            for r in s["ranks"]:
                if not r["q"] or r["priced"] is None:
                    continue
                for g in (split, "all"):
                    at = got[g]
                    at["rank-steps"] += 1
                    at["d_target"] += r["d_target"]
                    for kind, (real, price) in r["kinds"].items():
                        if kind == WAIT:
                            at["waits"] += real
                        elif COLLECTIVE.search(kind):
                            at["transfers"] += real
                            at["priced"] += price
        print(f"== {name}: {len(steps)} prefill steps")
        print(
            "| split | rank-steps | transfers s | waits s | priced s | transfers / priced"
            " | with waits / priced | gap, points of d_target |"
        )
        print("|---|---|---|---|---|---|---|---|")
        for g, at in sorted(got.items()):
            t, w, pr = at["transfers"], at["waits"], at["priced"]
            print(
                f"| {g} | {at['rank-steps']} | {t:.2f} | {w:.2f} | {pr:.2f} | {t / pr:.2f}"
                f" | {(t + w) / pr:.2f} | {100 * (pr - t - w) / at['d_target']:+.1f} |"
            )


def spread(argv) -> None:
    def timed(unit):
        return [
            (p["op"].split(":")[1], p["exchange"][1], p["cold_ns"], p["leaf"])
            for p in lines_of(Path(unit))
            if "refused" not in p
        ]

    def sizes(leaf):
        return json.loads(leaf)["args"]["sizes"]

    held = timed(argv[1])
    for op, nbytes, ns, leaf in sorted(timed(argv[0])):
        near = min((h for h in held if h[0] == op), key=lambda h: abs(h[1] - nbytes))
        ratio = (ns / nbytes) / (near[2] / near[1])
        print(
            f"{op} {sizes(leaf)} {nbytes} B {ns / 1e3:.1f} us; nearest "
            f"{sizes(near[3])} {near[1]} B {near[2] / 1e3:.1f} us; a byte {ratio:.3f}x"
        )


if __name__ == "__main__":
    commands = {"rests": rests, "measure": measure, "priced": priced, "situ": situ}
    commands |= {"spread": spread, "norest": norest}
    commands[sys.argv[1]](sys.argv[2:])
