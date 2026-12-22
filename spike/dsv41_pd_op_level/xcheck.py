# SPDX-License-Identifier: MIT
"""Step 0.4's cross-cluster check: whether points measured on pit2 serve
AAC reals, kind by kind.

    python3 xcheck.py index STORE OUT.jsonl.gz [--jobs N]
        One line a point of STORE's op_measurement: its token, shape,
        context, op, its leaf's digest, whether its rows share one context
        (``uniform``), its cold ns and whether it was drafted.
    python3 xcheck.py pick INDEX.jsonl.gz TERMS.json... --out PICK.json
        [--per 10] [--share 0.95]
        The op kinds that hold the top `share` of the priced prefill and
        decode seconds in each TERMS (a re-pricing's ``terms``, #5075's
        reprice.py), collectives aside (one card runs none), and the fewest
        (shape, context) pairs of INDEX's points one card measures again
        (`_one_card`), by greedy cover, holding at least `per` points of each
        such kind: `measure ops --width W --context C` or `--prefill T B --context
        C` at each pair measures every leaf there.
    python3 xcheck.py compare INDEX.jsonl.gz PICK.json OPS.jsonl...
        For each point a pit2 unit measured (its ``ops.jsonl``) whose shape,
        context and leaf an INDEX point holds: pit2's cold ns over AAC's, the
        median a kind, and whether it lies within 0.98 to 1.02.

Stdlib only.
"""

import argparse
import gzip
import hashlib
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

LOW, HIGH = 0.98, 1.02
#: Op names of the leaves a group of cards runs: none is measured on one card.
COLLECTIVE = (
    "all_gather",
    "reduce_scatter",
    "all_to_all",
    "all_reduce",
    "mori.ops",
    "_c10d",
)


def _digest(leaf: str) -> str:
    return hashlib.sha1(leaf.encode()).hexdigest()[:16]


def _read(entry: str) -> dict | None:
    for f in os.listdir(entry):
        if f.startswith("point."):
            p = json.loads(Path(entry, f).read_text())
            rows = p.get("rows") or []
            ctx = {r[1] for r in rows} if rows and isinstance(rows[0], list) else set()
            return {
                "token": Path(entry).name,
                "shape": p["shape"],
                "context": p["context"],
                "op": p["op"],
                "leaf": _digest(p["leaf"]),
                "uniform": len(ctx) <= 1,
                "cold_ns": p.get("cold_ns"),
                "drafted": bool(p.get("drafted")),
            }
    return None


def index(store: str, out: str, jobs: int) -> None:
    root = Path(store, "op_measurement")
    entries = [str(root / n) for n in os.listdir(root)]
    n = 0
    with gzip.open(out, "wt") as f, ProcessPoolExecutor(jobs) as pool:
        for got in pool.map(_read, entries, chunksize=512):
            if got:
                f.write(json.dumps(got) + "\n")
                n += 1
    print(f"{n} points of {len(entries)} entries indexed into {out}")


def _points(path: str):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def _one_card(p: dict) -> bool:
    """Whether `measure ops --width/--prefill --context` on one card measures
    the point again: no collective, every row at its context, and a shape the
    command states (no G, W, R or V)."""
    named = not any(f" {d}=" in p["shape"] for d in "GWRV")
    collective = any(c in p["op"] for c in COLLECTIVE)
    return p["uniform"] and named and not collective and isinstance(p["context"], int)


def _kinds(terms_files, share: float) -> dict[str, set]:
    """The op kinds holding the top `share` of each stage's priced seconds."""
    kinds = defaultdict(set)
    for t in terms_files:
        terms = json.loads(Path(t).read_text())["terms"]
        for stage in ("prefill", "decode"):
            ranked = sorted(terms[stage].items(), key=lambda kv: -kv[1]["on_totals"])
            ranked = [kv for kv in ranked if not any(c in kv[0] for c in COLLECTIVE)]
            total, run = sum(v["on_totals"] for _, v in ranked), 0.0
            for kind, v in ranked:
                if run >= share * total:
                    break
                kinds[stage].add(kind)
                run += v["on_totals"]
    return kinds


def pick(index_path, terms_files, out, per: int, share: float) -> None:
    kinds = _kinds(terms_files, share)
    want = kinds["prefill"] | kinds["decode"]
    at = defaultdict(Counter)  # (shape, context) -> kind -> points
    for p in _points(index_path):
        if _one_card(p) and p["op"] in want and p["cold_ns"]:
            at[p["shape"], p["context"]][p["op"]] += 1
    need, chosen = {k: per for k in want}, []
    while any(v > 0 for v in need.values()) and at:
        best = max(at, key=lambda sc: sum(min(n, need[k]) for k, n in at[sc].items()))
        gain = at.pop(best)
        if not any(need[k] > 0 for k in gain):
            break
        chosen.append(best)
        for k, n in gain.items():
            need[k] -= n
    short = {k: per - v for k, v in need.items() if v > 0}
    Path(out).write_text(
        json.dumps(
            {
                "kinds": {s: sorted(k) for s, k in kinds.items()},
                "pairs": chosen,
                "short": short,
            },
            indent=1,
        )
    )
    print(
        f"{len(want)} kinds, {len(chosen)} (shape, context) pairs; short of {per}: {short}"
    )
    for shape, context in chosen:
        print(f"  {shape} context {context}")


def compare(index_path, pick_path, ops_files) -> None:
    pairs = {
        (s, json.dumps(c)) for s, c in json.loads(Path(pick_path).read_text())["pairs"]
    }
    aac = {
        (p["shape"], json.dumps(p["context"]), p["leaf"]): p["cold_ns"]
        for p in _points(index_path)
        if (p["shape"], json.dumps(p["context"])) in pairs
    }
    ratio = defaultdict(list)
    for f in ops_files:
        for line in Path(f).read_text().splitlines():
            r = json.loads(line)
            a = aac.get((r["shape"], json.dumps(r["context"]), _digest(r["leaf"])))
            if a and r.get("cold_ns"):
                ratio[r["op"]].append(r["cold_ns"] / a)
    print(f"{'kind':<70} {'points':>6} {'median':>7} {'p10':>6} {'p90':>6} within")
    for op, rs in sorted(ratio.items(), key=lambda kv: -len(kv[1])):
        rs.sort()
        med = statistics.median(rs)
        p10, p90 = rs[len(rs) // 10], rs[(9 * len(rs)) // 10]
        ok = "yes" if LOW <= med <= HIGH else "no"
        print(f"{op[:70]:<70} {len(rs):>6} {med:>7.3f} {p10:>6.3f} {p90:>6.3f} {ok}")


def main(argv):
    p = argparse.ArgumentParser(prog="xcheck.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index")
    i.add_argument("store")
    i.add_argument("out")
    i.add_argument("--jobs", type=int, default=16)
    k = sub.add_parser("pick")
    k.add_argument("index")
    k.add_argument("terms", nargs="+")
    k.add_argument("--out", required=True)
    k.add_argument("--per", type=int, default=10)
    k.add_argument("--share", type=float, default=0.95)
    c = sub.add_parser("compare")
    c.add_argument("index")
    c.add_argument("pick")
    c.add_argument("ops", nargs="+")
    a = p.parse_args(argv)
    if a.cmd == "index":
        index(a.store, a.out, a.jobs)
    elif a.cmd == "pick":
        pick(a.index, a.terms, a.out, a.per, a.share)
    else:
        compare(a.index, a.pick, a.ops)


if __name__ == "__main__":
    main(sys.argv[1:])
