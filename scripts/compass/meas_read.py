#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Tables from the clock overlap counters `compass.core.meas` writes
(measurement only; jgong5/ATOM#6216). Stdlib only: run it as
``python3 -I scripts/compass/meas_read.py DIR [DIR ...]``, each DIR the
``COMPASS_MEAS_DIR`` of one run (its ``authority.*.json`` and ``lp.*.json``).

Per run:

1. each LP's running and waiting wall (the authority's view: running from a
   grant to its next wait), calls, grants and own steps by kind, and the
   authority's wall inside its calls;
2. engine-D's overlap with every other LP: the wall both ran, from the
   running-set walls (``--d NAME`` picks engine-D; default the LPs named
   ``engine-D*``), and the running sets that held the most wall;
3. each LP's grant headroom (ceiling less grant) as a log2 histogram;
4. what bound engine-D's waits: per (binder, kind, group, binder's state at
   the grant) the waits, their wall, and the sum of ``min(wait, the binder's
   remaining running wall)``, the gain bound; then the holds `_due` found,
   per switch kind (``--all`` for every LP's waits);
5. each LP process's own side: wall inside ``send``, blocked in ``recv`` and
   from send to grant, per kind; standing promises (calls, open writes
   capping ``P_open < now + least``, raises); floor-group states; send margins.

``--window A B`` reads sections 2 and 4 between the snapshots nearest wall
seconds A and B after the first request (``t0_epoch`` dates it).
``--json`` prints the computed tables as one JSON object instead.
"""

import argparse
import glob
import json
import math
import os
import sys
from datetime import datetime, timezone


def fmt_s(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    a = abs(x)
    if a == 0:
        return "0"
    for unit, scale in (("s", 1.0), ("ms", 1e-3), ("us", 1e-6), ("ns", 1e-9)):
        if a >= scale:
            return f"{x / scale:.3g}{unit}"
    return f"{x:.3g}s"


def mean(d):
    """A distribution's mean over its finite values, or None."""
    k = d.get("n_finite", d["n"]) if d else 0
    return d["sum"] / k if k else None


def bucket_label(b: str) -> str:
    if b in ("0", "neg", "inf", "nan"):
        return b
    lo = 2.0 ** (int(b) - 1)
    return f">={fmt_s(lo)}"


def bucket_key(b: str):
    order = {"neg": -1e9, "0": -1e8, "inf": 1e9, "nan": 2e9}
    return order.get(b, int(b) if b.lstrip("-").isdigit() else 0)


def hist_line(h: dict) -> str:
    return " ".join(
        f"{bucket_label(b)}:{n}"
        for b, n in sorted(h.items(), key=lambda kv: bucket_key(kv[0]))
    )


def table(rows, header) -> str:
    rows = [[str(c) for c in r] for r in rows]
    widths = [
        max(len(header[k]), *(len(r[k]) for r in rows)) if rows else len(header[k])
        for k in range(len(header))
    ]
    out = ["  ".join(h.ljust(w) for h, w in zip(header, widths))]
    out.append("  ".join("-" * w for w in widths))
    out += ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows]
    return "\n".join(out)


def kinds(d: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in sorted(d.items())) or "-"


def load(where: str):
    auth, lps = [], []
    for path in sorted(glob.glob(os.path.join(where, "*.json"))):
        with open(path) as f:
            rec = json.load(f)
        rec["_path"] = path
        (auth if rec.get("side") == "authority" else lps).append(rec)
    return auth, lps


def running_walls(names, mask_wall):
    run = [0.0] * len(names)
    for m, s in mask_wall:
        for k in range(len(names)):
            if m >> k & 1:
                run[k] += s
    return run


def overlap(names, mask_wall, d_bits):
    """Wall each LP ran while some engine-D LP ran, and D's own wall."""
    both = [0.0] * len(names)
    d_wall = 0.0
    for m, s in mask_wall:
        if m & d_bits:
            d_wall += s
            for k in range(len(names)):
                if m >> k & 1:
                    both[k] += s
    return d_wall, both


def window(rec, a, b):
    """mask_wall and wait rows between the snapshots nearest `a` and `b`."""
    snaps = rec.get("snaps") or []
    end = {
        "t": rec.get("wall"),
        "mask_wall": rec["mask_wall"],
        "waits": [r[:8] for r in rec["waits"]],
    }
    points = [{"t": 0.0, "mask_wall": [], "waits": []}, *snaps, end]
    lo = max(
        (p for p in points if p["t"] is not None and p["t"] <= a), key=lambda p: p["t"]
    )
    hi = min(
        (p for p in points if p["t"] is not None and p["t"] >= b),
        key=lambda p: p["t"],
        default=end,
    )
    mw = {}
    for m, s in hi["mask_wall"]:
        mw[m] = mw.get(m, 0.0) + s
    for m, s in lo["mask_wall"]:
        mw[m] = mw.get(m, 0.0) - s
    waits = {}
    for r in hi["waits"]:
        waits[tuple(r[:5])] = list(r[5:8])
    for r in lo["waits"]:
        w = waits.setdefault(tuple(r[:5]), [0, 0.0, 0.0])
        w[0] -= r[5]
        w[1] -= r[6]
        w[2] -= r[7]
    rows = [
        [*k, n, wall, mins, None, None, {}] for k, (n, wall, mins) in waits.items() if n
    ]
    return (lo["t"], hi["t"]), sorted(mw.items()), rows


def authority_tables(rec, d_names, all_lps, win):
    names = rec["lps"]
    idx = {n: k for k, n in enumerate(names)}
    mask_wall, waits, span = rec["mask_wall"], rec["waits"], (0.0, rec.get("wall"))
    if win is not None:
        span, mask_wall, waits = window(rec, *win)
    if not d_names:
        d_names = [n for n in names if n.startswith("engine-D")]
    d_bits = sum(1 << idx[n] for n in d_names if n in idx)
    run = running_walls(names, mask_wall)
    total = sum(s for _, s in mask_wall)
    out = {"span": span, "total_wall": total, "d": d_names, "window": win is not None}

    lp_rows = []
    for k, n in enumerate(names):
        w = rec["wait"][n]
        lp_rows.append(
            {
                "lp": n,
                "running_s": run[k],
                # in a window, the wall it did not run (masks); else its waits
                "waiting_s": w["sum"] if win is None else total - run[k],
                "run_share": run[k] / total if total else None,
                "calls": rec["calls"][n],
                "grants": rec["grants"][n],
                "steps": rec["steps"][n],
                "authority_busy_s": rec["busy"][n],
                "run_mean": (mean(rec["run"][n])),
                "wait_mean": mean(w),
                "grant_to_call_mean": (mean(rec["grant_to_call"][n])),
            }
        )
    out["lps"] = lp_rows

    d_wall, both = overlap(names, mask_wall, d_bits)
    out["overlap"] = [
        {
            "lp": n,
            "both_s": both[k],
            "of_d": both[k] / d_wall if d_wall else None,
            "of_lp": both[k] / run[k] if run[k] else None,
        }
        for k, n in enumerate(names)
        if not (d_bits >> k & 1)
    ]
    out["d_running_s"] = d_wall
    out["top_sets"] = [
        {"running": [names[k] for k in range(len(names)) if m >> k & 1], "wall_s": s}
        for m, s in sorted(mask_wall, key=lambda ms: -ms[1])[:12]
    ]
    out["headroom"] = {
        n: rec["headroom"][n] | {"no_ceiling": rec["no_ceiling"][n]} for n in names
    }

    who = None if all_lps else set(d_names)
    wrows = []
    for r in waits:
        lp, binder, kind, group, state, n, wall, mins = r[:8]
        if who is not None and lp not in who:
            continue
        wrows.append(
            {
                "lp": lp,
                "binder": binder,
                "kind": kind,
                "group": group,
                "state": state,
                "n": n,
                "wall_s": wall,
                "sum_min_s": mins,
                "remaining_s": r[8] if len(r) > 8 else None,
                "open": r[9] if len(r) > 9 else None,
            }
        )
    wrows.sort(key=lambda w: -w["wall_s"])
    out["waits"] = wrows
    by_kind = {}
    for w in wrows:
        k = (w["lp"], w["kind"], w["state"])
        a = by_kind.setdefault(k, [0, 0.0, 0.0])
        a[0] += w["n"]
        a[1] += w["wall_s"]
        a[2] += w["sum_min_s"]
    out["waits_by_kind"] = [
        {
            "lp": k[0],
            "kind": k[1],
            "state": k[2],
            "n": v[0],
            "wall_s": v[1],
            "sum_min_s": v[2],
        }
        for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1][1])
    ]
    holds = [h for h in rec["holds"] if who is None or h[0] in who]
    out["holds"] = [
        {"lp": h[0], "binder": h[1], "kind": h[2], "group": h[3], "n": h[4]}
        for h in sorted(holds, key=lambda h: -h[4])
    ]
    return out


def print_authority(rec, t):
    when = rec.get("t0_epoch")
    print(f"== authority {rec['_path']}")
    print(
        f"first request {datetime.fromtimestamp(when, timezone.utc).isoformat() if when else '-'}; "
        f"wall {fmt_s(rec.get('wall'))}; ended {rec.get('ended')}; writes {rec.get('writes')}; "
        f"client runs {rec.get('client_runs')}"
    )
    if t["span"] != (0.0, rec.get("wall")):
        print(
            f"window: {fmt_s(t['span'][0])} .. {fmt_s(t['span'][1])} after the first request"
        )
    print(
        f"\n-- 1. per LP (running = grant to next wait; total {fmt_s(t['total_wall'])})"
    )
    if t["window"]:
        print(
            "in the window: running and not running; calls, grants and means are the whole run's"
        )
    print(
        table(
            [
                [
                    r["lp"],
                    fmt_s(r["running_s"]),
                    fmt_s(r["waiting_s"]),
                    f"{r['run_share']:.3f}" if r["run_share"] is not None else "-",
                    kinds(r["calls"]),
                    kinds(r["grants"]),
                    kinds(r["steps"]),
                    fmt_s(r["authority_busy_s"]),
                    fmt_s(r["run_mean"]),
                    fmt_s(r["wait_mean"]),
                    fmt_s(r["grant_to_call_mean"]),
                ]
                for r in t["lps"]
            ],
            [
                "lp",
                "running",
                "not running" if t["window"] else "waiting",
                "run/total",
                "calls",
                "grants",
                "own steps",
                "CA busy",
                "run mean",
                "wait mean",
                "grant->call",
            ],
        )
    )
    print(
        f"\n-- 2. overlap with {', '.join(t['d']) or '(no engine-D)'} (it ran {fmt_s(t['d_running_s'])})"
    )
    print(
        table(
            [
                [
                    o["lp"],
                    fmt_s(o["both_s"]),
                    f"{o['of_d']:.3f}" if o["of_d"] is not None else "-",
                    f"{o['of_lp']:.3f}" if o["of_lp"] is not None else "-",
                ]
                for o in t["overlap"]
            ],
            ["lp", "both ran", "of D's running", "of its running"],
        )
    )
    print("\nrunning sets holding the most wall:")
    print(
        table(
            [
                [fmt_s(s["wall_s"]), " ".join(s["running"]) or "(none)"]
                for s in t["top_sets"]
            ],
            ["wall", "running"],
        )
    )
    print("\n-- 3. grant headroom (ceiling - grant), log2 buckets of simulated seconds")
    for n, h in t["headroom"].items():
        if h["n"] or h["no_ceiling"]:
            mean_ = mean(h)
            print(
                f"{n}: n={h['n']} no_ceiling={h['no_ceiling']} mean={fmt_s(mean_)}  {hist_line(h['log2_hist'])}"
            )
    print(
        "\n-- 4. what bound the waits (gain bound = sum of min(wait, binder's remaining run))"
    )
    print(
        table(
            [
                [
                    w["lp"],
                    w["binder"],
                    w["kind"],
                    w["group"],
                    w["state"],
                    w["n"],
                    fmt_s(w["wall_s"]),
                    fmt_s(w["wall_s"] / w["n"]) if w["n"] else "-",
                    fmt_s(w["sum_min_s"]),
                    fmt_s(w["remaining_s"]),
                    w["open"] if w["open"] is not None else "-",
                ]
                for w in t["waits"][:40]
            ],
            [
                "lp",
                "binder",
                "kind",
                "group",
                "binder at grant",
                "waits",
                "wall",
                "mean",
                "sum min",
                "remaining",
                "open",
            ],
        )
    )
    if len(t["waits"]) > 40:
        print(f"... {len(t['waits']) - 40} more rows (--json for all)")
    print("\nby kind:")
    print(
        table(
            [
                [
                    w["lp"],
                    w["kind"],
                    w["state"],
                    w["n"],
                    fmt_s(w["wall_s"]),
                    fmt_s(w["sum_min_s"]),
                ]
                for w in t["waits_by_kind"]
            ],
            ["lp", "kind", "binder at grant", "waits", "wall", "sum min"],
        )
    )
    print("\nholds (`_due` found the LP held, per scan):")
    print(
        table(
            [
                [h["lp"], h["binder"], h["kind"], h["group"], h["n"]]
                for h in t["holds"][:40]
            ],
            ["lp", "binder", "kind", "group", "holds"],
        )
    )


def lp_tables(rec):
    def dist_rows(d):
        return {k: v for k, v in sorted(d.items())}

    return {
        "lp": rec["lp"],
        "pid": rec["pid"],
        "calls": rec.get("calls"),
        "ca_send": rec.get("ca_send"),
        "paid": rec.get("paid"),
        "send": dist_rows(rec["send"]),
        "recv": dist_rows(rec["recv"]),
        "call": dist_rows(rec["call"]),
        "standing": rec.get("standing", {}),
        "floors": rec.get("floors", {}),
        "margins": rec.get("margins", []),
    }


def print_lps(ts):
    print("\n-- 5. LP side, per process")
    rows = []
    for t in ts:
        for kind in sorted(set(t["send"]) | set(t["recv"])):
            s, r, c = t["send"].get(kind), t["recv"].get(kind), t["call"].get(kind)
            rows.append(
                [
                    t["lp"],
                    kind,
                    s["n"] if s else 0,
                    fmt_s(s["sum"]) if s else "-",
                    fmt_s(r["sum"]) if r else "-",
                    fmt_s(c["sum"]) if c else "-",
                    fmt_s(mean(c)),
                ]
            )
    print(
        table(
            rows,
            [
                "lp",
                "kind",
                "sends",
                "in send",
                "blocked in recv",
                "send->grant",
                "mean",
            ],
        )
    )
    rows = []
    for t in ts:
        for ch, c in t["standing"].items():
            raise_ = c["raise"]
            lead = c["lead"]
            rows.append(
                [
                    t["lp"],
                    ch,
                    c["calls"],
                    c["capped"],
                    c["p_open_inf"],
                    c["raised"],
                    fmt_s(mean(raise_)),
                    fmt_s(mean(lead)),
                    kinds(c["by_kind"]),
                ]
            )
    if rows:
        print(
            "\nstanding promises (capped: P_open < now + least, open writes cap the promise):"
        )
        print(
            table(
                rows,
                [
                    "lp",
                    "channel",
                    "calls",
                    "capped",
                    "P_open inf",
                    "raised",
                    "mean raise",
                    "mean lead over clock",
                    "by kind",
                ],
            )
        )
    rows = [[t["lp"], g, kinds(c)] for t in ts for g, c in t["floors"].items()]
    if rows:
        print("\nfloor groups, the floor each TAR/NER states:")
        print(table(rows, ["lp", "group", "states"]))
    rows = []
    for t in ts:
        for kind, ch, d in t["margins"]:
            neg = d["log2_hist"].get("neg", 0)
            rows.append(
                [
                    t["lp"],
                    kind,
                    ch,
                    d["n"],
                    fmt_s(d["min"]),
                    fmt_s(mean(d)),
                    neg,
                ]
            )
    if rows:
        print("\nsend margins over each checked bound (departure - bound):")
        print(table(rows, ["lp", "bound", "channel", "sends", "min", "mean", "below"]))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("dirs", nargs="+")
    p.add_argument(
        "--d", action="append", default=[], help="engine-D LP name (repeatable)"
    )
    p.add_argument(
        "--all", action="store_true", help="every LP's waits and holds, not D's alone"
    )
    p.add_argument("--window", nargs=2, type=float, metavar=("A", "B"))
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    result = {}
    for where in args.dirs:
        auth, lps = load(where)
        if not auth and not lps:
            print(
                f"{where}: no counters (authority.*.json / lp.*.json)", file=sys.stderr
            )
            continue
        ats = [authority_tables(r, args.d, args.all, args.window) for r in auth]
        lts = [lp_tables(r) for r in lps]
        result[where] = {"authority": ats, "lps": lts}
        if args.json:
            continue
        print(f"#### {where}")
        for r, t in zip(auth, ats):
            print_authority(r, t)
        if lts:
            print_lps(lts)
        print()
    if args.json:
        json.dump(
            result,
            sys.stdout,
            indent=1,
            default=lambda x: (
                None if isinstance(x, float) and not math.isfinite(x) else str(x)
            ),
        )
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
