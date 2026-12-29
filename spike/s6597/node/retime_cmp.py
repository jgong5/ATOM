# SPDX-License-Identifier: MIT
"""retime_cmp.py RES SUFFIX [--rows RUNS]: jgong5/ATOM#6597's per-point check after the re-time (ctrix, 12-30 00:12):
each of the eight points' timed run on the speed-up tree (tag HP_cNNN_<SUFFIX>: spd1 the head, spdw without #5841,
spdx without #5357, spdy without both) against the old snapshot's (its counted run of sha 5d22db8ea6, found by sha: HP_cNNN_time or a set-aside
HP_cNNN_time.old<stamp>), bit for bit, by the four hashes
bst_post.py wrote into each post (ident_cmp.py's FIELDS: the step table, the engine steps, the client summary, the
records). c160 is a segment of c120's server run, whose hashes cover both segments: it is judged with c120. A point
that differs is VOID for the table: rerun it on another tree (the 44 starter's TREE and POINTS). With --rows RUNS
(on the node, where the runs' directories are) each differing kind's first differing row is named. Stdlib only;
reads RES/<tag>/post.v8.json before post.json (rejudge.sh's). Prints one line a point, then a summary line."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ident_cmp import FIELDS, KINDS, OLD_SHA, first_diff, old_timed  # noqa: E402

POINTS = ("c1", "c16", "c64", "c120", "c128", "c140", "c256")
SHAS = {
    "spd1": "7ac2c640b236bd03a0ce310c59c61f51f4c5c674",
    "spdx": "470fc48361d06c032026a695cb8d172b0c40bce5",
    "spdw": "29f9334e76efaf1a69a7c55930a20241d8e1031c",
    "spdy": "510eaf44f1539323acee7af82317cbdaef1d40b9",
}


def post(res, tag):
    d = Path(res) / tag
    for name in ("post.v8.json", "post.json"):
        try:
            return json.loads((d / name).read_text())
        except (OSError, ValueError):
            continue
    return None


def main():
    a = sys.argv[1:]
    runs = None
    if "--rows" in a:
        i = a.index("--rows")
        runs = a[i + 1]
        del a[i : i + 2]
    res, sfx = a[0], a[1]
    print(f"FIELDS {FIELDS}")
    same, void, pending = [], [], []
    for p in POINTS:
        nt = f"HP_c{int(p[1:]):03d}_{sfx}"
        o, n = old_timed(res, p), post(res, nt)  # the old snapshot's counted run, found by its sha, not its tag
        names = f"{p}{' and c160 (its first segment)' if p == 'c120' else ''}"
        if o is None:
            print(f"POINT {names} PENDING: no counted run of the old snapshot (sha {OLD_SHA[:10]}) yet")
            pending.append(p)
            continue
        ot = f"{o['tag']} (sha {o['sha'][:10]})"
        if n is None:
            print(f"POINT {names} PENDING: no run {nt} yet")
            pending.append(p)
            continue
        if n.get("sha") != SHAS.get(sfx):
            print(f"POINT {names} WRONG_TREE: {nt} ran {str(n.get('sha'))[:10]}, not {SHAS.get(sfx, '?')[:10]}")
            void.append(p)
            continue
        if n.get("rc") != [0, 0]:
            print(f"POINT {names} RUN_FAIL: {nt} rc {n.get('rc')}")
            void.append(p)
            continue
        ho, hn = o.get("hashes") or {}, n.get("hashes") or {}
        diff = [k for k in KINDS if ho.get(k) != hn.get(k)] if ho and hn else ["no hashes"]
        state = "counted" if n["verdict"]["counted"] else ("void" if n["verdict"]["void"] else "not counted")
        if diff:
            rows = "; ".join(f"{k}: {first_diff(runs, k, o['tag'], nt)}" for k in diff if k in KINDS) if runs else ""
            print(f"POINT {names} DIFF {','.join(diff)}: VOID for the table, rerun on another tree{(' (' + rows + ')') if rows else ''}")
            void.append(p)
        else:
            print(f"POINT {names} SAME as {ot} (the new run {state})")
            same.append(p)
    print(f"SUMMARY {sfx}: same {' '.join(same) or '-'}; void {' '.join(void) or '-'}; pending {' '.join(pending) or '-'}"
          f"{'; rerun: TIMED_POINTS=' + repr(' '.join(void)) if void else ''}")


if __name__ == "__main__":
    main()
