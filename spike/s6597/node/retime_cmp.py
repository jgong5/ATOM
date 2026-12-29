# SPDX-License-Identifier: MIT
"""retime_cmp.py RES SUFFIX [--rows RUNS]: jgong5/ATOM#6597's per-point check after the re-time (ctrix, 12-30 00:12):
each of the eight points' timed run on the speed-up tree (tag HP_cNNN_<SUFFIX>: spd1 the head, spdw without #5841,
spdx without #5357, spdy without both) against the old snapshot's (its counted run of sha 5d22db8ea6, found by sha: HP_cNNN_time or a set-aside
HP_cNNN_time.old<stamp>), bit for bit, by the four hashes
bst_post.py wrote into each post (ident_cmp.py's FIELDS: the step table, the engine steps, the client summary, the
records). c160 is a segment of c120's server run, whose hashes cover both segments: it is judged with c120. A point
that differs is VOID for the table: rerun it on another tree (the 44 starter's TREE and POINTS). With --rows RUNS
(on gpu-44, where the runs' directories are) each differing kind's first differing row is named, and a step table
that differs only in its first line's law-store tree name (/tmp/xingjche_spk/4921/in_<tree>/hppkg/law_store, the
staged tree's name, not a result) counts as the same; without it such a point is UNSETTLED. Stdlib only;
reads RES/<tag>/post.v8.json before post.json (rejudge.sh's). Prints one line a point, then a summary line, then
"SETTLED n/8, UNSETTLED m, VOID k, PENDING p"; with --rows it writes the eight points' states (and each judged run's
step-table hash) to RES/retime_cmp_<SUFFIX>.json, which table.py reads: a speed-up run not SAME there is flagged. --rows refuses while a #6597 lane or driver, or any
xingjche_6596_* container, is on the node, or podman does not answer (settle44.sh runs it after the timing)."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ident_cmp import FIELDS, KINDS, NOTES, OLD_SHA, compare, old_timed  # noqa: E402  (the step-table normalization)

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
    if runs:  # reading the runs' step tables on gpu-44 waits for its timing to end, #6597's and #6596's (ctrix, 12-30)
        busy = []
        for cmd in (["podman", "ps", "-a", "--format", "{{.Names}}"], ["pgrep", "-u", str(os.getuid()), "-f", "[n]ode/(drive|lane).sh"]):
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
            except (OSError, subprocess.TimeoutExpired) as e:
                sys.exit(f"REFUSED: {cmd[0]} did not answer ({e.__class__.__name__}): is timing running?")
            if cmd[0] == "podman" and r.returncode != 0:
                sys.exit(f"REFUSED: podman ps failed (rc {r.returncode}: {r.stderr.strip()[:200]}): is timing running?")
            busy += [x for x in r.stdout.split() if cmd[0] == "pgrep" or re.match(r"xingjche_6597_[AB]$|xingjche_6596_", x)]
        if busy:
            sys.exit(f"REFUSED: --rows reads the runs' files, and this node is timing ({' '.join(busy)}): run it after the timing ends")
    print(f"FIELDS {FIELDS}")
    same, void, pending, unsettled = [], [], [], []
    seen = {}  # point: the new run's raw step-table sha256, so table.py can tell a later rerun from the run judged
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
        seen[p] = (hn.get("step_table") or [None])[0]
        state = "counted" if n["verdict"]["counted"] else ("void" if n["verdict"]["void"] else "not counted")
        if [k for k in KINDS if ho.get(k) != hn.get(k)] == ["step_table"] and not runs:
            # the step table's first line names the tree's law store (ident_cmp.LAW_STORE): only the run files tell
            print(f"POINT {names} UNSETTLED: the step tables' hashes differ, the rest equal; run on gpu-44 with --rows")
            unsettled.append(p)
            continue
        n0 = len(NOTES)
        d = compare(runs, {**o, "tag": o["tag"]}, {**n, "tag": nt})
        if d:
            print(f"POINT {names} DIFF {d}: VOID for the table, rerun on another tree")
            void.append(p)
        else:
            note = f" ({NOTES[-1].split(': ', 1)[1]})" if len(NOTES) > n0 else ""
            print(f"POINT {names} SAME as {ot} (the new run {state}){note}")
            same.append(p)
    print(f"SUMMARY {sfx}: same {' '.join(same) or '-'}; void {' '.join(void) or '-'}; unsettled {' '.join(unsettled) or '-'}; "
          f"pending {' '.join(pending) or '-'}{'; rerun: TIMED_POINTS=' + repr(' '.join(void)) if void else ''}")
    # the eight points (c160 shares c120's run), for table.py: RES/retime_cmp_<sfx>.json
    state = {p: k for k, ps in (("SAME", same), ("VOID", void), ("UNSETTLED", unsettled), ("PENDING", pending)) for p in ps}
    state["c160"] = state.get("c120", "PENDING")
    n8 = {k: sum(v == k for v in state.values()) for k in ("SAME", "VOID", "UNSETTLED", "PENDING")}
    out = Path(res) / f"retime_cmp_{sfx}.json"
    if runs:  # only a --rows pass settles: the login node's leaves the file as it was
        tmp = out.with_suffix(".json.part")
        tmp.write_text(json.dumps({"sfx": sfx, "sha": SHAS.get(sfx), "points": state, "step_tables": seen}, sort_keys=True) + "\n")
        os.replace(tmp, out)
    print(f"SETTLED {n8['SAME']}/8 (identical to the old snapshot), UNSETTLED {n8['UNSETTLED']}, VOID {n8['VOID']}, "
          f"PENDING {n8['PENDING']}{'' if n8['SAME'] == 8 else ': not to be published until SETTLED 8/8'}"
          f"{f' (written to {out})' if runs else ' (no --rows: nothing written)'}")


if __name__ == "__main__":
    main()
