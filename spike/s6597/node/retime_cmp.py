# SPDX-License-Identifier: MIT
"""retime_cmp.py RES SUFFIX [--rows RUNS | --own RUNS]: jgong5/ATOM#6597's per-point check after the re-time (ctrix, 12-30 00:12):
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
step-table hash) to RES/retime_cmp_<SUFFIX>.json, which table.py reads: a speed-up run not SAME there is flagged. --rows refuses
(nothing written) while gpu-44 times, at its start and again before each point's rows are read: a #6597 lane or driver,
#6596's round driver (node.sh, alive between its runs while its container xingjche_6596_run is gone), any
xingjche_6596_* container, or podman or pgrep not answering (settle44.sh runs it after the timing).
--own RUNS: the same states, file and SETTLED line from the re-time's own lease before its release (watch.sh SETTLE,
ctrix 12-30 01:16), beside #6596's timing as the lanes' posts were: it refuses only while a #6597 lane, driver or lane
container is up, or podman or pgrep does not answer, and reads no more than those posts did: no file where the four
hashes agree; where the step table alone differs (one HP manifest, one row count), the new run's step_table.txt once,
whole, its line 1's law-store tree name written as the old run's (its sha's TREE_SHAS name, hpsnp0: no old file is
read, so lane.sh's removal of a run's directory before a rerun does not matter), SAME when that hashes to the old post's
step-table sha256 (equal bytes but that name); nothing else is read, so another difference is VOID with no row named
(--rows names it), and a table not readable leaves the point UNSETTLED. A step table RES/retime_cmp_<SUFFIX>.json already
holds SAME for, against the same old step table (both raw sha256s; a later turn's rerun of another point), is not read
again. The file also records each point's old step-table sha256 (old_step_tables) for that."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ beside the scripts (a VER copy is checked by its MD5SUMS) or in a tree
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ident_cmp import FIELDS, KINDS, LAW_STORE, NOTES, OLD_SHA, TREE_SHAS, compare, old_timed  # noqa: E402  (the step-table normalization)

POINTS = ("c1", "c16", "c64", "c120", "c128", "c140", "c256")
SHAS = {
    "spd1": "7ac2c640b236bd03a0ce310c59c61f51f4c5c674",
    "spdx": "470fc48361d06c032026a695cb8d172b0c40bce5",
    "spdw": "29f9334e76efaf1a69a7c55930a20241d8e1031c",
    "spdy": "510eaf44f1539323acee7af82317cbdaef1d40b9",
}
# this uid's timing drivers on gpu-44: #6597's node/drive.sh and node/lane.sh, and #6596's node.sh as launch.sh starts it
# (bash /media/NVME/var/tmp/<user>/spk/4922/x6596/bin/<spike head>/node.sh round ...); the brackets keep pgrep off a
# shell line that carries this pattern
DRIVERS = r"[n]ode/(drive|lane)\.sh|[x]6596/bin/.*/node\.sh"


def timing(other=True):
    """What of #6597's timing (and with other, #6596's) is up on this node; exits REFUSED when podman or pgrep does not
    answer."""
    busy, drivers, ctrs = [], DRIVERS, r"xingjche_6597_[AB]$|xingjche_6596_"
    if not other:
        drivers, ctrs = DRIVERS.split("|[x]6596")[0], r"xingjche_6597_[AB]$"
    for cmd in (["podman", "ps", "-a", "--format", "{{.Names}}"], ["pgrep", "-u", str(os.getuid()), "-af", drivers]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        except (OSError, subprocess.TimeoutExpired) as e:
            sys.exit(f"REFUSED: {cmd[0]} did not answer ({e.__class__.__name__}): is timing running?")
        if r.returncode > (1 if cmd[0] == "pgrep" else 0):  # pgrep: 1 is "none"
            sys.exit(f"REFUSED: {cmd[0]} failed (rc {r.returncode}: {r.stderr.strip()[:200]}): is timing running?")
        if cmd[0] == "pgrep":  # "PID ARGS": the pid and the driver script
            busy += [f"{x.split()[0]} {next((w for w in x.split() if w.endswith('.sh')), '?')}" for x in r.stdout.splitlines()]
        else:
            busy += [x for x in r.stdout.split() if re.match(ctrs, x)]
    return busy


def as_old(new, tree):
    """sha256 of the step table `new`, read once in 16 MiB blocks, with its line 1's law-store tree name written `tree`;
    None when it is unreadable or not a step table."""
    try:
        h = hashlib.sha256()
        with open(new, "rb") as f:
            first = f.readline()
            if not first.startswith(b"configuration "):
                return None
            h.update(LAW_STORE.sub(rb"\g<1>" + tree.encode() + rb"\g<2>", first))
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        return h.hexdigest()
    except OSError:
        return None


def own_cmp(runs, o, n, nt, known=False):
    """--own: (state, why), state SAME, VOID or UNSETTLED; reads only what the module docstring says. known: this very
    step table (its raw sha256) was SAME before, so it is not read again."""
    ho, hn = o.get("hashes") or {}, n.get("hashes") or {}
    if not ho or not hn:
        return "VOID", "no hashes in a post"
    kinds = [k for k in KINDS if ho.get(k) != hn.get(k)]
    if not kinds:
        return "SAME", ""
    if (kinds != ["step_table"] or not o.get("hp_manifest_sha256") or o.get("hp_manifest_sha256") != n.get("hp_manifest_sha256")
            or (ho["step_table"] or [None, None])[1] != (hn["step_table"] or [None, None])[1]):
        return "VOID", f"{' and '.join(kinds)} differ (HP manifest or rows apart where the step table alone does; no row read)"
    if known:
        return "SAME", "this step table (raw sha256) settled SAME before: not read again"
    tree = next((k for k, v in TREE_SHAS.items() if v == o.get("sha")), None)
    x = as_old(Path(runs) / nt / "sim" / "step_table.txt", tree) if tree else None
    if x is None:
        return "UNSETTLED", "a step table not readable here"
    if x != ho["step_table"][0]:
        return "VOID", f"the step table differs beyond line 1's law-store tree name (sha256 {x[:12]} written as the old run's, not {ho['step_table'][0][:12]}; no row read)"
    return "SAME", f"the step tables differ in line 1's law-store tree name alone: the new one, written as the old run's, has its sha256 {x}"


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
    runs = own = None
    for opt in ("--rows", "--own"):
        if opt in a:
            i = a.index(opt)
            runs, own = a[i + 1], opt == "--own"
            del a[i : i + 2]
    res, sfx = a[0], a[1]
    if runs:  # reading the runs' step tables on gpu-44 waits for its timing to end, #6597's and (--rows) #6596's (ctrix, 12-30)
        busy = timing(other=not own)
        if busy:
            sys.exit(f"REFUSED: {'--own' if own else '--rows'} reads the runs' files, and this node is timing ({', '.join(busy)}): run it after the timing ends")
    print(f"FIELDS {FIELDS}")
    out = Path(res) / f"retime_cmp_{sfx}.json"
    prev = {}  # --own: an earlier pass's verdicts, reused for a step table it held SAME
    if own:
        try:
            prev = json.loads(out.read_text())
        except (OSError, ValueError):
            pass
        if prev.get("sha") != SHAS.get(sfx):
            prev = {}
    same, void, pending, unsettled = [], [], [], []
    seen = {}  # point: the new run's raw step-table sha256, so table.py can tell a later rerun from the run judged
    olds = {}  # point: the old run's, so --own reuses a SAME only against the same old table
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
        seen[p], olds[p] = (hn.get("step_table") or [None])[0], (ho.get("step_table") or [None])[0]
        state = "counted" if n["verdict"]["counted"] else ("void" if n["verdict"]["void"] else "not counted")
        if own:
            known = (seen[p] is not None and (prev.get("points") or {}).get(p) == "SAME" and (prev.get("step_tables") or {}).get(p) == seen[p]
                     and (prev.get("old_step_tables") or {}).get(p) == olds[p])
            k, why = own_cmp(runs, o, n, nt, known)
            print(f"POINT {names} " + {"SAME": f"SAME as {ot} (the new run {state}){f' ({why})' if why else ''}",
                                       "VOID": f"DIFF {why}: VOID (own: no row read; settle with rows mode after #6596, which names the first differing row)",
                                       "UNSETTLED": f"UNSETTLED: {why}; settle44.sh reads it with --rows"}[k])
            {"SAME": same, "VOID": void, "UNSETTLED": unsettled}[k].append(p)
            continue
        if [k for k in KINDS if ho.get(k) != hn.get(k)] == ["step_table"] and not runs:
            # the step table's first line names the tree's law store (ident_cmp.LAW_STORE): only the run files tell
            print(f"POINT {names} UNSETTLED: the step tables' hashes differ, the rest equal; run on gpu-44 with --rows")
            unsettled.append(p)
            continue
        busy = timing() if runs else []  # a #6596 round started since: stop before this point's rows are read
        if busy:
            sys.exit(f"REFUSED: gpu-44 started timing ({', '.join(busy)}) before {p}'s rows were read: nothing written, "
                     "run it again after the timing ends")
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
    if runs:  # only a --rows or --own pass settles: the login node's leaves the file as it was
        tmp = out.with_suffix(".json.part")
        tmp.write_text(json.dumps({"sfx": sfx, "sha": SHAS.get(sfx), "points": state, "step_tables": seen, "old_step_tables": olds}, sort_keys=True) + "\n")
        os.replace(tmp, out)
    print(f"SETTLED {n8['SAME']}/8 (identical to the old snapshot), UNSETTLED {n8['UNSETTLED']}, VOID {n8['VOID']}, "
          f"PENDING {n8['PENDING']}{'' if n8['SAME'] == 8 else ': not to be published until SETTLED 8/8'}"
          f"{f' (written to {out})' if runs else ' (no --rows: nothing written)'}"
          f"{'; VOID here: own read no row, settle with rows mode after #6596' if own and n8['VOID'] else ''}")


if __name__ == "__main__":
    main()
