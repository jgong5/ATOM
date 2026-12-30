# SPDX-License-Identifier: MIT
"""task_verdict.py RES TAG TREE KIND TIMED [OTHER_RES] | --all TASKS_RES IDENT_RES TIMED: jgong5/ATOM#6597 path A's
verdict of one task (one point x one version), written as verdict6597.json into every run directory the task left:
RES/TAG (the counted try of a timed task, or the repeat), RES/void/TAG.void<k> (a try set aside: the first, on an empty
token store, normally as cold), and for c120 the first segment of its server, posted as point c160 (RES/HP_c160_<suffix>,
RES/void/HP_c160_<suffix>.void<k>). Stdlib only; ident_cmp.py's comparison (same directory).

KIND timed: identity against the old snapshot (ident_cmp.identity_vs_old: the point's counted gpu-44 run, TIMED, by sha
5d22db8ea6, or a rules.ALT_REFERENCES rerun of the point, c140's HP_c140_id0a): the engine steps, the client summary and
the client records must be the same as one of them (the step table is listed, never a fail); causality from the post;
the timing from the post (rules.py's verdict). VERDICT: COUNTED (rules counted it, causality ok, and for version a
IDENTICAL), else VOID_COLD / VOID_RULES / VOID_IDENTITY / VOID_CAUSALITY, or FAILED (rc not [0, 0], or another tree's
sha). Version b (with #6233) is expected to differ in the last digits: its identity is listed, never a void.
A c160 segment's post carries no hashes: it takes its server run's identity (the c120 directory of the same try), and
for a repeat its server's comparison with the timed task.
KIND repeat (untimed, COMPASS_KV_STOP_CHECK=1): the same identity block, the stop and note checks (RUNS, the node's
runs_6597; where that is not there, as on the AAC login, the checks the last verdict file recorded are kept), and
against the timed task of the same point, version and seed (OTHER_RES/HP_c<NNN>_<v><b>t<n>) on the engine steps, the
client summary and the client records: REPEAT_SAME, REPEAT_SAME_UNCHECKED (the same, but a check the run had did not
reach its pass or was not read: NOT_REACHED / NOT_READ), REPEAT_DIFF, REPEAT_PENDING (no counted timed run yet) or
FAILED (a check failed, or rc);
the step table is listed beside them (same_as_timed.step_table), never a fail: a repeat under COMPASS_DRY_POLL_CHECK
(#6223's check) passes no poll, so its authority's step table differs from the timed run's by design.
A post that cannot be read (half copied) is logged and skipped; the others go on.
--all: every task under TASKS_RES (HP_c<NNN>_<v><b>t<n>, in RES or only in RES/void) and every repeat under IDENT_RES
(HP_c<NNN>_<v><b>r<n>) judged again; the tree is hpsn<v><b>. It only reads posts and writes verdict6597.json.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ident_cmp

RUNS = "/media/NVME/var/tmp/xingjche_qle/spk/4921/runs_6597"
TIMING = (
    "client_wall_s",
    "window_s",
    "warmup_s",
    "profiling_s",
    "requests",
    "lane_mhz",
    "run_delay_per_wall",
    "store_growth",
    "try",
    "start",
    "end",
)
TASK = re.compile(r"^HP_c(\d{3})_([a-dghjkmnpqrwz])(\d)([trskyxv])(\d)$")  # y: beside a profiler; x: a split run; v: on a check tree  # t timed; r, s, k repeats (k: on the check trees)


def version(tree):
    # d: batch 5's speed-up trees, each on hpsna4 (without #6233): identity required as version a's
    # e / f: batch 4's check trees (hpsne4 / hpsnf4: hpsna4 / hpsnb4 with the Store shell's dry-poll signature fixed),
    # their repeats judged against hpsna4 / hpsnb4's timed tasks
    # q: a diagnostic tree on version a (hpsnq7: hpsna7 + the head-poll census), identity required as a's
    # g, h, p, r: speed-up trees on hpsna7 (the registry: g no yield_gil, h KV-aggregation skip, p the projection's
    # horizon walk, r spans_average), each judged as version a
    versions = {"a": "without_6233", "b": "with_6233", "d": "without_6233", "e": "without_6233", "f": "with_6233",
                **dict.fromkeys("ghpqr", "without_6233"),
                # m / n: batch 8's merged trees (hpsnm8 / hpsnn8), as a / b
                "m": "without_6233", "n": "with_6233", "k": "without_6233", "c": "without_6233",
                "v": "without_6233", "j": "without_6233", "w": "without_6233",
                # z: the new table's timing tree hpsnz9, hpsnc9's code (e599cfb0a9, on hpsnm8, without #6233) staged with
                # OFFLOAD_PROFILE off (v12b's cells/HPP.sh): identity required as a's
                "z": "without_6233"}  # c, v, w: check trees; j: batch 9's  # k: projection #2's tree (hpsnk8)
    return versions.get(tree[4:5], "unknown")


def load(d):
    try:
        return json.loads((d / "post.json").read_text())
    except (OSError, ValueError):
        return None


def census(run, d, env):
    """COMPASS_HEAD_POLL_CENSUS (a diagnostic; only for a run whose env has it): the "compass: head poll census" lines of
    the run's logs (`run`, the node's runs_6597/TAG), at most 20000 (grep -m per file, the read bounded), into the result
    dir's census.txt, so nobody greps on the node; nothing written where the run logged none."""
    import subprocess

    if "COMPASS_HEAD_POLL_CENSUS=" not in env:
        return
    try:
        out = subprocess.run(["grep", "-rh", "-m", "20001", "--binary-files=text", "compass: head poll census", str(run)],
                             capture_output=True, text=True, timeout=600, check=False).stdout.splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return
    if out:
        note = "# cut at 20000 lines\n" if len(out) > 20000 else ""
        (d / "census.txt").write_text("\n".join(out[:20000]) + "\n" + note)


def server_of(d):
    """A c160 segment's server run directory: the same try's c120 one (HP_c160_<sfx>[.void<k>] -> HP_c120_...)."""
    return d.parent / d.name.replace("HP_c160_", "HP_c120_", 1)


def one(d, tag, point, tree, kind, timed, other):
    p = load(d)
    if p is None:  # half copied or unreadable: no verdict written, the others go on
        return f"{d.name}: post.json unreadable, skipped"
    seg = point == "c160" and tag.startswith("HP_c120_")
    src = server_of(d) if seg else d  # the run whose hashes stand for this one
    q = load(src) if seg else p
    v = p.get("verdict") or {}
    out = {
        "tag": d.name,
        "task": tag,
        "task_kind": kind,
        "point": point,
        "tree": tree,
        "version": version(tree),
        "sha": p.get("sha"),
        "seed": int(tag[-1]),
        "host": p.get("host"),
        "cpus": p.get("cpus"),
        "aiperf_version": p.get("aiperf_version"),
        "rc": p.get("rc"),
        "causality_ok": p.get("causality_ok"),
        "offload_profile": p.get("offload_profile", "on"),  # P's OFFLOAD_PROFILE (rules.offload_profile: before v12b, on)
        "counted": v.get("counted"),
        "void_why": v.get("void_why") or [],
        "provisional": v.get("provisional") or [],
        **{k: p.get(k) for k in TIMING},
    }
    if (
        seg and q is not None
    ):  # a segment's store growth is its server's: its void and store state too (lane.sh voids both)
        sv = q.get("verdict") or {}
        out["counted"] = bool(out["counted"]) and bool(sv.get("counted"))
        out["void_why"] = out["void_why"] + [
            f"server {src.name}: {w}" for w in sv.get("void_why") or []
        ]
        out["store_growth"] = q.get("store_growth")
    cold = any(
        str(w).split(": ", 1)[-1].startswith("cold:") or str(w).startswith("cold:")
        for w in out["void_why"]
    )
    out["store"] = "cold" if cold else "warm"
    if q is None:
        out["identity"] = {"verdict": "NO_SERVER_POST", "from": src.name}
    else:
        out["identity"] = ident_cmp.identity_vs_old(timed, "c120" if seg else point, q)
        if seg:
            out["identity"][
                "from"
            ] = src.name  # c120's server's first segment: its server run's identity
    must = out["version"] == "without_6233"
    if out["seed"] != 1:  # another send-order seed (HP_SEED, the tag's last digit): the old snapshot ran seed 1 alone
        out["identity"] = {"verdict": "NOT_APPLICABLE", "why": f"seed {out['seed']}: the old snapshot's runs are seed 1"}
        must = False
    if p.get("rc") != [0, 0] or p.get("sha") != ident_cmp.TREE_SHAS.get(tree):
        out["verdict"] = "FAILED"
    elif kind == "repeat":
        sc = nc = None
        if (
            not seg
        ):  # the server's run (its logs hold every segment's); a segment has no run directory of its own
            if (Path(RUNS) / d.name).is_dir():
                # each check the repeat ran under (its env: the run's env.txt): its proof's state, as ident_cmp reads it;
                # a run without one (e.g. the census run, COMPASS_HEAD_POLL_CENSUS alone) has no such field
                env = (Path(RUNS) / d.name / "env.txt").read_text(errors="replace") if (Path(RUNS) / d.name / "env.txt").is_file() else ""
                env += (d / "env.txt").read_text(errors="replace") if (d / "env.txt").is_file() else ""
                census(Path(RUNS) / d.name, d, env)
                if "COMPASS_KV_STOP_CHECK=" in env or not env:  # no env.txt read: as before, every repeat ran it
                    sc = ident_cmp.stop_check(RUNS, d.name, ident_cmp.MIN_KEPT.get(point, 100))
                    nc = ident_cmp.note_check(RUNS, d.name, ident_cmp.MIN_NOTES)
                    out["stop_check"] = {"state": sc[0], "text": sc[1]}
                    out["note_check"] = {"state": nc[0], "text": nc[1]}
                for k, name, fn in (("dry_check", "COMPASS_DRY_POLL_CHECK=", ident_cmp.dry_check),
                                    ("proj_check", "COMPASS_KV_PROJ_CHECK=", ident_cmp.proj_check),
                                    ("spans_check", "COMPASS_SPANS_CHECK=", ident_cmp.spans_check),
                                    ("agg_check", "COMPASS_AGG_CHECK=", ident_cmp.agg_check)):
                    if name in env:
                        st, tx = fn(RUNS, d.name)
                        out[k] = {"state": st, "text": tx}
            else:  # not on the node (a regeneration on the AAC login): the checks the last verdict recorded
                try:
                    last = json.loads((d / "verdict6597.json").read_text())
                except (OSError, ValueError):
                    last = {}
                for k in ("dry_check", "proj_check", "spans_check", "agg_check"):  # kept as recorded, where the run had them
                    if last.get(k):
                        out[k] = last[k]
                env = (d / "env.txt").read_text(errors="replace") if (d / "env.txt").is_file() else ""
                if "COMPASS_KV_STOP_CHECK=" in env or not env:  # the run had the stop check (or no env.txt to say)
                    for k in ("stop_check", "note_check"):
                        out[k] = last.get(k) or {
                            "state": "NOT_READ",
                            "text": f"no {RUNS}/{d.name} here",
                        }
                    sc, nc = (out["stop_check"]["state"],), (out["note_check"]["state"],)
        mine = src.name
        tt = Path(other) / (mine[:-2] + "t" + mine[-1]) if other else None
        tq = load(tt) if tt is not None else None
        out["repeat_of"] = tt.name if tt is not None else None
        if seg:
            out["repeat_of_from"] = mine
        if q is None or tq is None or not (tq.get("verdict") or {}).get("counted"):
            out["verdict"] = "REPEAT_PENDING"
        else:
            ha, hb = tq.get("hashes") or {}, q.get("hashes") or {}
            out["same_as_timed"] = {
                k: (
                    "same"
                    if ha.get(k) is not None and ha.get(k) == hb.get(k)
                    else "differs"
                )
                for k in ident_cmp.KINDS
            }
            same = all(out["same_as_timed"][k] == "same" for k in ("steps", "summary", "records"))
            out["verdict"] = "REPEAT_SAME" if same else "REPEAT_DIFF"
            # checked means every check the run had reads its pass: one not reached, or not read here, leaves it unchecked
            states = [(out.get(k) or {}).get("state", "") for k in ("stop_check", "note_check", "dry_check", "proj_check",
                                                                    "spans_check", "agg_check")]
            if same and any(x.endswith("NOT_REACHED") or x == "NOT_READ" for x in states):
                out["verdict"] = "REPEAT_SAME_UNCHECKED"
        if (sc and "FAIL" in sc[0]) or (nc and "FAIL" in nc[0]) or any(
            "FAIL" in (out.get(k) or {}).get("state", "") for k in ("dry_check", "proj_check", "spans_check", "agg_check")
        ):
            out["verdict"] = "FAILED"
    elif not out["causality_ok"]:
        out["verdict"] = "VOID_CAUSALITY"
    elif must and out["identity"]["verdict"] != "IDENTICAL":
        out["verdict"] = "VOID_IDENTITY"
    elif out["counted"]:
        out["verdict"] = "COUNTED"
    else:
        out["verdict"] = "VOID_COLD" if cold else "VOID_RULES"
    (d / "verdict6597.json").write_text(
        json.dumps(out, indent=1, sort_keys=True) + "\n"
    )
    return (
        f"{d.name}: {out['verdict']} (identity {out['identity']['verdict']}"
        f"{' from ' + src.name if seg else ''}, causality {out['causality_ok']}, store {out['store']}, "
        f"client wall {out['client_wall_s']})"
    )


def task(res, tag, tree, kind, timed, other):
    point = f"c{int(tag[4:7])}"
    names = [(tag, point)]
    if (
        point == "c120"
    ):  # its server's first segment, posted as point c160 (after the server: it reads its post)
        names.append((f"HP_c160_{tag[8:]}", "c160"))
    for name, pt in names:
        for d in [res / name, *sorted((res / "void").glob(f"{name}.void*"))]:
            if (d / "post.json").is_file():
                try:
                    print(one(d, tag, pt, tree, kind, timed, other))
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:  # one run's verdict, not the rest
                    print(f"{d.name}: verdict not written ({e.__class__.__name__}: {e})")


def main():
    if sys.argv[1] == "--all":
        tasks, ident, timed = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
        for res, k, kind, other in (
            (tasks, "t", "timed", None),
            (ident, "r", "repeat", tasks),
        ):
            names = {
                d.name.split(".void")[0]
                for d in [*res.glob("HP_c*"), *(res / "void").glob("HP_c*.void*")]
            }
            for tag in sorted(
                n
                for n in names
                if (m := TASK.match(n)) and m.group(4) in ("t" if k == "t" else "rskyxv") and m.group(1) != "160"
            ):
                m = TASK.match(tag)
                v = {"a": "e", "b": "f"}.get(m.group(2), m.group(2)) if m.group(4) == "k" else m.group(2)  # k: the check trees
                v = "v" if m.group(4) == "v" else v  # v: the batch's check tree (hpsnv<N>), its tag's version m
                task(res, tag, f"hpsn{v}{m.group(3)}", kind, timed, other)
        return
    res, tag, tree, kind, timed = (
        Path(sys.argv[1]),
        sys.argv[2],
        sys.argv[3],
        sys.argv[4],
        sys.argv[5],
    )
    task(res, tag, tree, kind, timed, sys.argv[6] if len(sys.argv) > 6 else None)


if __name__ == "__main__":
    main()
