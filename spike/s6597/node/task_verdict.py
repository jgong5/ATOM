# SPDX-License-Identifier: MIT
"""task_verdict.py RES TAG TREE KIND TIMED [OTHER_RES]: jgong5/ATOM#6597 path A's verdict of one task (one point x one
version), written as verdict6597.json into every run directory the task left: RES/TAG (the counted try of a timed task,
or the repeat), RES/void/TAG.void<k> (a try set aside: the first, on an empty token store, normally as cold), and for
c120 the first segment of its server, posted as point c160 (RES/HP_c160_<suffix>, RES/void/HP_c160_<suffix>.void<k>).
Stdlib only; ident_cmp.py's comparison (same directory).

KIND timed: identity against the old snapshot's counted gpu-44 run of the point (TIMED, by sha 5d22db8ea6): the engine
steps, the client summary and the client records must be the same (the step table is listed, never a fail); causality
from the post; the timing from the post (rules.py's verdict). VERDICT: COUNTED (rules counted it, causality ok, and for
version a the three hashes the same), else VOID_COLD / VOID_RULES / VOID_IDENTITY / VOID_CAUSALITY, or FAILED (rc not
[0, 0]). Version b (with #6233) is expected to differ in the last digits: its identity is listed, never a void.
KIND repeat (untimed, COMPASS_KV_STOP_CHECK=1): the same identity block, the stop and note checks (RUNS, the node's
runs_6597), and against the timed task of the same point, version and seed (OTHER_RES/HP_c<NNN>_<v><b>t<n>) on all four
hashes: REPEAT_SAME, REPEAT_DIFF, REPEAT_PENDING (no counted timed run yet) or FAILED.
"""

import json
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


def version(tree):
    return {"a": "without_6233", "b": "with_6233"}.get(tree[4:5], "unknown")


def identity(timed, point, p):
    ref = ident_cmp.old_timed(timed, point)
    if ref is None:
        return {"verdict": "NO_REFERENCE"}
    ha, hb = ref.get("hashes") or {}, p.get("hashes") or {}
    out = {"ref_tag": ref.get("tag"), "ref_sha": ref.get("sha")}
    for k in ("steps", "summary", "records", "step_table"):
        out[k] = (
            "same" if ha.get(k) is not None and ha.get(k) == hb.get(k) else "differs"
        )
    out["verdict"] = (
        "IDENTICAL"
        if all(out[k] == "same" for k in ("steps", "summary", "records"))
        else "DIFFERENT"
    )
    return out


def one(d, tag, point, tree, kind, timed, other):
    p = json.loads((d / "post.json").read_text())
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
        "counted": v.get("counted"),
        "void_why": v.get("void_why") or [],
        "provisional": v.get("provisional") or [],
        **{k: p.get(k) for k in TIMING},
    }
    cold = any(str(w).startswith("cold:") for w in out["void_why"])
    out["store"] = "cold" if cold else "warm"
    out["identity"] = identity(timed, point, p)
    must = out["version"] == "without_6233"
    if p.get("rc") != [0, 0] or p.get("sha") != ident_cmp.TREE_SHAS.get(tree):
        out["verdict"] = "FAILED"
    elif kind == "repeat":
        name, sc, nc = d.name, ("", ""), ("", "")
        if (
            name == tag
        ):  # the server's run (its logs hold every segment's); a segment has no run directory of its own
            sc = ident_cmp.stop_check(RUNS, name, ident_cmp.MIN_KEPT.get(point, 100))
            nc = ident_cmp.note_check(RUNS, name, ident_cmp.MIN_NOTES)
            out["stop_check"] = {"state": sc[0], "text": sc[1]}
            out["note_check"] = {"state": nc[0], "text": nc[1]}
        tt = Path(other) / (name[:-2] + "t" + name[-1]) if other else None
        q = (
            json.loads((tt / "post.json").read_text())
            if tt is not None and (tt / "post.json").is_file()
            else None
        )
        out["repeat_of"] = tt.name if tt is not None else None
        if q is None or not (q.get("verdict") or {}).get("counted"):
            out["verdict"] = "REPEAT_PENDING"
        else:
            ha, hb = q.get("hashes") or {}, p.get("hashes") or {}
            out["same_as_timed"] = {
                k: (
                    "same"
                    if ha.get(k) is not None and ha.get(k) == hb.get(k)
                    else "differs"
                )
                for k in ident_cmp.KINDS
            }
            same = all(x == "same" for x in out["same_as_timed"].values())
            out["verdict"] = "REPEAT_SAME" if same else "REPEAT_DIFF"
        if "FAIL" in sc[0] or "FAIL" in nc[0]:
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
        f"{d.name}: {out['verdict']} (identity {out['identity']['verdict']}, causality {out['causality_ok']}, "
        f"store {out['store']}, client wall {out['client_wall_s']})"
    )


def main():
    res, tag, tree, kind, timed = (
        Path(sys.argv[1]),
        sys.argv[2],
        sys.argv[3],
        sys.argv[4],
        sys.argv[5],
    )
    other = sys.argv[6] if len(sys.argv) > 6 else None
    point = f"c{int(tag[4:7])}"
    names = [(tag, point)]
    if point == "c120":  # its server's first segment, posted as point c160
        names.append((f"HP_c160_{tag[8:]}", "c160"))
    for name, pt in names:
        for d in [res / name, *sorted((res / "void").glob(f"{name}.void*"))]:
            if (d / "post.json").is_file():
                print(one(d, tag, pt, tree, kind, timed, other))


if __name__ == "__main__":
    main()
