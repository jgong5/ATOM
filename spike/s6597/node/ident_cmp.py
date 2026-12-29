# SPDX-License-Identifier: MIT
"""ident_cmp.py RUNS RES PLAN [TIMED_RES]: jgong5/ATOM#6597's identity check, judged from what its runs left. Stdlib only.

PLAN (plans/ident.txt): "ID KIND POINT TREE TAG TIMEOUT_S COND [NAME=VALUE ...]". Trees: hpsnp0 the old snapshot
(5d22db8ea6), hpsnp1 the speed-up head, hpsnpx the head without #5357, hpsnpy without #5357 and #5841, hpsnpw without
#5841. A run is done once RES/TAG/post.json is there; it compares by the four hashes bst_post.py wrote into it (the
lane's post): the authority's step table (sha256 and rows), the engine steps (ids renumbered), the client summary
(aiperf's profile_export_aiperf.csv) and the client records (a sorted multiset, aiperf's random ids dropped). Not
compared: the authority's own client-*/summary.json (requests served, stall diagnostics, walls), which vary between
two runs of one tree. Where two hashes differ, the first differing row is read from RUNS/TAG (step_table.txt,
profile_export_aiperf.csv, the canonical records, the raw steps/*.jsonl lines).
A run with COMPASS_KV_STOP_CHECK=1 is read for its proof from every file under RUNS/TAG: each P stage's "KV notice at
done, stage N: on" line has its "KV stop check, stage N: on" line; the most kept stops checked equal a stage logged
(the lines at 1, 10, 100 and every 1000: the deployment ends by SIGTERM, so no exit line is counted on), with the
projections made then; no "COMPASS_KV_STOP_CHECK: stage N kept the stop" raise. Passed (STOP_CHECK) only with every
stage at MIN kept or more (c16 100, c256 1000, the reviewer's bars); a stage under it with no raise is
STOP_CHECK_NOT_REACHED ("c16 did not reach the keep path", c16 没走到), never a pass; a raise or a missing line is
STOP_CHECK_FAIL. Prints the fields it compares, one line a finding, then "COND H_FAIL=... X_FAIL=... SC_FAIL=..."
(yes / no / pending; SC_FAIL is yes only on a raise or a missing line)."""

import json
import re
import subprocess
import sys
from pathlib import Path

KINDS = ("step_table", "steps", "summary", "records")
# bst_post.py's (v5.15.1): aiperf's per-run random ids, dropped from each record's metadata with every *_correlation_id
RANDOM = {"x_request_id", "x_correlation_id", "root_correlation_id", "parent_correlation_id", "worker_id",
          "record_processor_id"}
# result.py's (e021701d28): ATOM's per-run request, early-handoff and transfer ids, renumbered by first use in the steps
ID = re.compile(rb"(?:chatcmpl|early)-[0-9a-f]{32}|xfer-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
MIN_KEPT = {"c16": 100, "c256": 1000}
FIELDS = ("compared, whole: the step table (step_table.txt, sha256 and rows); the engine steps (every steps/*.jsonl, "
          "ATOM's per-run request, early-handoff and transfer ids renumbered by first use); the client summary "
          "(profile_export_aiperf.csv, the whole file); the client records (profile_export.jsonl as a sorted multiset, "
          f"metadata keys dropped: {', '.join(sorted(RANDOM))} and every *_correlation_id). Not compared: the "
          "authority's client-*/summary.json (requests served, stall diagnostics, walls), and nothing else is left out")


def plan(path):
    items = []
    for line in Path(path).read_text().splitlines():
        w = line.split()
        if not w or w[0].startswith("#"):
            continue
        items.append({"id": w[0], "kind": w[1], "point": w[2], "tree": w[3], "tag": w[4], "cond": w[6],
                      "env": w[7:]})
    return items


def post(res, tag):
    try:
        return json.loads((Path(res) / tag / "post.json").read_text())
    except (OSError, ValueError):
        return None


def first_lines(a, b):
    try:
        with open(a, errors="replace") as fa, open(b, errors="replace") as fb:
            for n, (x, y) in enumerate(zip(fa, fb), 1):
                if x != y:
                    return f"line {n}: {x.strip()[:160]!r} vs {y.strip()[:160]!r}"
            return "one file is a prefix of the other"
    except OSError as e:
        return f"unreadable ({e.__class__.__name__})"


def canon_records(run):
    out = []
    try:
        with open(run / "sim" / "artifacts" / "profile_export.jsonl", "rb") as f:
            for line in f:
                r = json.loads(line)
                md = r.get("metadata", {})
                for k in list(md):
                    if k in RANDOM or k.endswith("_correlation_id"):
                        del md[k]
                out.append(json.dumps(r, sort_keys=True))
    except (OSError, ValueError):
        return None
    return sorted(out)


def first_diff(runs, kind, ta, tb):
    a, b = Path(runs) / ta, Path(runs) / tb
    if kind == "step_table":
        return first_lines(a / "sim" / "step_table.txt", b / "sim" / "step_table.txt")
    if kind == "summary":
        return first_lines(a / "sim/artifacts/profile_export_aiperf.csv", b / "sim/artifacts/profile_export_aiperf.csv")
    if kind == "records":
        ra, rb = canon_records(a), canon_records(b)
        if ra is None or rb is None:
            return "records unreadable"
        for n, (x, y) in enumerate(zip(ra, rb), 1):
            if x != y:
                return f"sorted record {n}: {x[:160]!r} vs {y[:160]!r}"
        return f"{len(ra)} vs {len(rb)} records"
    fa, fb = sorted((a / "sim").glob("**/steps/*.jsonl")), sorted((b / "sim").glob("**/steps/*.jsonl"))
    if [p.relative_to(a) for p in fa] != [p.relative_to(b) for p in fb]:
        return f"step files differ: {len(fa)} vs {len(fb)}"
    ia, ib = {}, {}
    for x, y in zip(fa, fb):
        with open(x, "rb") as fx, open(y, "rb") as fy:
            for n, (u, v) in enumerate(zip(fx, fy), 1):
                u = ID.sub(lambda m: b"R%d" % ia.setdefault(m[0], len(ia)), u)
                v = ID.sub(lambda m: b"R%d" % ib.setdefault(m[0], len(ib)), v)
                if u != v:
                    return f"{x.relative_to(a)} line {n}: {u.strip()[:160]!r} vs {v.strip()[:160]!r}"
        if x.stat().st_size != y.stat().st_size:
            return f"{x.relative_to(a)}: one file is longer"
    return "no differing step line found"


def compare(runs, pa, pb):
    """None when equal, else 'KIND first difference'."""
    ha, hb = pa.get("hashes") or {}, pb.get("hashes") or {}
    if not ha or not hb:
        return "no hashes in a post"
    for k in KINDS:
        if ha.get(k) != hb.get(k):
            return f"{k} {first_diff(runs, k, pa['tag'], pb['tag']) if runs else 'differs'}"
    return None


def stop_check(runs, tag, need):
    """(state, text) of a STOP_CHECK run's proof: STOP_CHECK, STOP_CHECK_NOT_REACHED or STOP_CHECK_FAIL."""
    d = Path(runs) / tag
    try:
        out = subprocess.run(["grep", "-rhoE", "--binary-files=text",
                              r"compass: KV (notice at done|stop check), stage [0-9]+(: on|, [^:]*: [0-9]+ kept stops checked "
                              r"equal, [0-9]+ projections made)|COMPASS_KV_STOP_CHECK: stage [0-9]+ kept the stop", str(d)],
                             capture_output=True, text=True, timeout=600, check=False).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return "STOP_CHECK_FAIL", f"logs unreadable ({e.__class__.__name__})"
    notice = set(re.findall(r"KV notice at done, stage (\d+): on", out))
    check = set(re.findall(r"KV stop check, stage (\d+): on", out))
    kept = {}
    for s, k, m in re.findall(r"KV stop check, stage (\d+), [^:]*: (\d+) kept stops checked equal, (\d+) projections", out):
        kept[s] = max(kept.get(s, (0, 0)), (int(k), int(m)))
    raised = sorted(set(re.findall(r"COMPASS_KV_STOP_CHECK: stage (\d+) kept the stop", out)))
    per = ", ".join(f"stage {s} {k} kept and checked, {m} projected (kept-to-made {k / max(m, 1):.2f})"
                    for s, (k, m) in sorted(kept.items()))
    text = (f"P stages with notice-at-done on {sorted(notice)}, stop check on in {sorted(check)}; {per or 'no count line'}; "
            f"bar {need} kept a stage; raised in {raised or 'none'}")
    if raised or not notice or not notice <= check:
        return "STOP_CHECK_FAIL", text + ("" if notice else " (no 'KV notice at done' INFO line in the run's files)")
    if any(kept.get(s, (0, 0))[0] < need for s in notice):
        return "STOP_CHECK_NOT_REACHED", text + " (did not reach the keep path / 没走到; not a pass)"
    return "STOP_CHECK", text


def main():
    runs, res, items = sys.argv[1], sys.argv[2], plan(sys.argv[3])
    timed = sys.argv[4] if len(sys.argv) > 4 else None
    done = {}
    for it in items:
        p = post(res, it["tag"])
        if p is not None:
            done[it["tag"]] = p
    by = {}
    for it in items:
        sc = any(e.startswith("COMPASS_KV_STOP_CHECK=") for e in it["env"])
        by.setdefault((it["point"], it["tree"], sc, it["kind"]), []).append(it["tag"])
    fail = {"H": None, "X": None, "SC": None}

    def mark(k, v):
        if v is True or fail[k] is None:
            fail[k] = v if fail[k] is not True else True

    lines = []
    for it in items:
        p = done.get(it["tag"])
        if p is not None and p.get("rc") != [0, 0]:
            lines.append(f"RUN_FAIL {it['point']} {it['tree']} {it['tag']} rc {p.get('rc')}")
    points = sorted({it["point"] for it in items}, key=lambda x: int(x[1:]))
    for pt in points:
        old = [t for t in by.get((pt, "hpsnp0", False, "ident"), []) if t in done]
        new = [t for t in by.get((pt, "hpsnp1", False, "ident"), []) if t in done]
        scs = [t for t in by.get((pt, "hpsnp1", True, "ident"), []) if t in done]
        for name, tags in (("OLD_REPEAT", old), ("NEW_REPEAT", new)):
            if len(tags) >= 2:
                d = compare(runs, done[tags[0]], done[tags[1]])
                lines.append(f"{name}_DIFF {pt} {d}" if d else f"{name} {pt} same ({tags[0]} {tags[1]})")
        if old:
            for t in new + scs:
                d = compare(runs, done[old[0]], done[t])
                lines.append(f"NEW_VS_OLD_DIFF {pt} {t} {d}" if d else f"NEW_VS_OLD {pt} {t} same as {old[0]}")
                mark("H", bool(d) or done[t].get("rc") != [0, 0])
            for tree, key, name in (("hpsnpx", "X", "X_VS_OLD"), ("hpsnpy", None, "Y_VS_OLD"), ("hpsnpw", None, "W_VS_OLD")):
                for t in [t for t in by.get((pt, tree, False, "ident"), []) if t in done]:
                    d = compare(runs, done[old[0]], done[t])
                    lines.append(f"{name}_DIFF {pt} {t} {d}" if d else f"{name} {pt} {t} same as {old[0]}")
                    if key:
                        mark(key, bool(d) or done[t].get("rc") != [0, 0])
        if timed:
            ref = post(timed, f"HP_c{int(pt[1:]):03d}_time")
            for t in (old + new)[:4] if ref else ():
                d = compare(None, ref, done[t])
                lines.append(f"VS_44_DIFF {pt} {t} {d}" if d else f"VS_44 {pt} {t} same as {ref['tag']} (gpu-44, timed)")
    for it in items:
        if any(e.startswith("COMPASS_KV_STOP_CHECK=") for e in it["env"]) and it["tag"] in done:
            state, text = stop_check(runs, it["tag"], MIN_KEPT.get(it["point"], 100))
            if done[it["tag"]].get("rc") != [0, 0]:
                state, text = "STOP_CHECK_FAIL", f"rc {done[it['tag']].get('rc')}; {text}"
            lines.append(f"{state} {it['point']} {it['tag']} {text}")
            mark("SC", state == "STOP_CHECK_FAIL")
            if state == "STOP_CHECK_FAIL":
                mark("H", True)
    # a condition is pending while a run it reads is not done: H the unconditional runs on the old and new trees, X the
    # head-without-#5357 runs, SC the STOP_CHECK runs of kind ident
    left = {
        "H": [it for it in items if it["cond"] == "always" and it["tree"] in ("hpsnp0", "hpsnp1") and it["kind"] == "ident"],
        "X": [it for it in items if it["tree"] == "hpsnpx"],
        "SC": [it for it in items if it["kind"] == "ident" and any(e.startswith("COMPASS_KV_STOP_CHECK=") for e in it["env"])],
    }
    for k, v in fail.items():
        if v is not True and any(it["tag"] not in done for it in left[k]):
            v = None
        fail[k] = "pending" if v is None else ("yes" if v else "no")
    print(f"FIELDS {FIELDS}")
    print("\n".join(lines))
    print(f"COND H_FAIL={fail['H']} X_FAIL={fail['X']} SC_FAIL={fail['SC']}")


if __name__ == "__main__":
    main()
