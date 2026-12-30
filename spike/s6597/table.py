# SPDX-License-Identifier: MIT
"""table.py: jgong5/ATOM#6597's eight-point table and its critical-path shares, under rules.py (stdlib only).

table.py [--sha SHA] [--package M] RES...  the table (only that tree's and package's runs; without them, runs of two
                                     trees or two packages refuse): per point, the counted timed run (RES/<TAG>/post.json, kind timed),
                                     real over simulated by client wall and by window, K2's figures beside, the flags;
                                     then one line a run, and the points below 1.
table.py --shares RES...             per point below 1, its traced run's (kind trace) crit.json: the window's critical
                                     path cut into role x segment cells, each lp_work cell into its on-path buckets,
                                     the rules.TOP_SHARES largest with the task each maps to.
table.py --trace-plan TREE RES...    a plan line (lane.sh) for one traced run of each point below 1, on TREE.
Reals from reals.tsv and K2's figures from k2.tsv, beside this script (REALS, K2 override them). Every row names the
tree its run measured: a snapshot run's figures say "snapshot". Once results/timed also holds the re-time's runs
(HP_cNNN_spd1 ...), a table without --sha refuses ("runs of 2 trees"), never picks one silently: the old snapshot's
table is --sha 5d22db8ea6bd082330631cc6f122c836e87e31f2, the speed-up head's --sha 7ac2c640b236bd03a0ce310c59c61f51f4c5c674.
"""

import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # no __pycache__ beside the scripts (a VER copy is checked by its MD5SUMS) or in a tree
sys.path.insert(0, str(HERE))
import rules

POINTS = ("c1", "c16", "c64", "c120", "c128", "c140", "c160", "c256")
SEGS = ("lp_work", "msg_wait", "transport", "ca_queue", "ca_serve")


def tsv(path, many=False):
    """{first column: the rest}, or with many {first column: [the rest of each of its rows]}."""
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                x = line.rstrip("\n").split("\t")
                if many:
                    out.setdefault(x[0], []).append(x[1:])
                else:
                    out[x[0]] = x[1:]
    return out


def real_of(rows):
    """A point's real figures over its graded recordings (reals.tsv rows: recording, client minutes, window s):
    (client wall s, window s or None while a recording's window is missing, "rec1,rec2")."""
    if not rows:
        return None, None, None
    wall = sum(float(r[1]) for r in rows) / len(rows) * 60
    ws = [r[2] for r in rows]
    win = sum(map(float, ws)) / len(ws) if all(w not in ("", "-") for w in ws) else None
    return wall, win, ",".join(r[0] for r in rows)


# the re-time's tags too: HP_cNNN_spd1 (the speed-up head), spdw / spdx / spdy (its reverts), HP_cNNN_trc1 its traces
TAG = re.compile(r"^HP_c\d{3}_(time|warm|trac|smk0|smkT|spd[1wxy]|trc1)$")
SHA = None  # --sha: the tree whose runs are read; every other tree's are left out
PKG = None  # --package: the package (manifest sha256) whose runs are read


def runs(dirs, kind, void=False):
    """{point: [post.json, ...]} of the runs of `kind` on the tree SHA names, in the order their tags sort: only
    directories named as a tag (a result set aside as TAG.old<stamp> is not one); with void, those in RES/void too."""
    by = {}
    for d in dirs:
        # a run's re-judged post (node/rejudge.sh: post.v8.json, beside the original) is read in its place
        ps = sorted(best(x) for x in Path(d).iterdir() if x.is_dir() and TAG.match(x.name) and best(x).is_file())
        if void:
            ps += sorted(Path(d).glob("void/*/post.json"))
        for p in ps:
            r = json.loads(p.read_text())
            if r.get("kind") == kind and (SHA is None or r.get("sha") == SHA) and (
                PKG is None or r.get("hp_manifest_sha256") == PKG
            ):
                r["_dir"] = str(p.parent)
                by.setdefault(r.get("point"), []).append(r)
    return by


def best(run_dir):
    """The post.json a run is read by: its re-judged post.v8.json when there is one."""
    v8 = Path(run_dir) / "post.v8.json"
    return v8 if v8.is_file() else Path(run_dir) / "post.json"


def check_one_tree(dirs):
    """Without --sha, every timed run read must be of one tree."""
    rs = [r for x in runs(dirs, "timed").values() for r in x]
    shas, pkgs = {r.get("sha") for r in rs}, {r.get("hp_manifest_sha256") for r in rs}
    if SHA is None and len(shas) > 1:
        sys.exit(f"runs of {len(shas)} trees ({', '.join(sorted(str(x)[:10] for x in shas))}): name one with --sha")
    if PKG is None and len(pkgs) > 1:
        sys.exit(f"runs of {len(pkgs)} packages ({', '.join(sorted(str(x)[:10] for x in pkgs))}): name one with --package")


def chosen(rs):
    """The point's counted run: the last counted one (a void or cold run's rerun comes after it); None, refused, when
    its counted runs mix P's OFFLOAD_PROFILE on and off (mixed())."""
    c = [r for r in rs if r["verdict"]["counted"]]
    return c[-1] if c and not mixed(rs) else None


def mixed(rs):
    """The OFFLOAD_PROFILE states (rules.offload_profile) of a point's counted runs when more than one: a cell that
    mixes walls with it on and off is refused; [] otherwise."""
    states = sorted({str(rules.offload_profile(r)) for r in rs if r["verdict"]["counted"]})
    return states if len(states) > 1 else []


def rows(dirs):
    reals = tsv(os.environ.get("REALS", HERE / "reals.tsv"), many=True)
    k2 = tsv(os.environ.get("K2", HERE / "k2.tsv"))
    check_one_tree(dirs)
    by, tried = runs(dirs, "timed"), runs(dirs, "timed", void=True)
    out = []
    for p in POINTS:
        r = chosen(by.get(p, []))
        rw, rwin, recs = real_of(reals.get(p))
        real = [recs, f"{rw / 60:.2f}", "-" if rwin is None else f"{rwin:.1f}"] if recs else None
        sw, swin = (r or {}).get("client_wall_s"), (r or {}).get("window_s")
        a, b = rules.ratio(rw, sw), rules.ratio(rwin, swin)
        below, near = rules.below_one(a, b)
        out.append(
            {
                "point": p,
                "run": r,
                "tried": tried.get(p, []),
                "real": real,
                "k2": k2.get(p),
                "by_wall": a,
                "by_window": b,
                "below": below,
                "near": near,
                "mixed": mixed(by.get(p, [])),
            }
        )
    return out


def cell(v, fmt="{}"):
    return "-" if v is None else fmt.format(v)


def identical(dirs, r, point):
    """A speed-up tree's run (rules.SPEEDUP_SHAS): its point's state in RES/retime_cmp_*.json of its sha (node/
    retime_cmp.py's), "none" without one; None for any other tree's run."""
    if not r or r.get("sha") not in rules.SPEEDUP_SHAS:
        return None
    for d in dirs:
        for f in sorted(Path(d).glob("retime_cmp_*.json")):
            try:
                j = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if j.get("sha") == r["sha"]:
                st = (r.get("hashes") or {}).get("step_table") or [None]
                seg = "c120" if r.get("segment_of") else point  # c160 is judged with c120's server run
                if point != "c160" and (j.get("step_tables") or {}).get(seg) != st[0]:
                    return "judged on another run of the point"
                return j.get("points", {}).get(point, "none")
    return "none"


def alt_reference(dirs, r, point):
    """rules.ALT_REFERENCES' named rerun for this run of `point`: (True, note) when its post (RES/<tag>/post.json in
    `dirs`) is the named rerun (tree sha, rc 0/0, causality OK, step-table sha256), the run's step table is the named
    one with as many rows, and their engine steps, client summary and client records hashes are equal; (False, why)
    when it is named and not matched; None when none is named."""
    e = rules.ALT_REFERENCES.get((r.get("sha"), point)) if r else None
    if not e:
        return None
    tag, sha, ref_st, run_st, note = e
    p = next((Path(d) / tag / "post.json" for d in dirs if (Path(d) / tag / "post.json").is_file()), None)
    if p is None:
        return False, f"its named reference {tag} not found"
    ref = json.loads(p.read_text())
    a, b = ref.get("hashes") or {}, r.get("hashes") or {}
    sa, sb = a.get("step_table") or [None, None], b.get("step_table") or [None, None]
    ok = (ref.get("sha") == sha and ref.get("rc") == [0, 0] and ref.get("causality_ok") and sa[0] == ref_st
          and sb[0] == run_st and sa[1] == sb[1] and all(a.get(k) == b.get(k) for k in ("steps", "summary", "records")))
    return (True, note) if ok else (False, f"its named reference {tag} does not match")


def excepted(r, point, same):
    """rules.IDENTITY_EXCEPTIONS' reason for this run of `point` in retime_cmp state `same`, or None: the named
    state of the named run (its step table's sha256) only."""
    e = rules.IDENTITY_EXCEPTIONS.get((r.get("sha"), point)) if r else None
    st = ((r or {}).get("hashes") or {}).get("step_table") or [None]
    return e[2] if e and same == e[0] and st[0] == e[1] else None


def table(dirs):
    out = rows(dirs)
    unsettled, noted, alts = [], [], []
    labels = sorted({x["run"]["label"] for x in out if x["run"]})
    print(
        f"Trees: {', '.join(labels) or 'no counted run'}"
        + (
            "; every figure of a snapshot run is labelled snapshot"
            if "snapshot" in labels
            else ""
        )
    )
    states = {x["point"]: rules.offload_profile(x["run"]) for x in out if x["run"]}
    kinds = sorted(set(map(str, states.values())))
    print(
        f"OFFLOAD_PROFILE in P: {kinds[0] + ' in every counted run' if len(kinds) == 1 else 'by row (flags)' if kinds else '-'}"
        f"; the real recordings ran with it {rules.OFFLOAD_PROFILE_REALS}"
    )
    print(
        "| point | tree | real client wall, min (recordings) | simulated client wall, min | real / simulated, client wall "
        "| real window, s | simulated window, s | real / simulated, window | K2: client wall / window | flags |"
    )
    print("|" + "---|" * 10)
    for x in out:
        r, real, k2 = x["run"], x["real"], x["k2"]
        flags = []
        if r:
            flags += r["verdict"]["provisional"]
        if x["below"]:
            flags.append(
                "below 1" + (f" (within {rules.NEAR_ONE:.0%})" if x["near"] else "")
            )
        if x["mixed"]:
            flags.append(f"refused: its counted runs mix OFFLOAD_PROFILE {' and '.join(x['mixed'])}")
        elif not r:
            flags.append(f"no counted run ({len(x['tried'])} tried)")
        elif r.get("segment_of"):
            flags.append(f"the first segment of {r['segment_of']}'s server")
        if r and len(kinds) > 1:
            flags.append(f"OFFLOAD_PROFILE {rules.offload_profile(r)}")
        same = identical(dirs, r, x["point"])
        alt = alt_reference(dirs, r, x["point"]) if same not in (None, "SAME") else None
        if alt and alt[0]:
            flags.append(f"byte-identical to {rules.ALT_REFERENCES[r['sha'], x['point']][0]}: {alt[1]}")
            alts.append(f"{x['point']} against {rules.ALT_REFERENCES[r['sha'], x['point']][0]}")
            same = "SAME"
        elif alt:
            flags.append(alt[1])
        why = excepted(r, x["point"], same)
        if same not in (None, "SAME") and why:
            flags.append(f"not byte-identical to the snapshot (retime_cmp: {same}), by named exception: {why}")
            noted.append(f"{x['point']} {same}")
        elif same not in (None, "SAME"):
            flags.append(f"not shown identical to the snapshot (retime_cmp: {same})")
            unsettled.append(f"{x['point']} {same}")
        sw, swin = (r or {}).get("client_wall_s"), (r or {}).get("window_s")
        print(
            f"| {x['point']} | {r['label'] if r else '-'} | {f'{real[1]} ({real[0]})' if real else '-'} "
            f"| {cell(sw and sw / 60, '{:.1f}')} | {cell(x['by_wall'], '{:.2f}')} | {real[2] if real else '-'} "
            f"| {cell(swin, '{:.0f}')} | {cell(x['by_window'], '{:.2f}')} "
            f"| {f'{k2[0]} / {k2[1]} ({k2[2]})' if k2 else '-'} | {'; '.join(flags) or '-'} |"
        )
    print()
    for x in out:
        for r in x["tried"]:
            v = r["verdict"]
            state = (
                "counted" if v["counted"] else ("void" if v["void"] else "not counted")
            )
            print(
                f"{r['tag']} {r['label']} {r['sha'][:10] if r.get('sha') else '-'} {r.get('host')} cpus={r.get('cpus')} "
                f"try={r.get('try')} {state} wall={r.get('client_wall_s')} window={r.get('window_s')} "
                f"rc={r.get('rc')} causality={'OK' if r.get('causality_ok') else 'FAIL'} aiperf={r.get('aiperf_version')} "
                f"requests={r.get('requests')} store+={r.get('store_growth')} socket_outside={r.get('socket_foreign_mean')}/"
                f"{r.get('socket_foreign_max')} other_lane={r.get('other_lane_mean')} foreign={r.get('foreign_mean')} "
                f"MHz={r.get('lane_mhz')} run_delay={r.get('run_delay_per_wall')} image={str(r.get('image_id'))[:12]} package={str(r.get('hp_manifest_sha256'))[:12]}"
                f" offload_profile={rules.offload_profile(r)}"
                + (f" void: {'; '.join(v['void_why'])}" if v["void"] else "")
                + (f" bad: {'; '.join(v['bad'])}" if v["bad"] else "")
            )
    below = [x["point"] for x in out if x["below"]]
    print(f"\nbelow 1: {' '.join(below) or 'none'}")
    refused = [x["point"] for x in out if x["mixed"]]
    if refused:
        print(f"REFUSED: counted runs with OFFLOAD_PROFILE on and off in one cell: {', '.join(refused)}")
    if noted:
        print(f"NOTE: published by named exception (rules.IDENTITY_EXCEPTIONS): {', '.join(noted)}")
    if alts:
        print(f"NOTE: identical to a named alternate reference (rules.ALT_REFERENCES): {', '.join(alts)}")
    if unsettled:
        print(f"WARNING: speed-up runs not shown identical to the old snapshot (node/retime_cmp.py --rows, settle44.sh): "
              f"{', '.join(unsettled)}; not to be published until each is SAME")
    return out


def leaves(crit):
    """The window's critical path as (role, segment, bucket, seconds) leaves: each role x segment cell, and each
    lp_work cell cut into its on-path buckets (the clock owner's samples, crit.py's stacks of both phases) where they
    were sampled; seconds the buckets leave unsampled stay as the cell's rest."""
    path, stacks = crit["path"]["window"], crit.get("stacks", {})
    out = []
    for role, v in path.items():
        for s in SEGS:
            sec = v.get(s, 0.0)
            if sec <= 0:
                continue
            if s != "lp_work":
                out.append((role, s, None, sec))
                continue
            b = {}
            for ph in ("warmup", "profiling"):
                for k, x in (
                    stacks.get(f"{role}|{ph}", {}).get("buckets_s") or {}
                ).items():
                    b[k] = b.get(k, 0.0) + x
            tot = sum(b.values())
            if tot <= 0:
                out.append((role, s, None, sec))
                continue
            for (
                k,
                x,
            ) in (
                b.items()
            ):  # scaled to the cell: the stacks cover the on-path LP work the path counts
                out.append((role, s, k, sec * x / tot))
    return out


def shares(dirs):
    out = rows(dirs)
    traced = runs(dirs, "trace")
    for x in out:
        if not x["below"]:
            continue
        ok = [t for t in traced.get(x["point"], []) if t.get("rc") == [0, 0] and t.get("causality_ok")]
        r = ok[-1] if ok else None
        crit = Path(r["_dir"]) / "crit.json" if r else None
        if not (crit and crit.is_file()):
            print(f"\n{x['point']}: below 1, no valid traced run (rc 0/0, causality OK, crit.json) yet")
            continue
        c = json.loads(crit.read_text())
        wall = c["wall"]["window"]
        lv = sorted(leaves(c), key=lambda y: -y[3])
        ident = ""
        if x["run"] and r.get("hashes") and x["run"].get("hashes"):
            same = [
                k
                for k in ("steps", "summary", "records")
                if r["hashes"].get(k) == x["run"]["hashes"].get(k)
            ]
            ident = f"; the traced run equals the timed one in {', '.join(same) or 'none'} of engine steps, client summary, records"
        print(
            f"\n{x['point']} ({r['label']}, traced run {r['tag']}): the window's critical path, {wall:.1f} wall s{ident}"
        )
        # the snapshot's layout, the speed-up head's too: the trace does not time WrappedSocket.settle
        if str(r.get("label")).startswith("snapshot"):
            print(f"({r['label']}: its trace has no settle timing, so msg_wait stays inside lp_work; P-stage waits #6212 addresses can sit in lp_work buckets)")
        print("| share | seconds | role | segment | bucket | task |")
        print("|---|---|---|---|---|---|")
        for role, s, b, sec in lv[: rules.TOP_SHARES]:
            t = rules.task_of(role, s, b)
            print(
                f"| {sec / wall:.1%} | {sec:.1f} | {role} | {s} | {b or '-'} | "
                f"{t + ': ' + rules.TASK_NOTES[t] if t else 'none of #6216, #6212, #5814'} |"
            )
        print(
            f"(the {rules.TOP_SHARES} largest of {len(lv)} cells: {sum(y[3] for y in lv[: rules.TOP_SHARES]) / wall:.1%} of the window)"
        )


def trace_plan(tree, dirs):
    est = tsv(HERE / "est.tsv")
    for x in rows(dirs):
        if x["below"]:
            p = x["point"]
            m = int(est[p][1 if tree.startswith("hpsnp") else 0])  # minutes, untraced
            print(f"trace {p} {tree} {tag(p, 'trac')} {int(m * 1.5 * 60 + 3600)}")


def tag(point, kind):
    """Run tags of one length: HP_c016_time, HP_c016_warm, HP_c016_trac (#5693)."""
    return f"HP_c{int(point.lstrip('c')):03d}_{kind}"


if __name__ == "__main__":
    a = sys.argv[1:]
    for opt in ("--sha", "--package"):
        if opt in a:
            i = a.index(opt)
            if opt == "--sha":
                SHA = a[i + 1]
            else:
                PKG = a[i + 1]
            del a[i : i + 2]
    if a and a[0] == "--shares":
        shares(a[1:])
    elif a and a[0] == "--trace-plan":
        trace_plan(a[1], a[2:])
    else:
        table(a)
