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
STOP_CHECK_FAIL. Every run's post must carry its tree's sha (TREE_SHAS; a mis-staged tree is refused: WRONG_TREE, verdict INVALID). A
reference is never a run with rc not [0, 0]. VS_44 reads the old snapshot's timed run of the point on gpu-44 by its
sha (HP_cNNN_time or a set-aside HP_cNNN_time.old<stamp>, counted, sha 5d22db8ea6), never by the tag alone.
Prints the fields it compares, each run's tree and sha, one line a finding, a VERDICT line (PASS, FAIL, PENDING,
INCONCLUSIVE where the old tree's two runs differ, INVALID on a wrong tree), then "COND H_FAIL=... X_FAIL=...
SC_FAIL=..." (yes / no / pending, or held: with an OLD_REPEAT_DIFF the drop order blames no commit; SC_FAIL is yes
only on a raise or a missing line)."""

import hashlib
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
OLD_SHA = "5d22db8ea6bd082330631cc6f122c836e87e31f2"


def _tree_shas():
    """trees.tsv (beside this VER's node/): NAME, SHA and a note a line; the old snapshot's first."""
    out = {}
    for line in (Path(__file__).resolve().parent.parent / "trees.tsv").read_text().splitlines():
        w = line.split("\t")
        if line.strip() and not line.startswith("#"):
            out[w[0]] = w[1]
    if out.get("hpsnp0") != OLD_SHA:
        raise SystemExit(f"trees.tsv: hpsnp0 is {out.get('hpsnp0')}, not the old snapshot {OLD_SHA}")
    return out


TREE_SHAS = _tree_shas()
#: Path A's trees (hpsna<N>): each run against the old snapshot's counted timed run of its point on gpu-44 (old_timed), on
#: the engine steps, the client summary and the client records; the step table may differ and is listed apart. Two runs
#: of one point and tree against each other on all four. A c120 run's first segment (c160) is posted as HP_c160_<suffix>
#: and compared as point c160 too.
PATH_A = re.compile(r"^hpsn[a-hjkmnpqrvwz][0-9]$")  # z: hpsnz9, the new table's timing tree (OFFLOAD_PROFILE off)  # j: batch 9's holding-request skip; w: its check tree  # v: a batch's check tree (hpsnv8)  # g, h, p, r: speed-up trees on hpsna7, judged as a  # q: a diagnostic tree (hpsnq7, the head-poll census), judged as a  # c: a check-only tree (hpsnc5); d: batch 5's speed-up trees (hpsnd5, ...)
#: A path-A run under COMPASS_KV_STOP_CHECK=1: the kept notes (#6245's `KeptNote`) a P stage checked equal, at least
#: this many over the run's stages (the projections made beside them are listed).
MIN_NOTES = 100
FIELDS = ("compared, whole: the step table (step_table.txt, sha256 and rows; where they differ under one HP manifest and "
          "row count, hashed again from the run files with line 1's law-store tree name, /tmp/xingjche_spk/4921/in_<tree>/"
          "hppkg/law_store, written TREE, and lines 2 on byte for byte); the engine steps (every steps/*.jsonl, "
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


def old_timed(timed, point):
    """The old snapshot's counted timed run of `point` in `timed` (gpu-44), found by its sha, whatever its tag now."""
    for d in sorted(Path(timed).glob(f"HP_c{int(point[1:]):03d}_time*")):
        for name in ("post.v8.json", "post.json"):
            try:
                p = json.loads((d / name).read_text())
            except (OSError, ValueError):
                continue
            if p.get("sha") == OLD_SHA and (p.get("verdict") or {}).get("counted") and p.get("hashes"):
                return p
            break
    return None


#: The old tree's other outcomes of a point, its untimed reruns in results/ident (ctrix, 12-30 11:30: c140 gave three in
#: three runs, #5375's turn-order race, which #5407 fixes and neither tree has): a path-A run identical to any of them is
#: identical to the old snapshot, the one it matched named.
OLD_OUTCOMES = {"c140": ("HP_c140_id0a", "HP_c140_id0b")}
#: Accepted references besides the old snapshot's own runs (owner, 12-30, on c140's precedent): point -> ((results dir
#: beside TIMED, tag, its sha, the note)...). Identity compares the engine steps, the client summary and the client records
#: only, never the step table, so a reference's trace patch and image id do not enter.
OTHER_REFS = {
    "c256": (("trace", "HP_c256_trc1", "7ac2c640b236bd03a0ce310c59c61f51f4c5c674",
              "HP_c256_trc1: 7ac2c640b2 + trace patch, outcome B of the #5375 relay race (select's idle test lacks #5407's "
              "unread check, the same code as 5d22db8ea6)"),),
}
#: The old trees whose runs a DIFFERENT identity is searched among (`other_match`): the old snapshot and the speed-up head.
OLD_TREES = (OLD_SHA, "7ac2c640b236bd03a0ce310c59c61f51f4c5c674")


def old_refs(timed, point):
    """The old snapshot's references for `point`, in order: its counted gpu-44 run (`old_timed`), then each
    rules.ALT_REFERENCES rerun of the point on the old tree and each of OLD_OUTCOMES' (untimed reruns in results/ident
    beside TIMED, e.g. c140's HP_c140_id0a and HP_c140_id0b), when its post is there with the old sha, rc [0, 0] and
    hashes. A path-A run is identical to the old snapshot when it is identical to one of them."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import rules

    out = [r for r in (old_timed(timed, point),) if r is not None]
    alt = [e[0] for (_, pt), e in rules.ALT_REFERENCES.items() if pt == point and e[1] == OLD_SHA]
    want = [("ident", tag, OLD_SHA) for tag in alt + list(OLD_OUTCOMES.get(point, ()))] + [e[:3] for e in OTHER_REFS.get(point, ())]
    for where, tag, sha in want:
        if tag not in {r.get("tag") for r in out}:
            q = post(Path(timed).parent / where, tag)
            if q is not None and q.get("sha") == sha and q.get("rc") == [0, 0] and q.get("hashes"):
                out.append(q)
    return out


def other_match(timed, point, p, refs):
    """For a DIFFERENT identity: the old trees' other runs of `point` (results/timed, ident and trace beside TIMED, sha
    in OLD_TREES, rc [0, 0]) the run's engine steps, client summary and client records equal, by tag; a report only (the
    standing rule: a DIFFERENT c120, c128 or c160 is first looked for among the old trees' outcomes), never a verdict."""
    hb, seen, out = p.get("hashes") or {}, {r.get("tag") for r in refs}, []
    for where in ("timed", "ident", "trace"):
        for d in sorted((Path(timed).parent / where).glob(f"HP_c{int(point[1:]):03d}_*")):
            q = post(d.parent, d.name)
            if q is None or d.name in seen or q.get("sha") not in OLD_TREES or q.get("rc") != [0, 0]:
                continue
            ha = q.get("hashes") or {}
            if all(ha.get(k) is not None and ha.get(k) == hb.get(k) for k in ("steps", "summary", "records")):
                out.append(f"{where}/{d.name} ({str(q.get('sha'))[:10]})")
    return out


def identity_vs_old(timed, point, p):
    """A path-A run's identity against the old snapshot (`old_refs`): IDENTICAL on the engine steps, the client summary
    and the client records to one reference (the first that matches is named), else DIFFERENT (against the first),
    NO_REFERENCE without one; the step table listed, never a fail."""
    refs, hb = old_refs(timed, point), p.get("hashes") or {}
    if not refs:
        return {"verdict": "NO_REFERENCE", "refs_checked": []}
    first = None
    for ref in refs:
        ha = ref.get("hashes") or {}
        out = {"ref_tag": ref.get("tag"), "ref_sha": ref.get("sha"), "refs_checked": [r.get("tag") for r in refs]}
        for k in ("steps", "summary", "records", "step_table"):
            out[k] = "same" if ha.get(k) is not None and ha.get(k) == hb.get(k) else "differs"
        out["verdict"] = "IDENTICAL" if all(out[k] == "same" for k in ("steps", "summary", "records")) else "DIFFERENT"
        if out["verdict"] == "IDENTICAL":
            note = next((e[3] for e in OTHER_REFS.get(point, ()) if e[1] == ref.get("tag")), None)
            if note:  # an accepted reference that is not the old snapshot's own run: its note named
                out["ref_note"] = note
            return out
        first = first or out
    first["other_match"] = other_match(timed, point, p, refs)  # an old tree's run with this outcome, not a reference
    return first


def first_lines(a, b, law_store=False):
    """The first differing line; with law_store, line 1's law-store tree name written TREE first (LAW_STORE)."""
    try:
        with open(a, errors="replace") as fa, open(b, errors="replace") as fb:
            for n, (x, y) in enumerate(zip(fa, fb), 1):
                if law_store and n == 1:
                    pat = re.compile(LAW_STORE.pattern.decode())
                    x, y = pat.sub(r"\1TREE\2", x), pat.sub(r"\1TREE\2", y)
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


# The step table's first line ("configuration {...}") names the run's law store, /tmp/xingjche_spk/4921/in_<tree>/
# hppkg/law_store: the staged tree's name, not a result. hpsnp1's c1 differed from hpsnp0's there alone (12-30 00:48,
# its other 2,939,437 lines equal). So where two runs' step-table hashes differ, both record one HP manifest
# (hp_manifest_sha256) and one row count, the two files are hashed again from the runs' directories (RUNS) with that
# path's tree name, one of TREE_SHAS's, written "TREE" in the first line alone; every other byte still counts, and
# lines 2 on are hashed apart too. NOTES prints both hashes for each pair it spares.
LAW_STORE = re.compile(rb"(/tmp/xingjche_spk/4921/in_)(?:" + "|".join(TREE_SHAS).encode() + rb")(/hppkg/law_store)")
NOTES = []
_NORM = {}


def step_table_norm(path):
    """(sha256 with the first line's law-store tree name written TREE, sha256 of lines 2 on, lines); None if unreadable
    or the first line is not the configuration line."""
    if path not in _NORM:
        whole, rest, n = hashlib.sha256(), hashlib.sha256(), 0
        try:
            with open(path, "rb") as f:
                first = f.readline()
                if not first.startswith(b"configuration "):
                    return None
                whole.update(LAW_STORE.sub(rb"\1TREE\2", first))
                n = 1
                for n, line in enumerate(f, 2):
                    whole.update(line)
                    rest.update(line)
        except OSError:
            return None
        _NORM[path] = (whole.hexdigest(), rest.hexdigest(), n)
    return _NORM[path]


def compare(runs, pa, pb):
    """None when equal, else 'KIND first difference'."""
    ha, hb = pa.get("hashes") or {}, pb.get("hashes") or {}
    if not ha or not hb:
        return "no hashes in a post"
    for k in KINDS:
        if ha.get(k) != hb.get(k):
            if (k == "step_table" and runs and pa.get("hp_manifest_sha256")
                    and pa.get("hp_manifest_sha256") == pb.get("hp_manifest_sha256")
                    and (ha.get(k) or [None, None])[1] == (hb.get(k) or [None, None])[1]):
                na = step_table_norm(Path(runs) / pa["tag"] / "sim" / "step_table.txt")
                nb = step_table_norm(Path(runs) / pb["tag"] / "sim" / "step_table.txt")
                if na is not None and nb is not None and na != nb:
                    return (f"{k} (line 1's law-store tree name aside) " + first_lines(
                        Path(runs) / pa["tag"] / "sim" / "step_table.txt", Path(runs) / pb["tag"] / "sim" / "step_table.txt", True))
                if na is not None and na == nb:
                    NOTES.append(f"STEP_TABLE_NORMALIZED {pa['tag']} {pb['tag']}: equal once the law store's tree name in "
                                 f"line 1 is written TREE (sha256 {na[0]}); lines 2-{na[2]} equal byte for byte (sha256 "
                                 f"{na[1]}); the raw files differ in that name alone")
                    continue
            return f"{k} {first_diff(runs, k, pa['tag'], pb['tag']) if runs else 'differs'}"
    return None


def dry_check(runs, tag):
    """(state, text) of #6223's per-call proof in a COMPASS_DRY_POLL_CHECK run: DRY_CHECK (an engine's "dry poll check
    ... on" line, a passed poll checked dry, no raise), DRY_CHECK_NOT_REACHED (none checked: not a pass) or
    DRY_CHECK_FAIL (a "found work" raise, no "on" line, or logs unreadable)."""
    try:
        out = subprocess.run(["grep", "-rhoE", "--binary-files=text",
                              r"compass: dry poll check, [^:,]+(: on|, [^:]*: [0-9]+ passed polls checked dry, [0-9]+ claimed"
                              r"(; checked by kind: .{0,300})?)"
                              r"|COMPASS_DRY_POLL_CHECK: [^:]+: the KV poll at [^ ]+", str(Path(runs) / tag)],
                             capture_output=True, text=True, timeout=600, check=False).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return "DRY_CHECK_FAIL", f"logs unreadable ({e.__class__.__name__})"
    on = sorted(set(re.findall(r"dry poll check, ([^:,]+): on", out)))
    best, kinds = {}, {}
    for lp, k, m, tail in re.findall(r"dry poll check, ([^:,]+), [^:]*: (\d+) passed polls checked dry, (\d+) claimed"
                                     r"(?:; checked by kind: ([^\n]*))?", out):
        if (int(k), int(m)) >= best.get(lp, (0, 0)):
            best[lp] = (int(k), int(m))
            kinds[lp] = tail.strip()  # hpsnj7 on: the passed polls checked, by what kind of pass
    raised = sorted(set(re.findall(r"COMPASS_DRY_POLL_CHECK: ([^:]+): the KV poll", out)))
    text = (f"on in {on or 'none'}; " + (", ".join(f"{lp} {k} checked dry of {m} claimed"
                                                    + (f" (by kind: {kinds[lp]})" if kinds.get(lp) else "")
                                                    for lp, (k, m) in sorted(best.items()))
            or "no count line") + f"; raised in {raised or 'none'}")
    if raised or not on:
        return "DRY_CHECK_FAIL", text + ("" if on else " (no 'dry poll check ... on' line)")
    if sum(k for k, _ in best.values()) < 1:
        return "DRY_CHECK_NOT_REACHED", text + " (no passed poll checked: not a pass)"
    return "DRY_CHECK", text


def agg_check(runs, tag):
    """(state, text) of COMPASS_AGG_CHECK's proof (hpsnh7: the KV-aggregation poll answered by the engine where every leaf
    is simulated): AGG_CHECK (a "compass: KV aggregation check" count line, no raise), AGG_CHECK_NOT_REACHED (no count
    line: not a pass) or AGG_CHECK_FAIL (a "COMPASS_AGG_CHECK:" raise, or logs unreadable); the last count lines and the
    "KV aggregation answered by the engine / left to the workers" INFO lines quoted."""
    try:
        out = subprocess.run(["grep", "-rhoE", "--binary-files=text",
                              r"compass: KV aggregation check.{0,200}|COMPASS_AGG_CHECK: .{0,160}"
                              r"|KV aggregation (answered by the engine|left to the workers).{0,160}",
                              str(Path(runs) / tag)], capture_output=True, text=True, timeout=600, check=False).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return "AGG_CHECK_FAIL", f"logs unreadable ({e.__class__.__name__})"
    counts = re.findall(r"compass: KV aggregation check[^\n]{0,200}", out)
    raised = re.findall(r"COMPASS_AGG_CHECK: [^\n]{0,160}", out)
    info = sorted(set(re.findall(r"KV aggregation (?:answered by the engine|left to the workers)[^\n]{0,160}", out)))
    text = ((" | ".join(c[:200] for c in counts[-3:]) or "no count line") + f"; raised {len(raised)}; "
            + (" | ".join(i[:160] for i in info[:4]) or "no answered-by line"))
    if raised:
        return "AGG_CHECK_FAIL", text + f" (first: {raised[0][:160]})"
    if not counts:
        return "AGG_CHECK_NOT_REACHED", text + " (not a pass)"
    return "AGG_CHECK", text


def spans_check(runs, tag):
    """(state, text) of COMPASS_SPANS_CHECK's proof (the spans_average tree, hpsnr7): SPANS_CHECK (a "compass: spans
    check" count line, no raise), SPANS_CHECK_NOT_REACHED (no count line: not a pass) or SPANS_CHECK_FAIL (a
    "COMPASS_SPANS_CHECK:" raise, or logs unreadable); the last count lines quoted."""
    try:
        out = subprocess.run(["grep", "-rhoE", "--binary-files=text", r"compass: spans check.{0,200}|COMPASS_SPANS_CHECK: .{0,160}",
                              str(Path(runs) / tag)], capture_output=True, text=True, timeout=600, check=False).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return "SPANS_CHECK_FAIL", f"logs unreadable ({e.__class__.__name__})"
    counts = re.findall(r"compass: spans check[^\n]{0,200}", out)
    raised = re.findall(r"COMPASS_SPANS_CHECK: [^\n]{0,160}", out)
    text = (" | ".join(c[:200] for c in counts[-3:]) or "no count line") + f"; raised {len(raised)}"
    if raised:
        return "SPANS_CHECK_FAIL", text + f" (first: {raised[0][:160]})"
    if not counts:
        return "SPANS_CHECK_NOT_REACHED", text + " (not a pass)"
    return "SPANS_CHECK", text


def proj_check(runs, tag):
    """(state, text) of batch 5's per-call proof in a COMPASS_KV_PROJ_CHECK run: PROJ_CHECK (a "KV projection check"
    count line, no raise), PROJ_CHECK_NOT_REACHED (no count line: not a pass) or PROJ_CHECK_FAIL (a raise, or logs
    unreadable). The counts are each process's, by shortcut; the largest of each is listed."""
    try:
        out = subprocess.run(["grep", "-rhoE", "--binary-files=text",
                              r"compass: KV projection check, pid [0-9]+, [^:]*: .* checked equal|COMPASS_KV_PROJ_CHECK: .{0,160}",
                              str(Path(runs) / tag)], capture_output=True, text=True, timeout=600, check=False).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return "PROJ_CHECK_FAIL", f"logs unreadable ({e.__class__.__name__})"
    best = {}
    for body in re.findall(r"KV projection check, pid [0-9]+, [^:]*: (.*) checked equal", out):
        for name, n in re.findall(r"([A-Za-z_.]+) (\d+)", body):
            best[name] = max(best.get(name, 0), int(n))
    raised = re.findall(r"COMPASS_KV_PROJ_CHECK: [^\n]{0,160}", out)
    text = (", ".join(f"{k} {v}" for k, v in sorted(best.items())) or "no count line") + f"; raised {len(raised)}"
    if raised:
        return "PROJ_CHECK_FAIL", text + f" (first: {raised[0][:160]})"
    if not best:
        return "PROJ_CHECK_NOT_REACHED", text + " (not a pass)"
    return "PROJ_CHECK", text


def note_check(runs, tag, need):
    """(state, text) of #6245's per-call proof in a STOP_CHECK run: NOTE_CHECK (every kept note told was projected
    again and equal, at least `need` of them over the stages), NOTE_CHECK_NOT_REACHED (fewer: not a pass) or
    NOTE_CHECK_FAIL (a "kept the note" raise, or logs unreadable)."""
    d = Path(runs) / tag
    try:
        out = subprocess.run(["grep", "-rhoE", "--binary-files=text",
                              r"compass: KV note check, stage [0-9]+, [^:]*: [0-9]+ kept notes checked equal, [0-9]+ "
                              r"projections made|COMPASS_KV_STOP_CHECK: stage [0-9]+ kept the note", str(d)],
                             capture_output=True, text=True, timeout=600, check=False).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return "NOTE_CHECK_FAIL", f"logs unreadable ({e.__class__.__name__})"
    kept = {}
    for st, k, m in re.findall(r"KV note check, stage (\d+), [^:]*: (\d+) kept notes checked equal, (\d+) projections", out):
        kept[st] = max(kept.get(st, (0, 0)), (int(k), int(m)))
    raised = sorted(set(re.findall(r"COMPASS_KV_STOP_CHECK: stage (\d+) kept the note", out)))
    total = sum(k for k, _ in kept.values())
    text = (", ".join(f"stage {st} {k} kept notes checked equal, {m} projected" for st, (k, m) in sorted(kept.items()))
            or "no note-check line") + f"; bar {need} over the stages; raised in {raised or 'none'}"
    if raised:
        return "NOTE_CHECK_FAIL", text
    if total < need:
        return "NOTE_CHECK_NOT_REACHED", text + " (the kept-note path was not reached often enough; not a pass)"
    return "NOTE_CHECK", text


def path_a(runs, res, items, done, timed):
    """Path A's lines and its verdict (A_PASS, A_FAIL, A_PENDING)."""
    lines, bad, pending = [], False, False
    its = [it for it in items if PATH_A.match(it["tree"])]
    if not its:
        return lines, None
    runs_of = {}
    for it in its:
        tags = [(it["point"], it["tag"])]
        if it["point"] == "c120":  # its server's first segment, posted as point c160
            tags.append(("c160", f"HP_c160_{it['tag'].rsplit('_', 1)[1]}"))
        for pt, tag in tags:
            p = done.get(tag) or post(res, tag)
            if p is None:
                pending = True
                continue
            sc = any(e.startswith("COMPASS_KV_STOP_CHECK=") for e in it["env"])
            ok = p.get("sha") == TREE_SHAS.get(it["tree"])
            if not ok or p.get("rc") != [0, 0]:
                lines.append(f"A_RUN_FAIL {pt} {tag} tree {it['tree']} sha {str(p.get('sha'))[:10]} rc {p.get('rc')}")
                bad = True
                continue
            if pt != it["point"]:  # c120's first segment: its post carries no hashes; it takes its server run's identity
                lines.append(f"A_SEGMENT {pt} {tag} takes {it['tag']}'s identity (c120's server's first segment)")
                continue
            dry = any(e.startswith("COMPASS_DRY_POLL_CHECK=") for e in it["env"])
            runs_of.setdefault((pt, it["tree"]), []).append((tag, dry))
            ident = identity_vs_old(timed, pt, p) if timed else {"verdict": "NO_REFERENCE"}
            if ident["verdict"] == "NO_REFERENCE":
                lines.append(f"A_VS_44_NA {pt} {tag}: no counted timed run of {pt} on the old snapshot found")
                pending = True
            elif ident["verdict"] == "DIFFERENT":
                d = " ".join(k for k in ("steps", "summary", "records") if ident[k] == "differs")
                lines.append(f"A_VS_44_DIFF {pt} {tag} {d} differs from {', '.join(ident['refs_checked'])}")
                bad = True
            else:
                lines.append(f"A_VS_44 {pt} {tag} steps, summary and records same as {ident['ref_tag']} (old snapshot, "
                             f"sha {ident['ref_sha'][:10]}); step table {ident['step_table']}")
            if sc and pt == it["point"]:
                state, text = stop_check(runs, tag, MIN_KEPT.get(pt, 100))
                lines.append(f"A_{state} {pt} {tag} {text}")
                bad = bad or state == "STOP_CHECK_FAIL"
                state, text = note_check(runs, tag, MIN_NOTES)
                lines.append(f"A_{state} {pt} {tag} {text}")
                bad = bad or state == "NOTE_CHECK_FAIL"
                pending = pending or state == "NOTE_CHECK_NOT_REACHED"
            if pt == it["point"] and any(e.startswith("COMPASS_AGG_CHECK=") for e in it["env"]):
                state, text = agg_check(runs, tag)
                lines.append(f"A_{state} {pt} {tag} {text}")
                bad = bad or state == "AGG_CHECK_FAIL"
                pending = pending or state == "AGG_CHECK_NOT_REACHED"
            if pt == it["point"] and any(e.startswith("COMPASS_SPANS_CHECK=") for e in it["env"]):
                state, text = spans_check(runs, tag)
                lines.append(f"A_{state} {pt} {tag} {text}")
                bad = bad or state == "SPANS_CHECK_FAIL"
                pending = pending or state == "SPANS_CHECK_NOT_REACHED"
            if pt == it["point"] and any(e.startswith("COMPASS_KV_PROJ_CHECK=") for e in it["env"]):
                state, text = proj_check(runs, tag)
                lines.append(f"A_{state} {pt} {tag} {text}")
                bad = bad or state == "PROJ_CHECK_FAIL"
                pending = pending or state == "PROJ_CHECK_NOT_REACHED"
            if pt == it["point"] and any(e.startswith("COMPASS_DRY_POLL_CHECK=") for e in it["env"]):
                state, text = dry_check(runs, tag)
                lines.append(f"A_{state} {pt} {tag} {text}")
                bad = bad or state == "DRY_CHECK_FAIL"
                pending = pending or state == "DRY_CHECK_NOT_REACHED"
    for (pt, tree), tags in sorted(runs_of.items()):
        (t0, dry0) = tags[0]
        for t, dry in tags[1:]:
            pa, pb = done.get(t0) or post(res, t0), done.get(t) or post(res, t)
            if dry or dry0:  # under COMPASS_DRY_POLL_CHECK no poll is passed: its step table differs by design
                strip = lambda q: {**q, "hashes": {k: v for k, v in (q.get("hashes") or {}).items() if k != "step_table"}}
                pa, pb = strip(pa), strip(pb)
            d = compare(runs, pa, pb)
            what = "steps, summary and records" if (dry or dry0) else "all four"
            lines.append(f"A_REPEAT_DIFF {pt} {tree} {t0} {t} {d}" if d else f"A_REPEAT {pt} {tree} {t0} {t} same ({what})")
            bad = bad or bool(d)
    verdict = "A_FAIL" if bad else ("A_PENDING" if pending else "A_PASS")
    return lines, verdict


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

    lines, wrong = [], []
    for it in items:
        p = done.get(it["tag"])
        if p is None:
            continue
        ok = p.get("sha") == TREE_SHAS.get(it["tree"])
        lines.append(f"RUN {it['tag']} tree {it['tree']} sha {str(p.get('sha'))[:10]} rc {p.get('rc')}"
                     f"{'' if ok else ' WRONG_TREE: not ' + TREE_SHAS.get(it['tree'], '?')[:10]}")
        if not ok:
            wrong.append(it["tag"])
        if p.get("rc") != [0, 0]:
            lines.append(f"RUN_FAIL {it['point']} {it['tree']} {it['tag']} rc {p.get('rc')}")
    good = {t: p for t, p in done.items() if p.get("rc") == [0, 0] and t not in wrong}
    points = sorted({it["point"] for it in items}, key=lambda x: int(x[1:]))
    for pt in points:
        old = [t for t in by.get((pt, "hpsnp0", False, "ident"), []) if t in good]  # a reference has rc [0, 0]
        new = [t for t in by.get((pt, "hpsnp1", False, "ident"), []) if t in done and t not in wrong]
        scs = [t for t in by.get((pt, "hpsnp1", True, "ident"), []) if t in done and t not in wrong]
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
                for t in [t for t in by.get((pt, tree, False, "ident"), []) if t in done and t not in wrong]:
                    d = compare(runs, done[old[0]], done[t])
                    lines.append(f"{name}_DIFF {pt} {t} {d}" if d else f"{name} {pt} {t} same as {old[0]}")
                    if key:
                        mark(key, bool(d) or done[t].get("rc") != [0, 0])
        if timed:  # the old tree's runs alone: a new tree's step table names its own law store (NOTES), so it meets
            # gpu-44's run through NEW_VS_OLD (the old tree's run here equal to gpu-44's)
            ref = old_timed(timed, pt)
            for t in old[:2] if ref else ():
                rt = ref["tag"].split(".old")[0]
                if len(rt) != len(t):  # #5693: a run's tag length reaches what is priced; a run of another length compares to none
                    lines.append(f"VS_44_NA {pt} {t} not comparable with {ref['tag']} (tag length {len(t)} vs {len(rt)})")
                    continue
                d = compare(None, ref, done[t])
                lines.append(f"VS_44_DIFF {pt} {t} {d}" if d else
                             f"VS_44 {pt} {t} same as {ref['tag']} (gpu-44, timed, sha {ref['sha'][:10]})")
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
    old_diff = any(x.startswith("OLD_REPEAT_DIFF") for x in lines)
    new_bad = any(x.startswith(("NEW_VS_OLD_DIFF", "NEW_REPEAT_DIFF", "STOP_CHECK_FAIL", "RUN_FAIL")) for x in lines)
    reached = not any(x.startswith("STOP_CHECK_NOT_REACHED") and " c16 " in x for x in lines)
    if wrong:
        verdict = f"INVALID: runs on a mis-staged tree ({' '.join(wrong)})"
    elif old_diff:
        verdict = "INCONCLUSIVE: the old snapshot's two runs differ (旧快照不确定): no commit is blamed, the drop order held"
    elif new_bad:
        verdict = "FAIL: the speed-up head differs from the old snapshot, or its STOP_CHECK failed"
    elif "pending" in (fail["H"], fail["SC"]):
        verdict = "PENDING"
    else:
        verdict = "PASS: c1 and c16 identical to the old snapshot, repeats identical" + (
            "" if reached else "; #5841 not passed: c16 did not reach the keep path (c16 没走到)")
    if old_diff or wrong:
        fail = dict.fromkeys(fail, "held")
    a_lines, a_verdict = path_a(runs, res, items, done, timed)
    lines += a_lines
    lines += sorted(set(NOTES))
    print(f"FIELDS {FIELDS}")
    print("\n".join(lines))
    print(f"VERDICT {verdict}")
    if a_verdict:  # path A's own: its trees against the old snapshot's gpu-44 runs (the line above reads hpsnp0/1 alone)
        print(f"A_VERDICT {a_verdict}")
    print(f"COND H_FAIL={fail['H']} X_FAIL={fail['X']} SC_FAIL={fail['SC']}")


if __name__ == "__main__":
    main()
