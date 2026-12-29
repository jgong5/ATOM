# SPDX-License-Identifier: MIT
"""intake.py PKG [KEY=VALUE...]: check the second landing's package before it is imported (stdlib and bash only;
no ATOM import, so it runs on g27). Prints one line a check and ends with "INTAKE OK" (exit 0) or "INTAKE REFUSED"
(exit 1) after every refusing line; nothing is changed. KEY=VALUE:
  LAUNCHER   the launcher, relative to PKG (default cmds/run_hp_point.sh);
  TOKENS     "P-step D-step P-host D-host" (default PKG/cmds/tokens.txt);
  MANIFEST   the checksum list, relative to PKG (default MANIFEST.sha256);
  DIGEST     the ATOM digest the laws must be keyed to (default: only checked to be one).
Checks, each refusing when it fails:
  1. manifest: every line's sha256 matches, and every file under PKG but the manifests (MANIFEST.*) is listed in it;
  2. layout: the launcher, cmds/points.tsv holding the eight graded points, four tokens, each a law entry of the store
     (law_store/step_linear_law/*-<P-step>, *-<D-step>, law_store/host_laws/*-<P-host>, *-<D-host>);
  3. keys: every entry.json under law_store names one ATOM digest (key.atom_src), DIGEST when given, and one software
     stack; each digest and stack is printed;
  4. words: the launcher, run with PRINT=1 for each point (K2's run_k2_point.sh contract), prints ALL, DEPLOY and
     CLIENT (or CLIENT_<n>, a client segment a line: the second landing's) words; DEPLOY names the four tokens; no word turns ATOM_PD_EARLY_HANDOFF on; every word that names a path
     under the package names one that exists. The COMPASS_* and ATOM_* words each point sets are printed, a column a
     point, for the record.
The real runs' list is not checked here: its rows go to reals.tsv in a commit of their own (rules.py).
"""

import glob
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

POINTS = ("c1", "c16", "c64", "c120", "c128", "c140", "c160", "c256")
pkg = os.path.abspath(sys.argv[1])
kv = dict(a.split("=", 1) for a in sys.argv[2:])
launcher = kv.get("LAUNCHER", "cmds/run_hp_point.sh")
refused = []


def say(ok, what):
    print(f"{'ok  ' if ok else 'REFUSE'} {what}")
    if not ok:
        refused.append(what)


# 1. manifest
man = os.path.join(pkg, kv.get("MANIFEST", "MANIFEST.sha256"))
listed = {}
if os.path.isfile(man):
    for line in Path(man).read_text().splitlines():
        if line.strip():
            h, p = line.rstrip("\n").split(None, 1)
            listed[os.path.normpath(p.lstrip("*"))] = h
bad = []
for p, h in listed.items():
    f = os.path.join(pkg, p)
    if not os.path.isfile(f):
        bad.append(f"{p} missing")
        continue
    d = hashlib.sha256()
    with open(f, "rb") as x:
        for b in iter(lambda: x.read(1 << 20), b""):
            d.update(b)
    if d.hexdigest() != h:
        bad.append(f"{p} sha256 differs")
have = {
    os.path.normpath(os.path.relpath(os.path.join(r, f), pkg))
    for r, _, fs in os.walk(pkg)
    for f in fs
}
unlisted = sorted(x for x in have - set(listed) if not os.path.basename(x).startswith("MANIFEST."))
say(
    os.path.isfile(man),
    f"manifest {os.path.relpath(man, pkg)}: {len(listed)} files listed",
)
say(
    not bad,
    f"manifest checks: {len(listed) - len(bad)} match"
    + (f"; {', '.join(bad[:8])}" if bad else ""),
)
say(
    not unlisted,
    "every file listed"
    + (f"; unlisted: {', '.join(unlisted[:8])}" if unlisted else ""),
)

# 2. layout
lp = os.path.join(pkg, launcher)
say(os.path.isfile(lp), f"launcher {launcher}")
pts = {}
pt = os.path.join(pkg, "cmds", "points.tsv")
if os.path.isfile(pt):
    for line in Path(pt).read_text().splitlines():
        x = line.rstrip("\n").split("\t")
        if x and x[0] in POINTS:
            pts[x[0]] = x
say(
    set(pts) == set(POINTS),
    f"cmds/points.tsv: points {' '.join(p for p in POINTS if p in pts)}"
    + (
        f"; missing {' '.join(p for p in POINTS if p not in pts)}"
        if set(pts) != set(POINTS)
        else ""
    ),
)
tok = kv.get("TOKENS")
if tok is None and os.path.isfile(os.path.join(pkg, "cmds", "tokens.txt")):
    tok = Path(pkg, "cmds", "tokens.txt").read_text()
tokens = (tok or "").split()
say(
    len(tokens) == 4,
    f"four tokens: {' '.join(tokens) or 'none (cmds/tokens.txt or TOKENS=)'}",
)
for kind, t in zip(
    ("step_linear_law", "step_linear_law", "host_laws", "host_laws"), tokens
):
    hits = glob.glob(os.path.join(pkg, "law_store", kind, f"*-{t}", "entry.json"))
    say(len(hits) == 1, f"token {t}: law_store/{kind}/*-{t} ({len(hits)} entries)")

# 3. keys
src, stacks = {}, {}
for e in sorted(glob.glob(os.path.join(pkg, "law_store", "*", "*", "entry.json"))):
    k = json.loads(Path(e).read_text()).get("key", {})
    rel = os.path.relpath(e, pkg)
    if "atom_src" in k:
        src.setdefault(k["atom_src"], []).append(rel)
    if "software_stack" in k:
        stacks.setdefault(k["software_stack"], []).append(rel)
for d, es in src.items():
    print(f"     ATOM digest {d}: {len(es)} entries")
for s, es in stacks.items():
    print(f"     software stack {s!r}: {len(es)} entries")
say(len(src) == 1, f"one ATOM digest across the store's entries ({len(src)})")
if "DIGEST" in kv:
    say(set(src) == {kv["DIGEST"]}, f"the store is keyed to {kv['DIGEST']}")
say(len(stacks) <= 1, f"one software stack ({len(stacks)})")

# 3b. the prefill step law prices a step's further requests (#6255: the more_rows and many_rows columns)
def has_keys(x, names):
    found = set()
    stack = [x]
    while stack:
        y = stack.pop()
        if isinstance(y, dict):
            found |= names & set(y)
            stack += list(y.values())
        elif isinstance(y, list):
            stack += y
    return found


if tokens:
    ps = glob.glob(os.path.join(pkg, "law_store", "step_linear_law", f"*-{tokens[0]}", "params*.json"))
    cols = set().union(*(has_keys(json.loads(Path(f).read_text()), {"more_rows", "many_rows"}) for f in ps)) if ps else set()
    say(cols == {"more_rows", "many_rows"}, f"the P step law {tokens[0]} carries more_rows and many_rows ({', '.join(sorted(cols)) or 'neither'})")

# 4. words
# The second landing's words each point must carry (the PR's input list): the side-law switches, both seeds (the
# send order's in every process, the launch scatter's in P, aiperf's on each client segment), its client order and
# turn weight, and the first-compile words.
REQUIRED = {
    "ALL": ("COMPASS_KV_STAGE_BYTES", "COMPASS_KV_WRITE_TASKS", "COMPASS_HARNESS_AIPERF_START",
            "COMPASS_HARNESS_SEND_ORDER_SEED"),
    "P": ("COMPASS_HOST_LAUNCH_RUN", "COMPASS_KV_SEND_CARD", "COMPASS_HOST_REST", "COMPASS_HTTP_TURN_SIZE_WEIGHT",
          "COMPASS_HOST_LAUNCH_SEED", "COMPASS_FIRST_LAUNCH_KEY", "COMPASS_FIRST_COMPILE_SEED"),
}
words = {}
if os.path.isfile(lp) and len(tokens) == 4:
    for p in POINTS:
        env = dict(
            os.environ,
            PRINT="1",
            PKG=pkg,
            T="/intake/ATOM",
            MODEL="/intake/model",
            TRACES="/intake/traces.jsonl",
            STORE=os.path.join(pkg, "law_store"),
            LAWS=" ".join(tokens),
        )
        r = subprocess.run(
            ["bash", lp, p, "/intake/out", "1"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        w = {}
        for line in r.stdout.splitlines():
            key, _, val = line.partition(" ")
            w.setdefault(key, []).append(val)
        words[p] = w
        ok = r.returncode == 0 and w.get("ALL") and w.get("DEPLOY") and any(k == "CLIENT" or k.startswith("CLIENT_") for k in w)
        say(
            ok,
            f"{p}: the launcher prints ALL, DEPLOY and CLIENT (rc {r.returncode}{', ' + r.stderr.strip()[:200] if r.stderr.strip() else ''})",
        )
        if not ok:
            continue
        dep = w["DEPLOY"]
        named = [
            dep[i + 1]
            for i, x in enumerate(dep[:-1])
            if x in ("--step-linear", "--host-laws")
        ]
        say(sorted(named) == sorted(tokens), f"{p}: DEPLOY's laws {' '.join(named)}")
        have_all = {x.split("=", 1)[0] for x in w.get("ALL", [])}
        have_p = have_all | {x.split("=", 1)[0] for x in w.get("P_ENV", [])}
        miss = [k for k in REQUIRED["ALL"] if k not in have_all] + [k for k in REQUIRED["P"] if k not in have_p]
        say(not miss, f"{p}: every required word" + (f"; missing {', '.join(miss)}" if miss else ""))
        segs = [v for k, vals in w.items() if k.startswith("CLIENT_") and k != "CLIENT_ENV" for v in vals]
        seeded = all("--random-seed" in v for v in segs) if segs else any("--random-seed" in v for v in w.get("CLIENT_ENV", []))
        say(seeded, f"{p}: aiperf's seed on every client segment ({len(segs) or 1})")
        on = [
            x
            for k in ("ALL", "P_ENV", "D_ENV")
            for x in w.get(k, [])
            if x.split("=")[0] == "ATOM_PD_EARLY_HANDOFF"
            and x.split("=", 1)[1] not in ("0", "false", "off")
        ]
        say(not on, f"{p}: early handoff not turned on" + (f" ({on})" if on else ""))
        paths = {
            v
            for vals in w.values()
            for x in vals
            for v in [x.split("=", 1)[-1]]
            if v.startswith(pkg + "/")
        }
        gone = sorted(v for v in paths if not os.path.exists(v))
        say(
            not gone,
            f"{p}: {len(paths)} package paths named, all exist"
            + (f"; missing {', '.join(gone[:5])}" if gone else ""),
        )
    keys = sorted(
        {
            x.split("=", 1)[0]
            for w in words.values()
            for k in ("ALL", "P_ENV", "D_ENV", "CLIENT_ENV")
            for x in w.get(k, [])
            if x.startswith(("COMPASS_", "ATOM_", "AITER_"))
        }
    )
    if keys:
        print("     switch words by point (" + " ".join(POINTS) + "):")
        for k in keys:
            vals = []
            for p in POINTS:
                v = [
                    x.split("=", 1)[1]
                    for kk in ("ALL", "P_ENV", "D_ENV", "CLIENT_ENV")
                    for x in words.get(p, {}).get(kk, [])
                    if x.split("=", 1)[0] == k
                ]
                vals.append(",".join(sorted(set(v))) or "-")
            print(f"     {k}: {' | '.join(vals)}")
print("INTAKE OK" if not refused else f"INTAKE REFUSED: {len(refused)} checks")
sys.exit(1 if refused else 0)
