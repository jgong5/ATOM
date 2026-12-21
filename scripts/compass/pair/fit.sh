#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# fit.sh OUT CONFIG [TREE]: a side pair's four laws, each side's step linear law
# and host law, fitted into the store from the pair's records by the `compass
# fit` commands CONFIG's `fits` gives (README.md).
#   OUT     holds the records: OUT/<record>/real/ the `deploy.sh record`
#           directory, its prefill/ and decode/; OUT/<record>/<point>/ each
#           point's client run; OUT/<record>/jit_<point>.txt each point's JIT
#           gate, and a point whose gate names a file is left out of every fit,
#           a record all of whose client and ladder runs are left out with it
#   CONFIG  the pair's config, whose `fits` this reads, and its `records`'
#           `traced`: each record whose prefill side ran `compass record
#           --trace`, which only the prefill step fit reads
#   TREE    the tree `compass fit` runs from (default the tree this script
#           lives in), refused unless its ATOM digest is the one every record
#           the fits read ran at (its run.json's host_key.atom)
#   MODEL   the checkpoint the records served (required)
#   STORE   the store the laws are published into (default OUT/store)
# A step fit opens with --cold-peer-rows unless its records' engine configs
# (<side>/steps/dp0.engine.json, as `compass fit steps` reads them) state one
# data-parallel rank, where the fit refuses it.
# Each fit runs under its config `env` and COMPASS_ACCEPT_JIT_BUILDS=1, every
# other COMPASS_ variable unset. Out: OUT/fit/<side>/<kind>/{argv.txt,env.txt,
# log,DONE,out/}; DONE is "rc=<rc> <s> s token=<the published entry's token>".
# A rerun keeps each fit whose DONE holds rc=0, as the store refuses a second
# publish at one key, and takes the others again. Refuses a kept fit that ran
# another command or environment, a missing record or client run, a config
# key it does not read and a traced record another fit names before any fit
# runs, and stops at the first fit that fails.
set -u
USAGE="usage: fit.sh OUT CONFIG [TREE]"
O=${1:?$USAGE}; CONFIG=${2:?$USAGE}
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$(cd "${3:-$HERE/../../..}" && pwd) || exit 1
: "${MODEL:?MODEL: the checkpoint the records served}"
O=$(realpath -m "$O"); STORE=$(realpath -m "${STORE:-$O/store}"); MODEL=$(realpath -m "$MODEL")
digest=$(cd "$TREE" && python3 "$HERE/digest.py" atom compass/engines/atom/run/__init__.py) ||
    { echo "refused: no ATOM digest for $TREE" >&2; exit 1; }
fits=$(python3 - "$CONFIG" "$O" "$MODEL" "$STORE" "$TREE" "$digest" <<'EOF'
import functools
import json
import re
import shutil
import sys
from pathlib import Path

config, out, model, store, tree, digest = sys.argv[1:]
out = Path(out)
RUNS = {  # a fit's runs, by config key, and the flag each takes
    "steps": {
        "client_runs": "--client-run",
        "ladder_runs": "--ladder-run",
        "contention_runs": "--contention-run",
    },
    "host": {"client_runs": "--client-run", "burst_runs": "--intake-burst-run"},
}
OTHER = {"steps": {"env", "flags"}, "host": {"env", "stated_hops"}}
SWITCH = re.compile(r"COMPASS_[A-Z0-9_]+")


def refuse(why):
    sys.exit(f"refused: {why}")


@functools.cache
def gated(record, point):
    gate = out / record / f"jit_{point}.txt"
    if not (gate.is_file() and gate.stat().st_size):
        return False
    n = len(gate.read_text().splitlines())
    print(f"left out: {record}/{point}, whose JIT gate names {n} files", file=sys.stderr)
    return True


def runs(name, fit, side, kind, records):
    """The words of each run the fit names, in the config's order."""
    words = []
    for key, flag in RUNS[kind].items():
        for record, points in fit.get(key, {}).items():
            rec = out / record / "real" / side
            records.add(rec)
            for point in points:
                if gated(record, point):
                    continue
                export = out / record / point / "artifacts" / "client_run.json"
                if not export.is_file():
                    refuse(f"{name} reads {export}, which does not exist")
                words += [flag, str(rec), str(export)]
                if key == "ladder_runs":
                    words.append(",".join(map(str, points[point])))
    return words


def one_rank(inputs):
    """Whether every record of `inputs` states one data-parallel rank in its
    engine config, where `compass fit steps` refuses --cold-peer-rows."""
    engines = [Path(rec, "steps", "dp0.engine.json") for rec in inputs]
    widths = {json.loads(e.read_text())["data_parallel_size"] for e in engines if e.is_file()}
    return widths == {1}


held = json.loads(Path(config).read_text())
fits, traced = held["fits"], set(held["records"].get("traced", []))
if stray := traced - set(held["records"]["points"]):
    refuse(f"{config}'s records.traced names {sorted(stray)}, which its records lack")
both = {side: {"steps", "host"} for side in ("prefill", "decode")}
if {side: set(kinds) for side, kinds in fits.items()} != both:
    refuse(f"{config}'s fits are not prefill's and decode's steps and host")
plans, records = {}, set()
for side, kinds in fits.items():
    for kind, fit in kinds.items():
        name = f"{side}/{kind}"
        if stray := set(fit) - set(RUNS[kind]) - OTHER[kind]:
            refuse(f"{config}'s {name} fit holds {sorted(stray)}, which no {kind} fit reads")
        env = {"COMPASS_ACCEPT_JIT_BUILDS": "1", **fit.get("env", {})}
        if bad := [k for k, v in env.items() if not (SWITCH.fullmatch(k) and isinstance(v, str) and "\n" not in v)]:
            refuse(f"{config}'s {name} fit sets {bad}, which are not COMPASS_ switches")
        named = {record for key in RUNS[kind] for record in fit.get(key, {})}
        if name != "prefill/steps" and (wrong := sorted(named & traced)):
            refuse(f"{config}'s {name} fit reads traced records {wrong}, which only the prefill step fit reads")
        inputs = [  # a server the gates leave no client or ladder run of is not one
            str(out / record / "real" / side)
            for record, points in fit["client_runs"].items()
            if not all(gated(record, p) for p in [*points, *fit.get("ladder_runs", {}).get(record, ())])
        ]
        argv = runs(name, fit, side, kind, records)
        if kind == "steps":
            head = ["--backend", "step-linear", "--form", "history", "--model", model]
            head += [] if one_rank(inputs) else ["--cold-peer-rows"]
            argv = head + inputs + argv + fit.get("flags", [])
        else:
            argv = inputs + argv
            for hop, seconds in fit.get("stated_hops", {}).items():
                argv += ["--stated-hop", f"{hop}={seconds}"]
        argv = ["fit", kind, *argv, "--store", store, "--out", str(out / "fit" / name / "out")]
        plans[name] = {
            "argv.txt": "".join(f"{w}\n" for w in argv),
            "env.txt": "".join(f"{k}={v}\n" for k, v in sorted(env.items())),
        }
for rec in sorted(records):
    run = rec / "run.json"
    if not run.is_file():
        refuse(f"no {run}")
    if (ran := json.loads(run.read_text())["host_key"]["atom"]) != digest:
        refuse(f"{tree}'s ATOM digest is {digest}, and {rec} ran at {ran}")
kept = {}
for name, files in plans.items():
    d = out / "fit" / name
    if (d / "DONE").is_file() and (done := (d / "DONE").read_text()).startswith("rc=0 "):
        if any((d / f).read_text() != text for f, text in files.items()):
            refuse(f"{d} fitted another command or environment than this one")
        kept[name] = done.strip()
for name, files in plans.items():
    d = out / "fit" / name
    if name in kept:
        print(f"{name}: kept, {kept[name]}", file=sys.stderr)
        continue
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for f, text in files.items():
        (d / f).write_text(text)
    print(name)
EOF
) || exit 1
unset OMP_NUM_THREADS
for v in $(compgen -e | grep '^COMPASS_'); do unset "$v"; done
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$STORE" && cd / || exit 1
for f in $fits; do
    F=$O/fit/$f
    mapfile -t E <"$F/env.txt"; mapfile -t A <"$F/argv.txt"
    t0=$SECONDS
    env "${E[@]}" "$TREE/scripts/compass/compass" "${A[@]}" >"$F/log" 2>&1
    rc=$?
    echo "rc=$rc $((SECONDS - t0)) s token=$(awk '/^published / {t = $NF} END {print t}' "$F/log")" >"$F/DONE"
    echo "$f: $(cat "$F/DONE")"
    [ "$rc" = 0 ] || exit "$rc"
done
