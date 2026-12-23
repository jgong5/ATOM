#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# calibrate.sh OUT CONFIG: a side pair's calibration in one command, from
# CONFIG's records to its pair.json, each step in OUT/status (README.md,
# "Recording a side pair"):
#   memory_prefill, memory_decode
#                   each side's `compass measure memory` into the store, on its
#                   cards, under its variables and the connector a real start
#                   of it takes, into OUT/memory_<side>/
#   design          design.py's segments and plans, sized from each side's
#                   arguments, into OUT/design/, where a record sends a segment
#                   (a point not c<C>:<S>)
#   record_<r>      record.sh OUT CONFIG <r>, for each record a fit or a params
#                   fit of CONFIG reads, in CONFIG's order
#   fit             fit.sh OUT CONFIG: both sides' step linear and host laws
#   derive          the params fits' inputs, derived from the records into
#                   OUT/derived/ (derive_start.py, derive_admit.py, at
#                   derive_common.py::derived), where CONFIG has `params`
#   params          fit_admit.py, fit_loop.py on the prefill host laws fit.sh
#                   published, mk_admit_params.py, aps_fit.py, mk_aps_params.py
#                   and pwfit.py on STORE_ENTRY, into OUT/params/, where CONFIG
#                   has `params`
#   pair            write_pair.py, the four laws' tokens from fit.sh's DONE
#                   files: STORE/pairs/<OUT's name>.json
#   STORE           the store the readings, the laws and pair.json are
#                   published into (default OUT/store)
#   STORE_ENTRY     the Mooncake Store run-file entry the records' Store is
#                   priced by, whose lookup law pwfit.py reads (required)
# and record.sh's inputs, which it passes on.
# OUT/status gets a line per step's start, its end with its wall seconds, or
# its failure with the reason, each stamped with its UTC time, and `end
# calibration`. A rerun resumes: it skips each step whose last line in status
# is its end and takes each other in order, its directory removed first;
# fit.sh keeps each fit it finished, as the store refuses a second publish at
# one key. OUT/inputs holds what the first run was given, and a run given
# other inputs refuses, as does a second calibrate.sh into an OUT one still
# runs in. Exits 2 on bad arguments or inputs, else 1 naming the step that
# failed, a signal's included.
set -uo pipefail
HERE=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/../_lib.sh"
bad() { echo "calibrate: $1" >&2; exit 2; }
ROOT=$(compass_tree_root) || exit $?
compass_env "$ROOT"
(($# == 2)) || bad "usage: calibrate.sh OUT CONFIG"
for v in MODEL TRACES HARNESS_PYTHON PREFILL_GPU DECODE_GPU PREFILL_ARGS DECODE_ARGS ROUTER_ARGS STORE_RESET RAILS STORE_ENTRY; do
    [[ -n ${!v-} ]] || bad "$v is not set"
done
OUT=$(realpath -m "$1")
CONFIG=$(realpath "$2") || bad "no CONFIG $2"
STORE=$(realpath -m "${STORE:-$OUT/store}") MODEL=$(realpath -m "$MODEL") TRACES=$(realpath -m "$TRACES")
STORE_ENTRY=$(realpath -m "$STORE_ENTRY")
export STORE MODEL TRACES STORE_ENTRY
# The records, in CONFIG's order, that a fit or a params fit reads; then
# whether one sends a designed segment, and whether CONFIG has params.
plan=$(python3 - "$CONFIG" <<'EOF'
import json
import re
import sys

config = json.load(open(sys.argv[1]))
held = config["records"]["points"]
read = {r for side in config["fits"].values() for fit in side.values() for k, runs in fit.items() if k.endswith("_runs") for r in runs}
if "params" in config:
    params = config["params"]
    read |= {*params["admit"]["runs"], *params["loop"]["runs"], *params["aiperf_start"]["runs"], *params["p_wake"]["records"]}
if missing := sorted(read - set(held)):
    sys.exit(f"calibrate: {sys.argv[1]}'s fits read {missing}, which its records lack")
records = [r for r in held if r in read]
print(*records)
print(int(any(not re.fullmatch(r"c[1-9]\d*:[1-9]\d*", p["point"]) for r in records for p in held[r])), int("params" in config))
EOF
) || exit 2
{ read -r records; read -r sends_segment has_params; } <<<"$plan"
inputs=$(
    echo "tree $(compass_head_sha "$ROOT")"
    echo "config $CONFIG $(sha256sum <"$CONFIG")"
    for v in MODEL TRACES PREFILL_GPU DECODE_GPU PREFILL_ARGS DECODE_ARGS PREFILL_ENV DECODE_ENV KV_EXTRA \
        PREFILL_KV_EXTRA DECODE_KV_EXTRA ROUTER_ARGS CLIENT_ARGS STORE STORE_ENTRY; do echo "$v=${!v-}"; done
)
mkdir -p "$OUT"
if [[ -e $OUT/inputs ]]; then
    diff "$OUT/inputs" <(echo "$inputs") >&2 || bad "$OUT was started with other inputs (<) than these (>)"
else
    [[ -z $(ls -A "$OUT") ]] || bad "$OUT holds files and no inputs"
    echo "$inputs" >"$OUT/inputs"
fi
# One calibrate.sh into OUT at a time; each step inherits the lock, so one
# left running holds OUT too.
exec {lock}>>"$OUT/inputs"
flock -n "$lock" || bad "$OUT is held by another calibrate.sh, or a step one started, still running"
mkdir -p "$STORE"
cd / || exit 1
trap 'kill -TERM $(jobs -p) 2>/dev/null; wait' EXIT
current= began=0
status() { echo "$(date -u +%FT%TZ) $*" >>"$OUT/status"; }
fail() {
    local s=0
    [[ $1 == "$current" ]] && s=$((SECONDS - began))
    status fail "$1" "$s s: $2"
    echo "calibrate: step $1 failed: $2" >&2
    exit 1
}
trap 'fail "${current:-calibration}" "stopped by a signal"' TERM INT HUP
# step NAME DIR CMD...: CMD, its output in OUT/NAME.log, DIR removed first,
# unless OUT/status's last line naming NAME is its end.
step() {
    local name=$1 dir=$2
    shift 2
    if [[ $(awk -v s="$name" '$3 == s {e = $2} END {print e}' "$OUT/status" 2>/dev/null) == end ]]; then
        echo "calibrate: $name is done; skipped"
        return
    fi
    [[ -z $dir ]] || rm -rf "$dir"
    echo "calibrate: $name $(date -u +%FT%TZ)"
    current=$name began=$SECONDS
    status start "$name"
    "$@" >"$OUT/$name.log" 2>&1 &
    wait $! || fail "$name" "exit $?; see $OUT/$name.log"
    status end "$name" "$((SECONDS - began)) s"
    current=
}
token() { sed -n 's/^rc=0 .* token=//p' "$OUT/fit/$1/DONE"; }
derive() {
    python3 - "$OUT" "$CONFIG" "$HERE" <<'EOF'
import json
import subprocess
import sys
from pathlib import Path

out, config, here = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, here)
from derive_common import derived  # noqa: E402

params = json.loads(config.read_text())["params"]


def run(tool, *argv):
    subprocess.run([sys.executable, f"{here}/{tool}", *map(str, argv)], check=True)


def at(record, point, name):
    path = derived(out, record, point, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


for record, points in params["aiperf_start"]["runs"].items():
    for point in points:
        run("derive_start.py", "aps", out / record / point, at(record, point, "aps"))
        caches = [*(out / record / point / "dataset_mmap").glob("*/manifest.json")]
        if len(caches) != 1:
            sys.exit(f"refused: {record}/{point} read {len(caches)} aiperf dataset caches, not one")
        run("derive_start.py", "conv", caches[0].parent, at(record, point, "conv"))
wakes = [out / r for r in params["p_wake"]["records"]]
run("derive_start.py", "wakes", *wakes, "--out", out / "derived" / "wakes.json.gz")
admit = params["admit"]
cohorts = {(r, p) for r, ps in admit["runs"].items() for p in ps} | {*params["loop"]["runs"].items()}
for record, point in sorted(cohorts):
    name, deploy, cohort = f"{record}/{point}", out / record / "real", at(record, point, "cohort")
    run("derive_admit.py", "cohort", name, deploy, out / record / point, "--out", cohort)
    if point in admit["runs"].get(record, []):
        seg = at(record, point, "seg")
        run("derive_admit.py", "seg", name, deploy / "prefill" / "steps", cohort, admit["at_s"], "--out", seg)
EOF
}
# The prefill host laws' entry fit.sh published, resolved by the store.
params() {
    local law
    law=$(python3 -c 'import sys
from compass.cost.artifacts import ArtifactStore, Kind
store = ArtifactStore(sys.argv[1])
print(store.directory_for(store.key_from_token(Kind.HOST_LAWS, sys.argv[2])))' "$STORE" "$(token prefill/host)") &&
        python3 "$HERE/fit_admit.py" "$OUT" "$CONFIG" && python3 "$HERE/fit_loop.py" "$OUT" "$CONFIG" "$law" &&
        python3 "$HERE/mk_admit_params.py" "$OUT" && python3 "$HERE/aps_fit.py" "$OUT" "$CONFIG" &&
        python3 "$HERE/mk_aps_params.py" "$OUT" && python3 "$HERE/pwfit.py" "$OUT" "$STORE_ENTRY"
}

read -ra PA <<<"$PREFILL_ARGS"
read -ra DA <<<"$DECODE_ARGS"
for side in prefill decode; do
    role=kv_producer
    [[ $side == prefill ]] || role=kv_consumer
    cards=${side^^}_GPU words=${side^^}_ENV args=${side^^}_ARGS
    read -ra vars <<<"${!words-}"
    read -ra atom <<<"${!args}"
    step "memory_$side" "$OUT/memory_$side" env "${vars[@]}" "$ROOT/scripts/compass/compass" measure memory \
        --gpu "${!cards}" --store "$STORE" --out "$OUT/memory_$side" -- --model "$MODEL" "${atom[@]}" \
        --kv-transfer-config "{\"kv_role\": \"$role\", \"kv_connector\": \"mooncake\"}"
done
((sends_segment)) && step design "$OUT/design" python3 "$HERE/design.py" "$OUT/design" "$CONFIG" --prefill "${PA[@]}" --decode "${DA[@]}"
for r in $records; do step "record_$r" "$OUT/$r" "$HERE/record.sh" "$OUT" "$CONFIG" "$r"; done
step fit "" "$HERE/fit.sh" "$OUT" "$CONFIG"
if ((has_params)); then
    step derive "$OUT/derived" derive
    step params "$OUT/params" params
fi
step pair "" python3 "$HERE/write_pair.py" "$OUT" "$CONFIG" "$STORE" \
    "$(token prefill/steps)" "$(token prefill/host)" "$(token decode/steps)" "$(token decode/host)"
status end calibration
echo "calibrate: $(tail -1 "$OUT/pair.log")"
