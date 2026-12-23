#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# record.sh OUT CONFIG RECORD: one record of a side pair, RECORD of CONFIG's
# `records`, into OUT/RECORD/ (README.md, "Recording a side pair"):
#   1. the Store mounted at the first point's capacity, by STORE_RESET;
#   2. `deploy.sh record --kv-over-network` of the pair into OUT/RECORD/real/,
#      the prefill side on PREFILL_GPU, the decode side on DECODE_GPU, and with
#      STORE set each server's JIT cache library from it (--store); a record
#      CONFIG's `records.traced` names runs its prefill side as `compass record
#      --trace`, which writes its trace as it stops, so deploy.sh's WAIT_S
#      takes serve's TRACE_STOP_S more;
#   3. a warm client run no fit reads, the agentx workload at concurrency 8
#      into OUT/RECORD/warm/, until the prefill side's server logs hold RAILS
#      PD_RAIL_READY lines, then stopped and the deployment drained;
#   4. each point, in order, one client.sh run into OUT/RECORD/<point>/, its
#      aiperf dataset cache in <point>/dataset_mmap/: before it the Store
#      emptied, or shrunk, at the point's capacity, unless the point keeps the
#      Store the point before it left (`keep_store`); after it the deployment
#      drained, every instance's atom:requests_running and
#      atom:requests_waiting at 0, and its JIT gate, OUT/RECORD/jit_<point>.txt,
#      each compile the servers' JIT roots took since the point began
#      (compass/pricing/step/step_labels.py::builds_since), whose point fit.sh
#      leaves out of every fit when it names one;
#   5. the deployment stopped, and the record's check, OUT/RECORD/check.txt:
#      each instance at this tree's source, clean, as run.json states it (a
#      checkout's tree, a snapshot's commit), and ATOM digest; its engine
#      key the one its side's arguments resolve on its cards' arch under its
#      variables (compass/engines/atom/drive/run.py::side_vars); each decode rank's
#      mean acceptance length within 0.05 of a forced one; and no point's
#      request without a response id.
# A point `c<C>:<S>` is the agentx workload at concurrency C for S graded
# seconds, its `warmup` requests a lane; or, with `traces` A-B in place of a
# warmup, client.sh's base mode over TRACES' traces A to B at concurrency C
# for S seconds, each trajectory starting between `start`'s two ratios of it
# where the point states them ([0, 0]: at its first turn). Any other is the
# designed segment
# OUT/design/plan.json's `segments` names, OUT/design/<point>.jsonl, every
# trace sent once at the plan's concurrency, each from its first turn, with the
# chat template. Each sends with --random-seed, its `seed`, after CLIENT_ARGS,
# the aiperf arguments every client run takes (default none).
#   MODEL TRACES HARNESS_PYTHON
#                   the checkpoint, the agentx traces and the client's Python,
#                   as client.sh takes them (required)
#   PREFILL_GPU DECODE_GPU PREFILL_ARGS DECODE_ARGS ROUTER_ARGS
#                   each side's cards and ATOM arguments after --model, split
#                   on whitespace, and the router's arguments, as deploy.sh
#                   takes them; PREFILL_ENV, DECODE_ENV, KV_EXTRA,
#                   PREFILL_KV_EXTRA, DECODE_KV_EXTRA and WAIT_S reach it as set
#   STORE_RESET     a command, split on whitespace, that given a capacity in
#                   bytes leaves the node's Store empty at it, mounting it when
#                   down (required)
#   RAILS           the PD_RAIL_READY lines the prefill side logs once each of
#                   its ranks has every decode rail ready, as the node's NICs
#                   give them (required)
# Refuses, before anything starts, an unset input, an existing OUT/RECORD, a
# record CONFIG lacks, a point key it does not read, a point it cannot send, a
# Store that grows after the first point, and a kept Store at another
# capacity. Exits 2 on a refusal, 1 naming what failed, a signal's included.
set -uo pipefail
HERE=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/../_lib.sh"
bad() { echo "record: $1" >&2; exit 2; }
ROOT=$(compass_tree_root) || exit $?
compass_env "$ROOT"
(($# == 3)) || bad "usage: record.sh OUT CONFIG RECORD"
for v in MODEL TRACES HARNESS_PYTHON PREFILL_GPU DECODE_GPU PREFILL_ARGS DECODE_ARGS ROUTER_ARGS STORE_RESET RAILS; do
    [[ -n ${!v-} ]] || bad "$v is not set"
done
[[ $RAILS =~ ^[0-9]+$ ]] || bad "RAILS '$RAILS' is not a count"
MODEL=$(realpath -m "$MODEL") TRACES=$(realpath -m "$TRACES")
export MODEL TRACES
OUT=$(realpath -m "$1") R=$3
D=$OUT/$R
[[ ! -e $D ]] || bad "$D exists"
# Each point: its name, the Store's bytes, whether it keeps the Store, its
# traces, its aiperf arguments and its client.sh arguments.
plan=$(python3 - "$2" "$R" "$OUT/design" <<'EOF'
import json
import os
import re
import sys
from pathlib import Path

config, record, design = sys.argv[1:]
records = json.loads(Path(config).read_text())["records"]
if record not in records["points"]:
    sys.exit(f"record: {config} holds no record {record}")
plan = Path(design, "plan.json")
segments = json.loads(plan.read_text())["segments"] if plan.is_file() else {}
held = None
print(int(record in records.get("traced", [])))
for p in records["points"][record]:
    name, seed, size = p["point"], p["seed"], p["store"] * records["store_unit_bytes"]
    if stray := set(p) - {"point", "seed", "store", "warmup", "keep_store", "traces", "start"}:
        sys.exit(f"record: {record}'s {name} holds {sorted(stray)}, which record.sh does not read")
    if held is not None and size > held:
        sys.exit(f"record: {record}'s {name} grows the Store from {held} to {size} B, once the deployment serves")
    if p.get("keep_store") and size != held:
        sys.exit(f"record: {record}'s {name} keeps the Store the point before left, at {held} B, not {size} B")
    held, seed = size, f"--random-seed {seed}"
    agentx = re.fullmatch(r"c([1-9]\d*):([1-9]\d*)", name)
    if "start" in p and "traces" not in p:
        sys.exit(f"record: {record}'s {name} states a start without traces: the agentx workload sets its own")
    if "traces" in p:
        span, start = re.fullmatch(r"(\d+)-(\d+)", str(p["traces"])), p.get("start")
        if not (agentx and "warmup" not in p and span and int(span[1]) <= int(span[2])):
            sys.exit(f"record: {record}'s {name} is not c<C>:<S> over traces A-B, A at most B, without a warmup")
        ratios = isinstance(start, list) and len(start) == 2 and all(isinstance(r, (int, float)) for r in start)
        if start is not None and not (ratios and 0 <= start[0] <= start[1] <= 1):
            sys.exit(f"record: {record}'s {name} starts at {start}, not two ratios, 0 <= the first <= the second <= 1")
        c, s = agentx.groups()
        if start is not None:
            seed += f" --trajectory-start-min-ratio {start[0]} --trajectory-start-max-ratio {start[1]}"
        how = [os.environ["TRACES"], seed, f"--traces {p['traces']} --concurrency {c} --duration {s}"]
    elif agentx and "warmup" in p:
        c, s = agentx.groups()
        how = [os.environ["TRACES"], seed, f"--agentx --concurrency {c} --duration {s} --warmup-per-lane {p['warmup']}"]
    elif name in segments and "warmup" not in p:
        n, c = segments[name]["traces"], segments[name]["concurrency"]
        first = "--trajectory-start-min-ratio 0 --trajectory-start-max-ratio 0 --apply-chat-template"
        how = [f"{design}/{name}.jsonl", f"{seed} {first} --num-conversations {n}"]
        how.append(f"--traces 0-{n - 1} --concurrency {c} --duration 3600")
    else:
        sys.exit(f"record: {record}'s {name} is neither c<C>:<S> with a warmup nor a segment {plan} names, without one")
    print(name, size, int(bool(p.get("keep_store"))), *how, sep="\t")
EOF
) || exit 2
mapfile -t POINTS <<<"$plan"
traced=${POINTS[0]} POINTS=("${POINTS[@]:1}")
read -ra PA <<<"$PREFILL_ARGS"
read -ra DA <<<"$DECODE_ARGS"
read -ra RA <<<"$ROUTER_ARGS"
read -ra RESET <<<"$STORE_RESET"
mkdir -p "$D"
cd / || exit 1
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/record.log"; }
fail() { log "failed: $1"; exit 1; }
# Any exit stops what still runs: the deployment and a client run, each a job.
trap 'kill -TERM $(jobs -p) 2>/dev/null; wait' EXIT
trap 'fail "stopped by a signal"' TERM INT HUP
store() {
    log "the Store emptied at $1 B"
    "${RESET[@]}" "$1" >>"$D/store.log" 2>&1 </dev/null || fail "STORE_RESET $1 exited $?; see $D/store.log"
}
# client DIR TRACES AIPERF_ARGS ARGS...: one client.sh run into DIR, a job.
client() {
    local dir=$1 traces=$2 extra=$3
    shift 3
    mkdir -p "$dir" && cp "$D/real/server.json" "$dir/"
    TRACES=$traces AIPERF_EXTRA_ARGS="${CLIENT_ARGS:+$CLIENT_ARGS }$extra" \
        "$ROOT/scripts/compass/client.sh" "$dir" "$@" >"$dir.client.log" 2>&1 &
}
# The requests running or waiting on every instance, or ? if one does not answer.
inflight() {
    local u m n=0
    for u in "${urls[@]}"; do
        m=$(curl -sf -m 10 --noproxy '*' "$u/metrics") || { echo "?"; return; }
        n=$((n + $(awk '/^atom:requests_(running|waiting)[ {]/ {s += $NF} END {print s + 0}' <<<"$m")))
    done
    echo $n
}
drain() {
    local n i
    for ((i = 0; i < 900; i++)); do
        n=$(inflight)
        [[ $n == 0 ]] && log "$1: drained" && return
        sleep 1
    done
    fail "$1: $n requests in flight after 900 s"
}

IFS=$'\t' read -r _ first _ <<<"${POINTS[0]}"
store "$first"
flags=(--kv-over-network) trace=() waits=()
[[ -z ${STORE-} ]] || flags+=(--store "$STORE")
if ((traced)); then
    stop_s=$(python3 -c 'from compass.engines.atom.drive.serve import TRACE_STOP_S as s; print(s)') || fail "no serve TRACE_STOP_S"
    trace=(--trace) waits=(WAIT_S=$((${WAIT_S:-600} + stop_s)))  # 600: deploy.sh's default
fi
env "${waits[@]}" "$ROOT/scripts/compass/deploy.sh" "$D/real" record "${flags[@]}" --prefill --gpu "$PREFILL_GPU" \
    "${trace[@]}" -- --model "$MODEL" "${PA[@]}" --decode --gpu "$DECODE_GPU" -- --model "$MODEL" "${DA[@]}" \
    --router -- "${RA[@]}" >"$D/deploy.log" 2>&1 &
deploy=$!
until [[ -s $D/real/server.json ]]; do
    kill -0 $deploy 2>/dev/null || fail "deploy.sh exited before its router answered; see $D/deploy.log"
    sleep 1
done
urls=()
for s in "$D"/real/prefill*/server.json "$D"/real/decode*/server.json; do
    urls+=("$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["url"])' "$s")")
done
log "deployed; warm until $RAILS PD_RAIL_READY lines"
rails() { cat "$D"/real/prefill*/server.log 2>/dev/null | grep -c PD_RAIL_READY; }
client "$D/warm" "$TRACES" "" --agentx --concurrency 8 --duration 1800
warm=$!
# A signal sent before client.sh starts would reach the fork that runs it, and be lost.
until [[ -d $D/warm/client ]] && (($(rails) >= RAILS)); do
    kill -0 $warm 2>/dev/null || fail "the warm run ended at $(rails) of $RAILS PD_RAIL_READY lines; see $D/warm.client.log"
    sleep 1
done
kill -TERM $warm
wait $warm
drain warm
pts=()
for line in "${POINTS[@]}"; do
    IFS=$'\t' read -r point bytes keep traces extra args <<<"$line"
    if ((keep)); then log "$point: the Store kept as the point before left it"; else store "$bytes"; fi
    log "$point: $extra"
    since=$(date +%s%N)
    read -ra A <<<"$args"
    export AIPERF_DATASET_MMAP_CACHE_DIR=$D/$point/dataset_mmap
    client "$D/$point" "$traces" "$extra" "${A[@]}"
    wait $! || fail "$point: client.sh exited $?; see $D/$point.client.log"
    drain "$point"
    python3 -c 'import sys
from compass.pricing.step.step_labels import COMPILES, builds_since
for c in builds_since(int(sys.argv[1])).get(COMPILES, []):
    print(c["compiler"], c["name"], c["artifact"])' "$since" >"$D/jit_$point.txt" || fail "$point: no JIT gate"
    [[ ! -s $D/jit_$point.txt ]] || log "$point: its JIT gate names $(wc -l <"$D/jit_$point.txt") compiles, so no fit reads it"
    pts+=("$point")
done
log "stopping the deployment"
kill -TERM $deploy
wait $deploy || fail "deploy.sh exited $? as it stopped; see $D/deploy.log"
digest=$(cd "$ROOT" && python3 "$HERE/digest.py" atom compass/engines/atom/run/__init__.py) || fail "no ATOM digest of $ROOT"
python3 - "$D" "$digest" "${pts[@]}" >"$D/check.txt" <<'EOF' || fail "the record's check; see $D/check.txt"
import json
import os
import sys
from pathlib import Path

from compass.cost.artifacts.provenance import git_tree_root, module_root
from compass.engines.atom.drive import run, runfile
from compass.engines.atom.run.step_grid import keyed

d, digest, *points = sys.argv[1:]
d, env, bad = Path(d), dict(os.environ), []
# This tree's source as a record's run.json states it: a checkout's tree, a snapshot's commit.
here = git_tree_root("atom", module_root("atom")).as_json()
tree = [here["revision_kind"], here["revision"]]
for side in ("prefill", "decode"):
    ran = json.loads((d / "real" / side / "run.json").read_text())
    source, key = ran["source"], ran["host_key"]
    ran_at = [source.get("revision_kind"), source.get("revision")]
    print(f"{side}: {' '.join(map(str, ran_at))}, ATOM digest {key['atom']}, engine {key['engine']}")
    if ran_at != tree or source.get("dirty"):
        bad.append(f"{side} ran at {' '.join(map(str, ran_at))}, dirty {source.get('dirty')}, not at {' '.join(tree)}")
    if key["atom"] != digest:
        bad.append(f"{side} ran at ATOM digest {key['atom']}, not {digest}")
    os.environ.clear()
    os.environ.update(env | run.side_vars(side, env))
    args = run.side_args(side, ["--model", env["MODEL"], *env[f"{side.upper()}_ARGS"].split()], run.REAL)
    if (want := keyed(run._config(args, ran["device"][0]["arch"]))) != key["engine"]:
        bad.append(f"{side}'s engine key is not {want}, its arguments' on CPU")
forced = runfile._engine_args(env["DECODE_ARGS"].split()).spec_decode_acceptance_length
held = sorted((d / "real" / "decode" / "steps").glob("dp*.acceptance.json"))
if forced is not None and not held:
    bad.append(f"the decode side forces acceptance length {forced} and records none")
for f in held if forced is not None else []:
    dist = {int(a): n for a, n in json.loads(f.read_text())["distribution"].items()}
    mean = 1 + sum(a * n for a, n in dist.items()) / max(sum(dist.values()), 1)
    print(f"{f.name}: mean acceptance length {mean:.3f}")
    if abs(mean - forced) > 0.05:
        bad.append(f"{f.name}: mean acceptance length {mean:.3f}, not {forced}")
for p in points:
    if unnamed := json.loads((d / p / "artifacts" / "client_run.json").read_text())["unnamed"]:
        bad.append(f"{p}: {len(unnamed)} requests got no response id")
print("\n".join(f"FAIL {b}" for b in bad) or "check: passed")
sys.exit(1 if bad else 0)
EOF
log "check: passed"
