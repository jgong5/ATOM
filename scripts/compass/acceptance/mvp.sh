#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# mvp.sh vllm|sglang tp1|tp2|dp2|pd [tp1|tp2|dp2|dp1dp2]: the engine serving
# Qwen3-8B under a simulated run, in its container with no GPU, every step
# priced by the step roofline: the run's authority and the serve, driven by
# aiperf under compass-harness, twice; then the step tables compared and the
# engine's installed source scanned for clock reads the adapter does not hook.
#
# vLLM serves tp1, tp2 and dp2 eager with its extensible KV cache off. `mvp.sh
# vllm default|default_tp2|default_dp2` is vLLM's own start at TP1, TP2 or DP2:
# graphs, and that cache on.
#
# `pd` serves a prefill and a decode server behind atomesh, both at the width
# the third argument names, or at DP1 and DP2 for `dp1dp2`; without one, the
# four in turn, each printing its own line, and exits 0 only when all did. A
# layout exits 1 when DIGESTS_EQUAL is 0 or UNHOOKED_TIME_READS is not. It
# takes ATOMESH, an atomesh executable on this host, clean and with this tree's
# router source, which it compares by git, so the tree must be a git checkout.
#
# Runs on the docker host. The container is MVP_CONTAINER (default
# compass_mvp_<engine>), made by mvp_env.sh when absent; one present must
# import compass and compass_harness from this tree. The run file is roofline_nogpu.sh's, from
# roofline_nogpu/mi308x.json, for the engine, with the readings measured on the
# engine at each server's width, mvp_<engine>/<config>.json; vLLM's of a pd server
# are mvp_vllm/<width>_pd.json.
#
# Takes MODEL (Qwen3-8B's directory; its config.json and tokenizer are copied
# in, no weights; the config.json must be the one the readings were measured
# with, see the vLLM README), TRACES (cc-traces-256k's traces.jsonl), SESSIONS (default
# 1), DURATION_S (aiperf's --benchmark-duration, default 60), WAIT_S (seconds
# a server has to start, aiperf has past DURATION_S, and each process to leave
# once aiperf has, default 600) and OUT (default a new temporary directory), which gets each run's
# directory, run1 and run2, and clock_scan.txt.
# `tp1`, and vLLM's `tp2`, `dp2` and `pd tp1`, also take LAWS, a directory of
# <engine>_laws.sh's step_linear.json and host.json, or for `pd` of such a directory for each side,
# which then price each step and the tokenizer. The engine then serves the closed
# loops of sglang_laws.py after aiperf, whose requests are in streams.jsonl, and those no
# comparison grades in streams.jsonl.apart. A run whose server warns of a step priced far too
# low has that line on stderr.
# Prints MVP_RC=<rc> DIGESTS_EQUAL=<0/1> UNHOOKED_TIME_READS=<n> and exits
# with <rc>: DIGESTS_EQUAL is 1 when both runs wrote the same step table, n is
# clock_scan's count, `?` when the scan did not finish.
set -euo pipefail

equal=0 unhooked=?
trap 'rc=$?; echo "MVP_RC=$rc DIGESTS_EQUAL=$equal UNHOOKED_TIME_READS=$unhooked"; exit $rc' EXIT
# A stopped check is a failed one.
trap "exit 143" TERM INT
engine=${1:-} config=${2:-} layout=${3:-}
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
root=$(cd "$here/../../.." && pwd)
. "$here/mvp_serve.sh"
usage_pd='|pd [tp1|tp2|dp2|dp1dp2]'
# The width of each server: prefill's and decode's under pd.
sides=("$config")
if [ "$config" = pd ]; then
    case $layout in
    dp1dp2) sides=(tp1 dp2) ;;
    '') sides=(tp1 tp1) ;;
    default*) sides=('') ;; # no pair starts by default: mvp_width's usage line
    *) sides=("$layout" "$layout") ;;
    esac
fi
dps=()
for side in "${sides[@]}"; do
    mvp_width "$engine" "$side"
    dps+=("$dp")
done
: "${MODEL:?MODEL names the directory of Qwen3-8B}" "${TRACES:?TRACES names traces.jsonl of cc-traces-256k}"
out=${OUT:-$(mktemp -d)}
mkdir -p "$out"
[ -z "${LAWS:-}" ] || mvp_lawful "$engine" "$config" "$layout"
name=${MVP_CONTAINER:-compass_mvp_$engine}
if [ "$config" = pd ]; then
    : "${ATOMESH:?ATOMESH names an atomesh executable on this host}"
    [ "$(git -C "$root" rev-parse --show-toplevel)" = "$root" ] ||
        { echo "mvp: pd compares ATOMESH's router source by git, and $root is not a git checkout" >&2; exit 1; }
    if [ -z "$layout" ]; then
        trap - EXIT # each layout prints its own line
        rc=0
        for layout in tp1 tp2 dp2 dp1dp2; do
            echo "mvp: $engine pd $layout"
            OUT=$out/$layout "$here/mvp.sh" "$engine" pd "$layout" || rc=1
        done
        exit $rc
    fi
fi
run_in() { docker exec -w / "$name" "$@"; }

[ -n "$(docker ps -aq --filter "name=^${name}\$")" ] || MVP_CONTAINER=$name "$here/mvp_env.sh" "$engine"
for mod in compass compass_harness; do
    file=$(run_in python3 -c "import $mod; print($mod.__file__)")
    [[ $file == "$root"/* ]] || { echo "mvp: $name imports $mod from $file" >&2; exit 92; }
done

# The engine's installed package; SGLang's is editable, and its modules are
# named only with its source on sys.path.
pkg=$(run_in python3 -c 'import importlib.util as u, sys; print(u.find_spec(sys.argv[1]).submodule_search_locations[0])' "$engine")
run_in bash -c 'PYTHONPATH=$1${PYTHONPATH:+:$PYTHONPATH} exec python3 -m compass.tools.clock_scan "$2" --adapter "$3"' \
    scan "$(dirname "$pkg")" "$pkg" "$engine" >"$out/clock_scan.txt" || true
unhooked=$(sed -n 's/^UNHOOKED_TIME_READS=//p' "$out/clock_scan.txt")
[ -n "$unhooked" ] || { unhooked=?; echo "mvp: clock_scan did not finish, see $out/clock_scan.txt" >&2; exit 1; }

work=$(run_in mktemp -d /tmp/compass_mvp.XXXXXX)
# A docker exec stopped leaves its processes running: every one of this check names
# its directory.
trap 'rc=$?; run_in pkill -f "$work" || true; run_in rm -rf "$work"; echo "MVP_RC=$rc DIGESTS_EQUAL=$equal UNHOOKED_TIME_READS=$unhooked"; exit $rc' EXIT
if [ "$config" = pd ]; then
    docker cp -q -L "$ATOMESH" "$name:$work/atomesh"
    run_in "$work/atomesh" --version-verbose >"$out/atomesh_version.txt" 2>&1 ||
        { echo "mvp: $ATOMESH does not run in $name, see $out/atomesh_version.txt" >&2; exit 1; }
    built=$(sed -n 's/^ *Git Commit: *//p' "$out/atomesh_version.txt")
    grep -q '^ *Git Status: *clean$' "$out/atomesh_version.txt" && [[ $built =~ ^[0-9a-f]{7,40}$ ]] ||
        { echo "mvp: $ATOMESH was not built from a clean commit, see $out/atomesh_version.txt" >&2; exit 1; }
    # The router's source, as `router_binary` in compass/engines/atom/run lists it.
    git -C "$root/atom/mesh" diff --quiet "$built" -- . ../model_engine/zmq_protocol/engine_v1.proto \
        ../entrypoints/grpc/atom_grpc.proto ||
        { echo "mvp: the router source at $built, $ATOMESH's commit, is not this checkout's or not in it" >&2; exit 1; }
    echo "mvp: atomesh built at $built"
fi
run_in mkdir "$work/model" "$work/traces"
tar -C "$MODEL" --exclude='*.safetensors' --exclude='*.bin' --exclude='*.pt' --exclude='*.pth' -c . |
    docker exec -i "$name" tar -C "$work/model" -x
head -n "${SESSIONS:-1}" "$TRACES" |
    docker exec -i "$name" awk -v d="$work/traces" '{f = sprintf("%s/%05d.json", d, NR - 1); print > f; close(f)}'

# The engine's own readings, a file per width: vLLM's under pd are apart.
readings=() pair=
[ "$engine $config" != "vllm pd" ] || pair=_pd
for side in "${sides[@]}"; do
    file=$here/mvp_$engine/$side$pair.json
    [[ " ${readings[*]} " == *" $file "* ]] || readings+=("$file")
done
image=
[ -z "${LAWS:-}" ] || { docker cp -q "$LAWS" "$name:$work/laws"; image=$(mvp_image "$name"); }
docker exec -i -w / "$name" python3 - "$here/roofline_nogpu/mi308x.json" "$engine" "$work/run.json" \
    "$image" "${#dps[@]}" "${dps[@]}" "${readings[@]}" <<'EOF'
import json, os, sys, tempfile

from compass.cost.artifacts import ArtifactStore, Kind, keyed_platform, machine_platform
from compass.cost.spec.fit_device import assumed_entry
from compass.cost.spec.layers import composed, datasheet

template, engine, out, image, sides, *rest = sys.argv[1:]
dps, readings = rest[: int(sides)], rest[int(sides) :]
spec = json.load(open(template))
with tempfile.TemporaryDirectory() as empty:  # no store: the committed copy
    key, document, _, where = assumed_entry(ArtifactStore(empty), "MI355X", "disabled")
machine = composed(datasheet(spec.pop("device")), key, document, source=where)
# The readings stand for the run's device, whatever stack they were measured on.
platform = keyed_platform(Kind.MEMORY_READINGS, machine_platform(machine))
carried = [json.load(open(path)) | {"law": path} for path in readings]
for held in carried:
    if held["key"]["device"] != platform["device"]:
        sys.exit(f"mvp: {held['law']} was measured on {held['key']['device']}, not {platform['device']}")
    held["key"] |= platform
spec |= {
    "engine": engine,
    # Neither adapter writes a run summary to mark a refused step in.
    "on_refusal": "abort",
    "data_parallel_size": int(dps[0]),
    "machine": machine.echo(),
    "memory_readings": carried,
}
if image:
    # The laws state the card and the PTL state they were fitted at, and the worker
    # refuses them for a run at others. This image is the run's own, so its stack is.
    work = os.path.dirname(out)
    pairs = []
    for side in ("prefill/", "decode/") if len(dps) == 2 else ("",):
        step, host = (json.load(open(f"{work}/laws/{side}{n}.json")) for n in ("step_linear", "host"))
        if "tokenizer" not in host:
            sys.exit(f"mvp: {side}host.json has no tokenizer term, run {engine}_laws.sh tokenizer after fit")
        for key in (step[f"{engine}_key"], host["key"]):
            key |= {f: platform[f] for f in ("software_stack", "torch")}
        pairs.append((step, host))
    del spec["step_roofline"]
    # A process of a pair takes the entry of its own side from the list.
    steps, hosts = map(list, zip(*pairs)) if len(pairs) > 1 else pairs[0]
    spec |= {"step_linear": steps, "host": hosts, f"{engine}_image": image}
if len(dps) == 2:
    # The hops are stated, not measured.
    spec |= {
        "kv_link": "intra_node",
        "router_s": 2e-4,
        "router_in_s": 5e-5,
        "kv_write_req_s": 5e-5,
        "prefill_data_parallel_size": int(dps[0]),
        "decode_data_parallel_size": int(dps[1]),
    }
json.dump(spec, open(out, "w"), indent=1)
EOF

# One run, in the container: ROOT ENGINE DIR WORK WAIT_S DURATION_S CONFIG, or
# PREFILL_CONFIG DECODE_CONFIG for a pair behind atomesh.
serve=$(
    cat <<'EOF'
set -u
. "$1/scripts/compass/_lib.sh"
. "$1/scripts/compass/acceptance/mvp_serve.sh"
engine=$2 dir=$3 work=$4 wait_s=$5 duration=$6
shift 6
mkdir "$dir" && cd "$dir"
clock=$(compass_held_port) port=$(compass_held_port)
export ATOM_COMPASS_RUN=$dir/run.json ATOM_COMPASS_CLOCK_ENDPOINT=tcp://127.0.0.1:$clock
servers=(server) ports=("$port") kv=()
if (($# == 2)); then
    servers=(prefill decode) ports=("$(compass_held_port)" "$(compass_held_port)")
    # A read-done port for each pair of a decode and a prefill rank.
    pairs=1
    for config; do mvp_width "$engine" "$config" && pairs=$((pairs * dp)); done
    [ "$engine" != vllm ] || kv=("tcp://127.0.0.1:$(compass_held_port $pairs)")
fi
loops=0
[ ! -d "$work/laws" ] || loops=1 kv_backend=xgmi # as mvp_compare.sh's real pair
# aiperf is one client run and the loops another: the end of the last is the run's
# finish, where the step table is written and every process leaves.
python3 -c 'import json, sys
run = json.load(open(sys.argv[1]))
run |= {"out_dir": sys.argv[2], "clock_endpoint": sys.argv[3], "client_runs": int(sys.argv[4])}
run |= zip(["kv_read_done_address"], sys.argv[5:])
json.dump(run, open(sys.argv[2] + "/run.json", "w"))' "$work/run.json" "$dir" "$ATOM_COMPASS_CLOCK_ENDPOINT" \
    "$((1 + loops))" "${kv[@]}"
declare -A pid
python3 -m compass.tools.authority --compass-run "$ATOM_COMPASS_RUN" \
    --compass-clock-endpoint "$ATOM_COMPASS_CLOCK_ENDPOINT" >authority.log 2>&1 &
pid[authority]=$!
trap 'for s in "${servers[@]}"; do kill -- "-${pid[$s]}"; done >>kill.log 2>&1
    kill ${pid[authority]} ${pid[router]:-} >>kill.log 2>&1' EXIT
workers=()
for i in "${!servers[@]}"; do
    s=${servers[i]} side=()
    mvp_width "$engine" "${@:i+1:1}"
    (($# == 1)) || mvp_side "$engine" "$s" "${ports[i]}"
    [ "$engine" != vllm ] || side+=(--worker-cls compass.engines.vllm.runner.Worker)
    mvp_out "$s"
    mvp_server "$engine" "$work/model" "${ports[i]}" "${side[@]}" "${width[@]}" >&3 2>&1 3>&- &
    pid[$s]=$!
done
serving() { for s in "${servers[@]}"; do grep -q "Application startup complete" "$s.log" || return 1; done; }
mvp_up "$wait_s" serving "${servers[@]}" authority || exit 1
if (($# == 2)); then
    mvp_router_flags "$engine"
    why=$(compass_sim_router_refusal 1 "$engine" "${router[@]}")
    [ -z "$why" ] || { echo "mvp: $why" >&2; exit 2; }
    # The router is LP `router`, as pd_sim.sh starts it, with one worker a side.
    lp=$(python3 -c 'import json, sys
import compass.engines
from compass.core.clock import LpId
table, _ = compass.engines.topology(json.load(open(sys.argv[1])))
print(json.dumps({c.name: table.lookahead(c.name) for c in table.channels_from(LpId("router"))}))' run.json) || exit 1
    ATOM_COMPASS_SEED=20260707 ATOM_COMPASS_ROUTER_LOOKAHEADS=$lp ATOM_COMPASS_ROUTER_WORKERS={} \
        ATOM_COMPASS_ROUTER_ORDER="[[\"http://127.0.0.1:${ports[0]}\", 0], [\"http://127.0.0.1:${ports[1]}\", 0]]" \
        mvp_router "$work/atomesh" "$port" "${COMPASS_SIM_ROUTER_BOUNDS[@]}" \
        --prometheus-port "$(compass_held_port)" >router.log 2>&1 &
    pid[router]=$!
    routing() { curl -sf --max-time 10 "http://127.0.0.1:$port/v1/models" >>kill.log 2>&1; }
    mvp_up "$wait_s" routing router "${servers[@]}" authority || exit 1
fi
mvp_aiperf "$work/model" "$port" "$work/traces" "$dir" "$wait_s" "$duration" python3 -m aiperf >aiperf.log 2>&1
rc=$?
((rc == 0)) || echo "mvp: aiperf exited $rc, see $dir/aiperf.log" >&2
# aiperf exits 0 where it cancelled requests the server never answered.
ended=$(grep -o 'Phase profiling .* complete | completed=[0-9,]*, cancelled=[0-9,]*[0-9]' artifacts/logs/aiperf.log)
if [[ $ended != *', cancelled=0' ]]; then
    echo "mvp: aiperf's load ended with ${ended:-no count of its requests}, see $dir/aiperf.log" >&2
    rc=$((rc ? rc : 1))
fi
if ((loops && rc == 0)); then
    mvp_loops "$work/model" "$port" 1 streams.jsonl >loops.log 2>&1 || { rc=$?; echo "mvp: the loops exited $rc, see $dir/loops.log" >&2; }
fi
# The router serves until this script stops it.
if (($# == 2)) && ! kill -0 "${pid[router]}" >>kill.log 2>&1; then
    wait "${pid[router]}"
    echo "mvp: router exited $?, see $dir/router.log" >&2
    rc=$((rc ? rc : 1))
fi
mvp_left "$wait_s" "${servers[@]}" authority || rc=$((rc ? rc : $?))
[ -f step_table.txt ] || { echo "mvp: no step table in $dir" >&2; rc=$((rc ? rc : 1)); }
exit $rc
EOF
)
for n in 1 2; do
    rc=0
    run_in bash -c "$serve" mvp "$root" "$engine" "$work/run$n" "$work" "${WAIT_S:-600}" "${DURATION_S:-60}" \
        "${sides[@]}" || rc=$?
    docker cp -q "$name:$work/run$n" "$out/"
    sed -n "s/.*compass step priced far too low/mvp: run $n: compass step priced far too low/p" "$out/run$n"/*.log >&2
    [ $rc = 0 ] || { echo "mvp: run $n exited $rc, see $out/run$n" >&2; exit $rc; }
done
digests=$(cd "$out" && sha256sum run1/step_table.txt run2/step_table.txt)
echo "$digests"
[ "$(cut -d' ' -f1 <<<"$digests" | uniq | wc -l)" != 1 ] || equal=1
[ "$config" != pd ] || { [ "$equal" = 1 ] && [ "$unhooked" = 0 ]; } || exit 1
