#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# mvp.sh vllm|sglang tp1|tp2|dp2: the engine serving Qwen3-8B under a
# simulated run, in its container with no GPU, every step priced by the step
# roofline: the run's authority and the serve, driven by aiperf under
# compass-harness, twice; then the step tables compared and the engine's
# installed source scanned for clock reads the adapter does not hook.
#
# Runs on the docker host. The container is MVP_CONTAINER (default
# compass_mvp_<engine>), made by mvp_env.sh when absent; one present must
# import compass and compass_harness from this tree. The run file is roofline_nogpu.sh's, from
# roofline_nogpu/mi308x.json and roofline_nogpu/readings.json, for the engine.
#
# Takes MODEL (Qwen3-8B's directory; its config.json and tokenizer are copied
# in, no weights), TRACES (cc-traces-256k's traces.jsonl), SESSIONS (default
# 1), DURATION_S (aiperf's --benchmark-duration, default 60), WAIT_S (seconds
# a server has to start, aiperf has past DURATION_S, and each process to leave
# once aiperf has, default 600) and OUT (default a new temporary directory), which gets each run's
# directory, run1 and run2, and clock_scan.txt.
# Prints MVP_RC=<rc> DIGESTS_EQUAL=<0/1> UNHOOKED_TIME_READS=<n> and exits
# with <rc>: DIGESTS_EQUAL is 1 when both runs wrote the same step table, n is
# clock_scan's count, `?` when the scan did not finish.
set -euo pipefail

equal=0 unhooked=?
trap 'rc=$?; echo "MVP_RC=$rc DIGESTS_EQUAL=$equal UNHOOKED_TIME_READS=$unhooked"; exit $rc' EXIT
# A stopped check is a failed one.
trap "exit 143" TERM INT
engine=${1:-} config=${2:-}
case $engine:$config in
vllm:tp1 | sglang:tp1) width=() dp=1 tp=1 ;;
vllm:tp2) width=(--tensor-parallel-size 2) dp=1 tp=2 ;;
vllm:dp2) width=(--data-parallel-size 2 --api-server-count 1) dp=2 tp=1 ;;
sglang:tp2) width=(--tp-size 2) dp=1 tp=2 ;;
sglang:dp2) width=(--dp-size 2) dp=2 tp=1 ;;
*)
    echo "usage: $0 vllm|sglang tp1|tp2|dp2" >&2
    exit 2
    ;;
esac
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
root=$(cd "$here/../../.." && pwd)
: "${MODEL:?MODEL names Qwen3-8B's directory}" "${TRACES:?TRACES names cc-traces-256k's traces.jsonl}"
out=${OUT:-$(mktemp -d)}
mkdir -p "$out"
name=${MVP_CONTAINER:-compass_mvp_$engine}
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
run_in mkdir "$work/model" "$work/traces"
tar -C "$MODEL" --exclude='*.safetensors' --exclude='*.bin' --exclude='*.pt' --exclude='*.pth' -c . |
    docker exec -i "$name" tar -C "$work/model" -x
head -n "${SESSIONS:-1}" "$TRACES" |
    docker exec -i "$name" awk -v d="$work/traces" '{f = sprintf("%s/%05d.json", d, NR - 1); print > f; close(f)}'

docker exec -i -w / "$name" python3 - "$here/roofline_nogpu/mi308x.json" "$here/roofline_nogpu/readings.json" \
    "$engine" "$dp" "$tp" "$work/run.json" <<'EOF'
import json, sys, tempfile

from compass.cost.artifacts import ArtifactStore, Kind, keyed_platform, machine_platform
from compass.cost.artifacts.naming import Topology, member_name
from compass.cost.spec.fit_device import assumed_entry
from compass.cost.spec.layers import composed, datasheet

template, readings, engine, dp, tp, out = sys.argv[1:]
spec = json.load(open(template))
with tempfile.TemporaryDirectory() as empty:  # no store: the committed copy
    key, document, _, where = assumed_entry(ArtifactStore(empty), "MI355X", "disabled")
machine = composed(datasheet(spec.pop("device")), key, document, source=where)
held = json.load(open(readings))
held["key"] |= keyed_platform(Kind.MEMORY_READINGS, machine_platform(machine))
# The readings are TP1's; each rank of a wider serve takes a copy of them.
(member,) = held["members"].values()
ranks = Topology(dp=int(dp), tp=int(tp)).ranks()
held["members"] = {member_name("readings", rank, "json"): member for rank in ranks}
spec |= {
    "engine": engine,
    # Neither adapter writes a run summary to mark a refused step in.
    "on_refusal": "abort",
    "data_parallel_size": int(dp),
    "machine": machine.echo(),
    "memory_readings": [held | {"law": readings}],
}
json.dump(spec, open(out, "w"), indent=1)
EOF

# One run, in the container: LIB ENGINE DIR WORK WAIT_S DURATION_S WIDTH...
serve=$(
    cat <<'EOF'
set -u
. "$1"
engine=$2 dir=$3 work=$4 wait_s=$5 duration=$6
shift 6
mkdir "$dir" && cd "$dir"
clock=$(compass_held_port) port=$(compass_held_port)
export ATOM_COMPASS_RUN=$dir/run.json ATOM_COMPASS_CLOCK_ENDPOINT=tcp://127.0.0.1:$clock
# The run is one client run: its end is the run's finish, where the step table
# is written and every process leaves.
python3 -c 'import json, sys
run = json.load(open(sys.argv[1]))
run |= {"out_dir": sys.argv[2], "clock_endpoint": sys.argv[3], "client_runs": 1}
json.dump(run, open(sys.argv[2] + "/run.json", "w"))' "$work/run.json" "$dir" "$ATOM_COMPASS_CLOCK_ENDPOINT"
python3 -m compass.tools.authority --compass-run "$ATOM_COMPASS_RUN" \
    --compass-clock-endpoint "$ATOM_COMPASS_CLOCK_ENDPOINT" >auth.log 2>&1 &
auth=$!
# Each server in its own process group, so its workers stop with it. Traces
# outgrow Qwen3-8B's 40960 tokens of context.
if [ "$engine" = vllm ]; then
    VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 setsid vllm serve "$work/model" --host 127.0.0.1 --port "$port" \
        --worker-cls compass.engines.vllm.runner.Worker --enforce-eager --attention-backend ROCM_ATTN \
        --max-model-len 262144 "$@" >server.log 2>&1 &
else
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 SGLANG_TIMEOUT_KEEP_ALIVE=1000000 setsid python3 -m sglang.launch_server \
        --model-path "$work/model" --host 127.0.0.1 --port "$port" --skip-server-warmup \
        --context-length 262144 "$@" >server.log 2>&1 &
fi
server=$!
trap 'kill -- -$server $auth >>kill.log 2>&1' EXIT
# waited PID S: PID has left within S seconds.
waited() { for ((i = 0; i < $2; i++)); do kill -0 "$1" >>kill.log 2>&1 || return 0; sleep 1; done; return 1; }
for ((i = 0; i < wait_s; i++)); do
    grep -q "Application startup complete" server.log && break
    kill -0 $server >>kill.log 2>&1 || break
    sleep 1
done
grep -q "Application startup complete" server.log || { echo "mvp: no server in $dir after $i s" >&2; exit 1; }
# aiperf reads the tokenizer from the model directory, which it refuses offline.
(unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    AIPERF_DATASET_MMAP_BASE_PATH=$dir AIPERF_RECORD_STRIP_PAYLOAD_BYTES=true exec timeout "$((wait_s + duration))" \
        python3 -m aiperf profile --url "127.0.0.1:$port" --model "$work/model" --tokenizer "$work/model" \
        --input-file "$work/traces" --artifact-dir "$dir/artifacts" --export-level raw \
        --endpoint-type chat --custom-dataset-type weka_trace --concurrency 1 --benchmark-duration "$duration" \
        --random-seed 20260707 --scenario inferencex-agentx-mvp --unsafe-override --streaming \
        --use-server-token-count --extra-inputs ignore_eos:true --no-server-metrics --no-gpu-telemetry \
        --ui none --trajectory-start-min-ratio 0 --trajectory-start-max-ratio 0) >aiperf.log 2>&1
rc=$?
waited $server "$wait_s" || { echo "mvp: the server in $dir is up $wait_s s after aiperf" >&2; exit 1; }
wait $server || rc=$((rc ? rc : $?))
waited $auth "$wait_s" || { echo "mvp: the authority in $dir is up $wait_s s after aiperf" >&2; exit 1; }
wait $auth || rc=$((rc ? rc : $?))
[ -f step_table.txt ] || { echo "mvp: no step table in $dir" >&2; rc=$((rc ? rc : 1)); }
exit $rc
EOF
)
for n in 1 2; do
    rc=0
    run_in bash -c "$serve" serve "$root/scripts/compass/_lib.sh" "$engine" "$work/run$n" "$work" "${WAIT_S:-600}" "${DURATION_S:-60}" \
        "${width[@]}" || rc=$?
    docker cp -q "$name:$work/run$n" "$out/"
    [ $rc = 0 ] || { echo "mvp: run $n exited $rc, see $out/run$n" >&2; exit $rc; }
done
digests=$(cd "$out" && sha256sum run1/step_table.txt run2/step_table.txt)
echo "$digests"
[ "$(cut -d' ' -f1 <<<"$digests" | uniq | wc -l)" != 1 ] || equal=1
