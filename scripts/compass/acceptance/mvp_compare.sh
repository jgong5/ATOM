#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# mvp_compare.sh vllm|sglang tp1|tp2|dp2: mvp.sh's simulated run of the engine
# serving Qwen3-8B, then the same serve for real on the GPUs GPUS names, with
# the same image, engine flags and aiperf workload; their TTFT p90, TPOT p90
# and throughputs printed side by side. No threshold.
#
# Runs on the docker host of an MI308X node. The simulated side is mvp.sh's
# run1, in MVP_CONTAINER (default compass_mvp_<engine>), with no GPU. The real
# side runs in MVP_GPU_CONTAINER (default <MVP_CONTAINER>_gpu), made by
# mvp_env.sh with the GPUs and MODEL mounted when absent; compass and
# compass-harness are uninstalled from it, so neither the engine nor aiperf
# loads them and aiperf runs on the wall clock.
#
# Takes mvp.sh's MODEL (here with its weights, and a config.json whose rope
# covers 262144 positions, as YaRN at factor 8 does), TRACES, SESSIONS, DURATION_S,
# WAIT_S and OUT, and GPUS (the real serve's HIP_VISIBLE_DEVICES, as many as
# the config's width). OUT gets sim (mvp.sh's OUT) and real (the real run's
# directory). Prints the table, then MVP_COMPARE_RC=<rc>, exiting with <rc>.
set -euo pipefail

trap 'rc=$?; echo "MVP_COMPARE_RC=$rc"; exit $rc' EXIT
# A stopped comparison is a failed one.
trap "exit 143" TERM INT
engine=${1:-} config=${2:-}
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
root=$(cd "$here/../../.." && pwd)
. "$here/mvp_serve.sh"
mvp_width "$engine" "$config"
: "${MODEL:?MODEL names Qwen3-8B's directory, weights included}" "${TRACES:?TRACES names cc-traces-256k's traces.jsonl}"
: "${GPUS:?GPUS names the GPUs of the real serve, as HIP_VISIBLE_DEVICES}"
model=$(readlink -f -- "$MODEL")
out=${OUT:-$(mktemp -d)}
mkdir -p "$out"
name=${MVP_CONTAINER:-compass_mvp_$engine}
gpu=${MVP_GPU_CONTAINER:-${name}_gpu}
run_in() { docker exec -w / "$gpu" "$@"; }

[ -n "$(docker ps -aq --filter "name=^${gpu}\$")" ] ||
    MVP_CONTAINER=$gpu MVP_RUN_ARGS="--device /dev/kfd --device /dev/dri --group-add video --ulimit core=0 -v $model:$model:ro" \
        "$here/mvp_env.sh" "$engine"
run_in python3 -m pip uninstall -q -y compass-harness compass-sim
run_in python3 -c 'import importlib.util as u, sys; sys.exit(u.find_spec("compass") is not None or u.find_spec("compass_harness") is not None)' ||
    { echo "mvp_compare: $gpu still imports compass" >&2; exit 92; }
# Both servers take mvp_context tokens; past the positions its rope covers, a real
# forward reads outside the rotary cache and faults the GPU.
run_in python3 -c 'import json, sys
c = json.load(open(sys.argv[1] + "/config.json"))
r = c.get("rope_scaling") or {}
sys.exit(r.get("factor", 1) * r.get("original_max_position_embeddings", c["max_position_embeddings"]) < int(sys.argv[2]))' "$model" "$mvp_context" ||
    { echo "mvp_compare: the rope in $model/config.json covers fewer than $mvp_context positions" >&2; exit 2; }

MVP_CONTAINER=$name OUT=$out/sim "$here/mvp.sh" "$engine" "$config"
sim=$out/sim/run1/artifacts/profile_export_aiperf.json

work=$(run_in mktemp -d /tmp/compass_mvp_real.XXXXXX)
# A docker exec stopped leaves its processes running: every one of this run
# names its directory.
trap 'rc=$?; run_in pkill -f "$work" || true; run_in rm -rf "$work"; echo "MVP_COMPARE_RC=$rc"; exit $rc' EXIT
run_in mkdir "$work/traces"
head -n "${SESSIONS:-1}" "$TRACES" |
    docker exec -i "$gpu" awk -v d="$work/traces" '{f = sprintf("%s/%05d.json", d, NR - 1); print > f; close(f)}'
docker cp -q "$sim" "$gpu:$work/sim.json"

# The real run, in the container: ROOT ENGINE DIR MODEL WORK WAIT_S
# DURATION_S DP WIDTH...; mvp.sh's, without the authority and the worker.
serve=$(
    cat <<'EOF'
set -u
. "$1/scripts/compass/_lib.sh"
. "$1/scripts/compass/acceptance/mvp_serve.sh"
engine=$2 dir=$3 model=$4 work=$5 wait_s=$6 duration=$7 dp=$8
shift 8
mkdir "$dir" && cd "$dir"
port=$(compass_held_port)
mvp_server "$engine" "$model" "$port" "$@" >server.log 2>&1 &
server=$!
trap 'kill -- -$server >>kill.log 2>&1' EXIT
# warm ADDRESS MODEL RANKS SECONDS: sends the server at ADDRESS three requests for
# each of its RANKS DP ranks, which take them in turn. SGLang builds one attention
# kernel at the first prefill of many tokens and one at the first of a single
# token, as the repeated prompt leaves. The Triton kernels that copy the indices of
# a prefill's KV slots build once for slots at an even place in the free list and
# once at an odd one, where 65 prompt tokens and 9 new ones, the last without a
# slot, put the second prompt. No chat prompt starts with these. A chat request
# takes top_k and top_p from the model's generation_config.json, and the first to
# set them loads PyTorch's sort, clamp, min, max, bitwise and scatter kernels:
# these are the values of Qwen3-8B, the one model served here.
warm() {
    local word
    for word in warm heat heat; do
        curl -sSf --fail-early -m "$4" "http://$1/v1/completions?[1-$3]" -H "Content-Type: application/json" \
            -d "{\"model\": \"$2\", \"prompt\": \"$(printf "$word %.0s" {1..64})\", \"max_tokens\": 9, \"top_k\": 20, \"top_p\": 0.95}" || return
    done
}
waited() { for ((i = 0; i < $2; i++)); do kill -0 "$1" >>kill.log 2>&1 || return 0; sleep 1; done; return 1; }
for ((i = 0; i < wait_s; i++)); do
    grep -q "Application startup complete" server.log && break
    kill -0 $server >>kill.log 2>&1 || break
    sleep 1
done
grep -q "Application startup complete" server.log || { echo "mvp_compare: no server in $dir after $i s" >&2; exit 1; }
[ "$engine" = vllm ] || warm "127.0.0.1:$port" "$model" "$dp" "$wait_s" >warm.log 2>&1 ||
    { echo "mvp_compare: the warm-up failed, see warm.log and server.log in $dir" >&2; exit 1; }
# The services aiperf starts must be children of its CLI process, which the
# default start method of Python 3.14 (forkserver) breaks; compass-harness sets
# fork in a simulated run.
mvp_aiperf "$model" "$port" "$work/traces" "$dir" "$wait_s" "$duration" python3 -c 'import multiprocessing, sys
multiprocessing.set_start_method("fork")
from aiperf.cli import app
sys.argv[0] = "aiperf"
app()' >aiperf.log 2>&1
rc=$?
kill -- -$server >>kill.log 2>&1
waited $server "$wait_s" || { echo "mvp_compare: the server in $dir is up $wait_s s after it was stopped" >&2; exit 1; }
exit $rc
EOF
)
rc=0
docker exec -w / -e HIP_VISIBLE_DEVICES="$GPUS" "$gpu" bash -c "$serve" serve "$root" \
    "$engine" "$work/run" "$model" "$work" "${WAIT_S:-600}" "${DURATION_S:-60}" "$dp" "${width[@]}" || rc=$?
docker cp -q "$gpu:$work/run" "$out/real"
[ $rc = 0 ] || { echo "mvp_compare: the real run exited $rc, see $out/real" >&2; exit $rc; }

# The metrics compass.tools.validate.runs grades (END_TO_END); a stat missing
# from either export, or a failed request on either side, fails the comparison.
docker exec -i -w / "$gpu" python3 - "$work/sim.json" "$work/run/artifacts/profile_export_aiperf.json" <<'EOF'
import json, sys

END_TO_END = {
    "ttft p90": ("time_to_first_token", "p90"),
    "tpot p90": ("inter_token_latency", "p90"),
    "request throughput": ("request_throughput", "avg"),
    "output token throughput": ("output_token_throughput", "avg"),
}
sim, real = (json.load(open(path)) for path in sys.argv[1:])
print(f"{'metric':<24} {'simulated':>12} {'real':>12}  unit")
for name, (key, stat) in END_TO_END.items():
    print(f"{name:<24} {sim[key][stat]:>12.4g} {real[key][stat]:>12.4g}  {real[key].get('unit', '')}")
errors = {side: n for side, export in (("simulated", sim), ("real", real))
          if (n := export.get("error_request_count", {}).get("avg"))}
if errors:
    sys.exit(f"mvp_compare: requests failed, by side: {errors}")
EOF
