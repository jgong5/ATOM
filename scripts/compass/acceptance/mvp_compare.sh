#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# mvp_compare.sh vllm|sglang tp1|tp2|dp2|pd [tp1|tp2|dp2|dp1dp2]: mvp.sh's
# simulated run of the engine serving Qwen3-8B, then the same serve for real on
# the GPUs GPUS names, with the same image, engine flags and aiperf workload;
# their TTFT p90, TPOT p90 and throughputs printed side by side. No threshold.
#
# `pd` compares mvp.sh's prefill and decode servers behind atomesh, at the
# layout the third argument names, or at the four in turn, each printing its own
# table and line. It takes mvp.sh's ATOMESH, and the real vLLM pair moves its KV by
# RDMA over the host's NICs, the SGLang pair between its GPUs.
#
# MVP_SERVER_ARGS, a word list, is added to the real servers' flags alone: what
# this host needs to serve, such as a KV pool its NIC can register.
#
# Runs on the docker host of an MI308X node. The simulated side is mvp.sh's
# run1, in MVP_CONTAINER (default compass_mvp_<engine>), with no GPU. The real
# side runs in MVP_GPU_CONTAINER (default <MVP_CONTAINER>_gpu, or
# <MVP_CONTAINER>_pd_gpu for pd), made by mvp_env.sh with the GPUs, MODEL and
# MVP_RUN_ARGS, a word list for `docker run`, when absent; compass and
# compass-harness are uninstalled from it, so neither the engine nor aiperf
# loads them and aiperf runs on the wall clock.
#
# Takes mvp.sh's MODEL (here with its weights, and a config.json whose rope
# covers 262144 positions, as YaRN at factor 8 does), TRACES, SESSIONS, DURATION_S,
# WAIT_S and OUT, and GPUS (the real serve's HIP_VISIBLE_DEVICES, as many as
# the config's width; for pd prefill's, then decode's). OUT gets sim (mvp.sh's
# OUT) and real (the real run's directory). Prints the table, then
# MVP_COMPARE_RC=<rc>, exiting with <rc>.
set -euo pipefail

trap 'rc=$?; echo "MVP_COMPARE_RC=$rc"; exit $rc' EXIT
# A stopped comparison is a failed one.
trap "exit 143" TERM INT
engine=${1:-} config=${2:-} layout=${3:-}
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
root=$(cd "$here/../../.." && pwd)
. "$here/mvp_serve.sh"
usage_pd='|pd [tp1|tp2|dp2|dp1dp2]'
# The width of each server: prefill's and decode's under pd.
sides=("$config") kind=gpu pair_args=
if [ "$config" = pd ]; then
    case $layout in
    dp1dp2) sides=(tp1 dp2) ;;
    '') sides=(tp2 tp2) ;; # all four: as many GPUs as the widest takes
    *) sides=("$layout" "$layout") ;;
    esac
    : "${ATOMESH:?ATOMESH names an atomesh executable on this host}"
    kind=pd_gpu
    pair_args="--network host --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --device /dev/infiniband"
fi
cards=0
for side in "${sides[@]}"; do
    mvp_width "$engine" "$side"
    cards=$((cards + dp * tp))
done
: "${MODEL:?MODEL names Qwen3-8B's directory, weights included}" "${TRACES:?TRACES names cc-traces-256k's traces.jsonl}"
: "${GPUS:?GPUS names the GPUs of the real serve, as HIP_VISIBLE_DEVICES}"
IFS=, read -ra held <<<"$GPUS"
((${#held[@]} >= cards)) || { echo "mvp_compare: $config${layout:+ $layout} takes $cards GPUs, and GPUS names ${#held[@]}" >&2; exit 2; }
model=$(readlink -f -- "$MODEL")
out=${OUT:-$(mktemp -d)}
mkdir -p "$out"
if [ "$config" = pd ] && [ -z "$layout" ]; then
    trap - EXIT # each layout prints its own line
    rc=0
    for layout in tp1 tp2 dp2 dp1dp2; do
        echo "mvp_compare: $engine pd $layout"
        OUT=$out/$layout "$here/mvp_compare.sh" "$engine" pd "$layout" || rc=1
    done
    exit $rc
fi
name=${MVP_CONTAINER:-compass_mvp_$engine}
gpu=${MVP_GPU_CONTAINER:-${name}_$kind}
run_in() { docker exec -w / "$gpu" "$@"; }

[ -n "$(docker ps -aq --filter "name=^${gpu}\$")" ] ||
    MVP_CONTAINER=$gpu MVP_RUN_ARGS="--device /dev/kfd --device /dev/dri --group-add video --ulimit core=0 -v $model:$model:ro $pair_args ${MVP_RUN_ARGS:-}" \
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

MVP_CONTAINER=$name OUT=$out/sim "$here/mvp.sh" "$engine" "$config" "$layout"
sim=$out/sim/run1/artifacts/profile_export_aiperf.json

work=$(run_in mktemp -d /tmp/compass_mvp_real.XXXXXX)
# A docker exec stopped leaves its processes running: every one of this run
# names its directory.
trap 'rc=$?; run_in pkill -f "$work" || true; run_in rm -rf "$work"; echo "MVP_COMPARE_RC=$rc"; exit $rc' EXIT
run_in mkdir "$work/traces"
head -n "${SESSIONS:-1}" "$TRACES" |
    docker exec -i "$gpu" awk -v d="$work/traces" '{f = sprintf("%s/%05d.json", d, NR - 1); print > f; close(f)}'
docker cp -q "$sim" "$gpu:$work/sim.json"
[ "$config" != pd ] || docker cp -q -L "$ATOMESH" "$gpu:$work/atomesh"

# The real run, in the container: ROOT ENGINE DIR MODEL WORK WAIT_S
# DURATION_S GPUS CONFIG, or PREFILL_CONFIG DECODE_CONFIG for a pair behind
# atomesh; mvp.sh's, without the authority and the worker.
serve=$(
    cat <<'EOF'
set -u
. "$1/scripts/compass/_lib.sh"
. "$1/scripts/compass/acceptance/mvp_serve.sh"
engine=$2 dir=$3 model=$4 work=$5 wait_s=$6 duration=$7
IFS=, read -ra gpus <<<"$8"
shift 8
mkdir "$dir" && cd "$dir"
port=$(compass_held_port)
servers=(server) ports=("$port") ranks=1 workers=()
(($# == 1)) || { servers=(prefill decode) ports=("$(compass_held_port)" "$(compass_held_port)"); }
declare -A pid dps
stop() {
    for s in "${servers[@]}"; do kill -- "-${pid[$s]}"; done
    kill ${pid[router]:-}
} >>kill.log 2>&1
trap stop EXIT
# SGLang copies a prefill's inputs by a Triton kernel built for each kind of token
# count, batch size (1, a multiple of 16, neither) and KV slot offset (even, odd) at
# its first use. Which ones a warm-up meets depends on how requests batch, so all are
# built here, into the disk cache the servers read.
[ "$engine" != sglang ] || HIP_VISIBLE_DEVICES=${gpus[0]} python3 -c 'from itertools import product
import torch
from sglang.kernels.ops.memory.small_copy import try_small_copy
def zeros(n): return torch.zeros(n, dtype=torch.int64, device="cuda")
for tokens, batch, slot in product((1, 64, 65), (1, 2, 16), (0, 1)):
    sizes = [tokens] * 3 + [batch] * 2
    srcs = [zeros(n) for n in sizes]
    srcs[2] = zeros(slot + tokens)[slot:]
    assert try_small_copy([zeros(n) for n in sizes], srcs), (tokens, batch, slot)' >small_copy.log 2>&1 ||
    { echo "mvp_compare: building SGLang's input-copy kernels failed, see small_copy.log in $dir" >&2; exit 1; }
for i in "${!servers[@]}"; do
    s=${servers[i]} side=()
    mvp_width "$engine" "${@:i+1:1}"
    (($# == 1)) || mvp_side "$engine" "$s" "${ports[i]}"
    # SGLang's default decode pool leaves an MI308X too little for the attention
    # workspace it sizes by requests times context: at TP2 it runs out of memory.
    [ "$engine $s" != "sglang decode" ] || side+=(--mem-fraction-static 0.75)
    # HIP opens another process's memory only in a process that sees more GPUs than
    # that memory's GPU index there, and SGLang's prefill opens decode's KV pools: a
    # DP1 prefill of a DP2 decode sees decode's GPUs after its own, and computes on its own.
    seen=$((dp * tp))
    [ "$engine $s $*" != "sglang prefill tp1 dp2" ] || seen=${#gpus[@]}
    # The GPUs of the next server follow this one's.
    mine=$(IFS=,; echo "${gpus[*]:0:seen}") gpus=("${gpus[@]:dp * tp}")
    # shellcheck disable=SC2086 # MVP_SERVER_ARGS is a word list
    HIP_VISIBLE_DEVICES=$mine mvp_server "$engine" "$model" "${ports[i]}" "${side[@]}" "${width[@]}" \
        $MVP_SERVER_ARGS >"$s.log" 2>&1 &
    pid[$s]=$! dps[$s]=$dp ranks=$((dp > ranks ? dp : ranks))
done
serving() { for late in "${servers[@]}"; do grep -q "Application startup complete" "$late.log" || return 1; done; }
mvp_up "$wait_s" serving "${servers[@]}" || exit 1
if (($# == 2)); then
    mvp_router_flags "$engine"
    mvp_router "$work/atomesh" "$port" --prometheus-port "$(compass_held_port)" >router.log 2>&1 &
    pid[router]=$! late=router
    routing() { curl -sf --max-time 10 "http://127.0.0.1:$port/v1/models" >>kill.log 2>&1; }
    mvp_up "$wait_s" routing router "${servers[@]}" || exit 1
fi
# warm ADDRESS MODEL RANKS SECONDS PASS: sends the server at ADDRESS each prompt once for
# each of its RANKS DP ranks, which take them in turn. SGLang builds one attention
# kernel at the first prefill of many tokens and one at the first of a single
# token, as the repeated prompt leaves. The Triton kernels that copy the indices of
# a prefill's KV slots build once for slots at an even place in the free list and
# once at an odd one, where 65 prompt tokens and 9 new ones, the last without a
# slot, put the second prompt. A prefill server has no new ones, and takes a prompt
# twice where decode has two ranks, which leaves an even place: "warm" grows by 3
# tokens a pass, so that a later pass copies new tokens from an odd one. No chat
# prompt starts with these. A chat request takes top_k and top_p from the model's
# generation_config.json, and the first to set them loads PyTorch's sort, clamp, min,
# max, bitwise and scatter kernels: these are the values of Qwen3-8B, the one model
# served here.
# SGLang copies a prefill's inputs by another kernel once a chunk passes 8192 tokens.
# A vLLM pair's attention builds one kernel for prompts of 256 tokens or more, and past 512
# tokens of context one for each count of segments, 8 to 128, it splits the context
# into: a decode more the longer its context, here 16, 32, 64 and 128, and a prefill
# fewer the more tokens its cached prefix leaves, here 5, 10, 20, 40, 80 and 176. A
# single vLLM server runs another attention, whose one kernel any of these builds.
warm() {
    local prompt prompts=("warm $((64 + 3 * $5))" "heat 64" "heat 64")
    if [ "$engine" = sglang ]; then prompts+=("heat 10200"); else prompts+=("heat "{600,1200,3000,6016,6020,6025,6035,6055,6095,6255}); fi
    for prompt in "${prompts[@]}"; do
        curl -sSf --fail-early -m "$4" "http://$1/v1/completions?[1-$3]" -H "Content-Type: application/json" \
            -d "{\"model\": \"$2\", \"prompt\": \"$(printf "${prompt% *} %.0s" $(seq "${prompt#* }"))\", \"max_tokens\": 9, \"top_k\": 20, \"top_p\": 0.95}" || return
    done
}
# warmed: whether every rank took the prompts of warm: each rank of the one SGLang
# server or its prefill, by its log, the long one, one again, and new tokens from an
# even and from an odd place of its free list; and each vLLM server, by its
# count of prompt tokens, in one pass: warm's come to 47506 at the first and to 3 more
# at each later one. A sum over passes could hide a prompt a rank never took. An SGLang
# prefill takes them at random, not in turn: its rank comes from the bootstrap room,
# which atomesh draws.
warmed() {
    local i rc=0
    if [ "$engine" = sglang ]; then
        awk -v ranks="${dps[${servers[0]}]}" -v decoded=$(($# == 1 ? 8 : 0)) '/Prefill batch/ {
            rank = match($0, / DP[0-9]+/) ? substr($0, RSTART, RLENGTH) : ""
            match($0, /#new-token: [0-9]+/)
            new = substr($0, RSTART + 12, RLENGTH - 12) + 0
            if (new > 1 && new <= 8192 && new % 16) at[rank, place[rank] % 2] = 1
            place[rank] += new + decoded
            again[rank] += new == 1
            long[rank] += new > 8192
        } END { for (rank in place) n += ((rank, 0) in at) && ((rank, 1) in at) && again[rank] && long[rank]; exit n < ranks }' "${servers[0]}.log"
        return
    fi
    for i in "${!servers[@]}"; do
        # Every server is read after every pass, so that a rank's last two lines are one pass apart.
        curl -sf -m 10 --retry 5 "http://127.0.0.1:${ports[i]}/metrics" | grep '^vllm:prompt_tokens_total' >>"${servers[i]}.tokens" ||
            { echo "mvp_compare: ${servers[i]} gave no count of prompt tokens, see its log in $dir" >&2; exit 1; }
        awk -v ranks="${dps[${servers[i]}]}" '{ gain[$1] = $2 - last[$1]; last[$1] = $2; pass[$1]++ }
            END { for (rank in gain) n += gain[rank] >= 47503 + 3 * pass[rank]; exit n < ranks }' "${servers[i]}.tokens" || rc=1
    done
    return $rc
}
waited() { for ((i = 0; i < $2; i++)); do kill -0 "$1" >>kill.log 2>&1 || return 0; sleep 1; done; return 1; }
for ((i = 0; i < 20; i++)); do
    warm "127.0.0.1:$port" "$model" "$ranks" "$wait_s" "$i" >>warm.log 2>&1 ||
        { echo "mvp_compare: the warm-up failed, see warm.log and the logs of ${servers[*]} in $dir" >&2; exit 1; }
    ! warmed "$@" || break
done
((i < 20)) || { echo "mvp_compare: the warm-up did not reach every rank, see the logs of ${servers[*]} in $dir" >&2; exit 1; }
# The services aiperf starts must be children of its CLI process, which the
# default start method of Python 3.14 (forkserver) breaks; compass-harness sets
# fork in a simulated run. aiperf marks each session's first turn with a digest of
# its benchmark id: this one is compass_harness.timesource.fixed_uuid4's, so that both
# sides send the same prompts.
mvp_aiperf "$model" "$port" "$work/traces" "$dir" "$wait_s" "$duration" python3 -c 'import multiprocessing, sys, uuid
multiprocessing.set_start_method("fork")
import aiperf.cli_runner
from aiperf.cli import app
aiperf.cli_runner.uuid4 = lambda: uuid.UUID(int=0)
sys.argv[0] = "aiperf"
app()' >aiperf.log 2>&1
rc=$?
stop
for s in "${!pid[@]}"; do
    waited "${pid[$s]}" "$wait_s" || { echo "mvp_compare: $s in $dir is up $wait_s s after it was stopped" >&2; exit 1; }
done
exit $rc
EOF
)
rc=0
run_in env MVP_SERVER_ARGS="${MVP_SERVER_ARGS:-}" bash -c "$serve" serve "$root" \
    "$engine" "$work/run" "$model" "$work" "${WAIT_S:-600}" "${DURATION_S:-60}" "$GPUS" "${sides[@]}" || rc=$?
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
