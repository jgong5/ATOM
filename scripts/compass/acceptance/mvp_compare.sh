#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# mvp_compare.sh vllm|sglang tp1|tp2|dp2|pd [tp1|tp2|dp2|dp1dp2]: mvp.sh's
# simulated run of the engine serving Qwen3-8B, then the same serve for real on
# the GPUs GPUS names, with the same image, engine flags and aiperf workload;
# their TTFT p90, TPOT p90 and throughputs printed side by side.
#
# `pd` compares mvp.sh's prefill and decode servers behind atomesh, at the
# layout the third argument names, or at the four in turn, each printing its own
# table and line. It takes mvp.sh's ATOMESH, and the real vLLM pair moves its KV by
# RDMA over the host's NICs, the SGLang pair between its GPUs.
#
# `tp1` takes mvp.sh's LAWS. The real serve's card must then read the PTL state of the
# step law's key, and a warning names both nodes where it is not the card the laws were
# recorded on. Each metric's error is printed beside its bar, 10%, and one past it, or NaN, exits 3.
# SGLang then serves mvp.sh's closed loops too, each compared by itself; the real serve
# runs them once more, uncounted, before aiperf. SIM, an earlier OUT/sim of the same laws
# and load, is compared in place of a new run, so that one run meets several real serves.
# Without LAWS there is no threshold.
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
    default*) sides=('') ;; # no pair starts by default: mvp_width's usage line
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
[ -z "${LAWS:-}" ] || [ "$config" = tp1 ] || { echo "mvp_compare: LAWS are of tp1, not of $config" >&2; exit 2; }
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

[ -z "${LAWS:-}" ] || { rocm=$(readlink -f /opt/rocm); pair_args="-v $rocm:$rocm:ro"; }
# shellcheck disable=SC2086 # pair_args is a word list
mvp_gpu "$engine" "$gpu" "$model" $pair_args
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

[ -z "${LAWS:-}" ] || mvp_smi "$gpu" python3 "$here/vllm_laws.py" check "$GPUS" "$(hostname)" <"$LAWS/step_linear.json"
if [ -n "${SIM:-}" ]; then
    cp -a "$SIM" "$out/sim"
else
    MVP_CONTAINER=$name OUT=$out/sim "$here/mvp.sh" "$engine" "$config" "$layout"
fi
sim=$out/sim/run1/artifacts/profile_export_aiperf.json

work=$(run_in mktemp -d /tmp/compass_mvp_real.XXXXXX)
# A docker exec stopped leaves its processes running: every one of this run
# names its directory.
trap 'rc=$?; run_in pkill -f "$work" || true; run_in rm -rf "$work"; echo "MVP_COMPARE_RC=$rc"; exit $rc' EXIT
run_in mkdir "$work/traces"
head -n "${SESSIONS:-1}" "$TRACES" |
    docker exec -i "$gpu" awk -v d="$work/traces" '{f = sprintf("%s/%05d.json", d, NR - 1); print > f; close(f)}'
docker cp -q "$sim" "$gpu:$work/sim.json"
streams=()
if [ "$engine" = sglang ] && [ -n "${LAWS:-}" ]; then
    docker cp -q "$out/sim/run1/streams.jsonl" "$gpu:$work/streams.jsonl"
    streams=("$work/streams.jsonl" "$work/run/streams.jsonl")
fi
[ "$config" != pd ] || docker cp -q -L "$ATOMESH" "$gpu:$work/atomesh"

# The real run, in the container: ROOT ENGINE DIR MODEL WORK WAIT_S
# DURATION_S GPUS CONFIG, or PREFILL_CONFIG DECODE_CONFIG for a pair behind
# atomesh; mvp.sh's, without the authority and the worker.
serve=$(
    cat <<'EOF'
set -u
. "$1/scripts/compass/_lib.sh"
. "$1/scripts/compass/acceptance/mvp_serve.sh"
root=$1 engine=$2 dir=$3 model=$4 work=$5 wait_s=$6 duration=$7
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
mvp_small_copy "$engine" "${gpus[0]}"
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
mvp_warm "$@"
loops=0
[ "$engine" != sglang ] || [ -z "$LAWS" ] || loops=1
((loops == 0)) || mvp_loops "$model" "$port" 0 warm.jsonl >loops.log 2>&1 ||
    { echo "mvp_compare: the loops before the load failed, see loops.log in $dir" >&2; exit 1; }
mvp_aiperf "$model" "$port" "$work/traces" "$dir" "$wait_s" "$duration" python3 -c "$COMPASS_REAL_AIPERF" \
    "$root/compass_harness/compass_harness/session_ids.py" >aiperf.log 2>&1
rc=$?
((loops == 0 || rc)) || mvp_loops "$model" "$port" 1 streams.jsonl >>loops.log 2>&1 ||
    { rc=$?; echo "mvp_compare: the loops exited $rc, see loops.log in $dir" >&2; }
# vLLM logs a step only once a later one has run: one more request, after the load's.
[ "$engine" != vllm ] || [ -z "$LAWS" ] || curl -sSf -m "$wait_s" "http://127.0.0.1:$port/v1/completions" -H "Content-Type: application/json" \
    -d "{\"model\": \"$model\", \"prompt\": \"last\", \"max_tokens\": 9}" >>warm.log 2>&1 || rc=1
stop
for s in "${!pid[@]}"; do
    waited "${pid[$s]}" "$wait_s" || { echo "mvp_compare: $s in $dir is up $wait_s s after it was stopped" >&2; exit 1; }
done
exit $rc
EOF
)
rc=0
run_in env LAWS="${LAWS:-}" MVP_SERVER_ARGS="${MVP_SERVER_ARGS:-}" bash -c "$serve" serve "$root" \
    "$engine" "$work/run" "$model" "$work" "${WAIT_S:-600}" "${DURATION_S:-60}" "$GPUS" "${sides[@]}" || rc=$?
docker cp -q "$gpu:$work/run" "$out/real"
[ $rc = 0 ] || { echo "mvp_compare: the real run exited $rc, see $out/real" >&2; exit $rc; }

# The metrics compass.tools.validate.runs grades (END_TO_END); a stat missing
# from either export, or a failed request on either side, fails the comparison.
docker exec -i -w / -e PYTHONPATH="$here" "$gpu" python3 - "$work/sim.json" "$work/run/artifacts/profile_export_aiperf.json" \
    "${LAWS:+0.1}" "${streams[@]}" <<'EOF'
import json, sys

END_TO_END = {
    "ttft p90": ("time_to_first_token", "p90"),
    "tpot p90": ("inter_token_latency", "p90"),
    "request throughput": ("request_throughput", "avg"),
    "output token throughput": ("output_token_throughput", "avg"),
}
sim, real = (json.load(open(path)) for path in sys.argv[1:3])
bar, missed = float(sys.argv[3] or 0), []
loads = {"": [[side[key][stat] for key, stat in END_TO_END.values()] for side in (sim, real)]}
if sys.argv[4:]:
    from sglang_laws import metrics, streams

    asked, ran = map(streams, sys.argv[4:])
    if {load: {*turns} for load, turns in asked.items()} != {load: {*turns} for load, turns in ran.items()}:
        sys.exit("mvp_compare: the two sides' loops did not ask the same")
    counts = [side["request_count"]["avg"] for side in (sim, real)]
    loads = {f"conversation, turns finished: {counts[0]:.0f} simulated, {counts[1]:.0f} real": loads[""]}
    loads |= {f"{load}, {len(turns)} requests": [metrics(asked[load]), metrics(turns)] for load, turns in ran.items()}
print(f"{'metric':<24} {'simulated':>12} {'real':>12}  unit" + (f"; error, bar {bar:.0%}" if bar else ""))
for load, sides in loads.items():
    if load:
        print(load)
    for (name, (key, _)), ours, theirs in zip(END_TO_END.items(), *sides):
        row = f"{name:<24} {ours:>12.4g} {theirs:>12.4g}  {real[key].get('unit', '')}"
        if bar:
            error = ours / theirs - 1
            past = not abs(error) <= bar  # a NaN error is past it too
            missed += [name] * past
            row += f"; {error:+.1%}" + ", past it" * past
        print(row)
errors = {side: n for side, export in (("simulated", sim), ("real", real))
          if (n := export.get("error_request_count", {}).get("avg"))}
if errors:
    sys.exit(f"mvp_compare: requests failed, by side: {errors}")
sys.exit(3 if missed else 0)
EOF
