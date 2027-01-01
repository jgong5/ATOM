#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# vllm_laws.sh [tp1|tp2|dp2|pd] [STAGE...]: fits vLLM's step law and host law at a layout,
# TP1 where none is named, on MI308X cards, compares a run they price with a real serve on
# the same cards, and splits the gap. `pd` is a TP1 prefill server and a TP1 decode server behind
# atomesh, whose KV goes by xGMI, and fits a pair of laws for each.
# The stages, all of them in this order when none is named:
#   record     a recorded serve (compass.engines.vllm.record) of vllm_laws.py's load at each
#              seed of the word list SEEDS, default "6588 7588"; a DP rank adds its number
#   operators  a layer's matrix products and a decode step's, timed alone on a card of each side
#   fit        both laws, once, on the recordings of all of SEEDS, and their held-out errors
#              and elapsed-time check
#   tokenizer  the tokenizer, the block hash and the API server's intake of a request, timed on
#              this host's CPUs, into the host law
#   compare    mvp_compare.sh vllm at the layout under them
#   split      its gap, by where the seconds are
#
# Runs on the docker host of the cards' node, whose /opt/rocm it mounts. Takes
# mvp_compare.sh's MODEL, TRACES, ATOMESH, DURATION_S, WAIT_S, MVP_CONTAINER and MVP_RUN_ARGS, and:
# GPUS, the cards, the prefill server's first, as HIP_VISIBLE_DEVICES, which no other process may use from the
# first stage to the last; and OUT, which a later stage reads the earlier ones' results
# from: record-<seed>, operators, laws (mvp_compare.sh's LAWS), compare (its OUT), card.json,
# host.jsonl, tokenizer_host.jsonl and each stage's log. The recorded serve, the operators
# and the fit run in <MVP_CONTAINER>_rec, made by mvp_env.sh when absent, with OUT mounted;
# mvp_compare.sh takes compass out of the container of its real serve, which mounts OUT too.
# Prints VLLM_LAWS_RC=<rc> and exits with <rc>, mvp_compare.sh's 3 past its bar.
set -euo pipefail

trap 'rc=$?; echo "VLLM_LAWS_RC=$rc"; exit $rc' EXIT
trap "exit 143" TERM INT
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
root=$(cd "$here/../../.." && pwd)
. "$here/mvp_serve.sh"
stages="record operators fit tokenizer compare split"
config=tp1 cards=2 sides=("")
[[ ${1:-} != @(tp1|tp2|dp2|pd) ]] || { config=$1; shift; }
[ "$config" != tp1 ] || cards=1
[ "$config" != pd ] || sides=(/prefill /decode)
# shellcheck disable=SC2086 # a word list
(($#)) || set -- $stages
mvp_laws vllm "$stages" "$@"
IFS=, read -ra gpus <<<"$gpu"

# In the container: ROOT OUT MODEL WAIT_S GPU SEED CONFIG, then the recorder's --host and --image.
# The recorded serve has the flags of mvp_compare.sh's real one, and its warm-up.
serve=$(
    cat <<'EOF_SERVE'
set -u
. "$1/scripts/compass/_lib.sh"
. "$1/scripts/compass/acceptance/mvp_serve.sh"
root=$1 out=$2 model=$3 wait_s=$4 gpu=$5 dir=$2/record-$6 seed=$6 config=$7
shift 7
work=$(mktemp -d) && cd "$work"
port=$(compass_held_port)
engine=vllm servers=(server) ports=("$port") cards=("$gpu") workers=() kv_backend=xgmi
if [ "$config" = pd ]; then
    servers=(prefill decode) ports=("$(compass_held_port)" "$(compass_held_port)")
    IFS=, read -ra cards <<<"$gpu"
    mkdir "$dir" || exit 1
fi
declare -A pid dps
mvp_width vllm "${config/pd/tp1}"
ranks=$dp
tool=$(python3 -m compass.tools.parity.blocked "$work/tool") || exit 1
# vLLM gives a worker process 300 s from a step's launch: two steps of 16 long requests take more.
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
for i in "${!servers[@]}"; do
    s=${servers[i]} side=()
    [ "$s" = server ] || mvp_side vllm "$s" "${ports[i]}"
    ROCP_TOOL_LIBRARIES=$tool VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 python3 -m compass.engines.vllm.record --gpu "${cards[i]}" \
        --out "$dir/${s#server}" "$@" -- "$model" --host 127.0.0.1 --port "${ports[i]}" --max-model-len "$mvp_context" \
        "${side[@]}" "${width[@]}" --enable-logging-iteration-details >"$s.log" 2>&1 &
    pid[$s]=$! dps[$s]=$dp
done
end() {
    local rc=0
    for s in "${!pid[@]}"; do kill -INT "${pid[$s]}"; done >>kill.log 2>&1
    for s in "${servers[@]}"; do wait "${pid[$s]}" || rc=$?; done
    return $rc
}
trap 'end; cat "${servers[@]/%/.log}"' EXIT
serving() { for s in "${servers[@]}"; do grep -qs "Application startup complete" "$dir/${s#server}/server.log" || return 1; done; }
mvp_up "$wait_s" serving "${servers[@]}" || exit 1
[ "$config" != pd ] || mvp_routed "$out/atomesh" || exit 1
mvp_warm "${servers[@]}"
driven=()
for ((rank = 0; rank < ranks; rank++)); do
    of=()
    ((ranks == 1)) || of=("$rank")
    python3 "$root/scripts/compass/acceptance/vllm_laws.py" drive "http://127.0.0.1:$port" "$model" "$((seed + rank))" \
        "$out/load-$((seed + rank)).txt" "$config" "${of[@]}" &
    driven+=($!)
done
for one in "${driven[@]}"; do wait "$one" || exit 1; done
end
EOF_SERVE
)
read -ra seeds <<<"${SEEDS:-6588 7588}"
record() {
    local seed
    [ "$config" != pd ] || cp -L "${ATOMESH:?ATOMESH names an atomesh executable on this host}" "$out/atomesh"
    for seed in "${seeds[@]}"; do
        mvp_smi "$rec" bash -c "$serve" serve "$root" "$out" "$model" "${WAIT_S:-600}" "$gpu" "$seed" "$config" "${at[@]}" || return
    done
}
# each COMMAND: runs COMMAND for the one server, or for each of a pair, by its place in sides.
each() { local i; for i in "${!sides[@]}"; do "$1" "$i" "${sides[i]}" || return; done; }
operators() { each operators_of; }
operators_of() {
    local form=()
    [ "$config" != tp2 ] || form=(--tp 2)
    # A decode server's steps hold a row a request.
    [ "$2" != /decode ] || form=(--rows 1024)
    mkdir -p "$(dirname "$out/operators$2.json")"
    mvp_smi "$rec" python3 -m compass.engines.vllm.operators --gpu "${gpus[$1]}" --model "$model" "${at[@]}" "${form[@]}" \
        --out "$out/operators$2.json"
}
fit() { each fit_of; }
fit_of() {
    local records=("${seeds[@]/#/$out/record-}")
    mvp_smi "$rec" python3 -m compass.engines.vllm.fit "${records[@]/%/$2}" --operators "$out/operators$2.json" --out "$out/laws$2"
}
tokenizer() { each tokenizer_of; }
tokenizer_of() { mvp_smi "$rec" python3 "$here/vllm_laws.py" tokenizer "$model" "$out/laws$2" "$(hostname)"; }
# shellcheck disable=SC2086 # pd and its layout are two words
compare() { MVP_SERVER_ARGS=--enable-logging-iteration-details mvp_beside vllm ${config/%pd/pd tp1}; }
split() {
    mvp_smi "$rec" python3 "$here/vllm_laws.py" split "$out/compare/sim/run1" "$out/compare/real" &&
        mvp_smi "$rec" python3 "$here/sglang_laws.py" state "$out/compare/real" "$out/card.json"
}
mvp_stages "$@"
