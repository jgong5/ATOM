#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# sglang_laws.sh [tp1|tp2|dp2|pd] [STAGE...]: fits SGLang's step law and host law at a layout of
# vllm_laws.sh, TP1 where none is named, on MI308X cards, compares a run they price with a real
# serve on the same cards, and splits the gap.
# The stages, all of them in this order when none is named:
#   record     a recorded serve (compass.engines.sglang.record) of sglang_laws.py's load at each
#              seed of the word list SEEDS, default "6203 6204"; a DP rank adds its number
#   operators  a layer's matrix products and a decode step's, timed alone on a card of each side
#   fit        both laws, once, on the recordings of all of SEEDS, with their held-out errors
#   tokenizer  the tokenizer, timed on this host's CPUs, into the host law
#   compare    mvp_compare.sh sglang at the layout under them
#   stamped    the same serve recorded, no step held; not a compared one
#   split      its gap, by the law the seconds are of
#
# Runs where vllm_laws.sh does, with its inputs, containers and exit code, and mvp_compare.sh's
# SIM. OUT gets what a later stage reads: record-<seed>, operators, laws, compare, stamped,
# card.json, host.jsonl and each stage's log. Prints SGLANG_LAWS_RC=<rc>.
set -euo pipefail

trap 'rc=$?; echo "SGLANG_LAWS_RC=$rc"; exit $rc' EXIT
trap "exit 143" TERM INT
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
root=$(cd "$here/../../.." && pwd)
. "$here/mvp_serve.sh"
stages="record operators fit tokenizer compare stamped split"
config=tp1 cards=2 sides=("")
[[ ${1:-} != @(tp1|tp2|dp2|pd) ]] || { config=$1; shift; }
[ "$config" != tp1 ] || cards=1
[ "$config" != pd ] || sides=(/prefill /decode)
# shellcheck disable=SC2086 # a word list
(($#)) || set -- $stages
mvp_laws sglang "$stages" "$@"
IFS=, read -ra gpus <<<"$gpu"

# In the container: ROOT OUT MODEL WAIT_S DURATION_S GPUS GPU record-<seed>|stamped CONFIG, then
# the recorder's --host and --image. The recorded serve has the flags of mvp_compare.sh's real
# one, and its warm-up; the stamped one its loads too.
serve=$(
    cat <<'EOF_SERVE'
set -u
. "$1/scripts/compass/_lib.sh"
. "$1/scripts/compass/acceptance/mvp_serve.sh"
root=$1 out=$2 model=$3 wait_s=$4 duration=$5 gpus=$6 gpu=$7 dir=$2/$8 seed=${8#record-} config=$9 stamps=()
[ "$8" != stamped ] || stamps=(--stamps)
shift 9
work=$(mktemp -d) && cd "$work"
port=$(compass_held_port)
engine=sglang servers=(server) ports=("$port") cards=("$gpu") workers=()
if [ "$config" = pd ]; then
    servers=(prefill decode) ports=("$(compass_held_port)" "$(compass_held_port)")
    IFS=, read -ra cards <<<"$gpu"
    mkdir "$dir" || exit 1
    # A pair gives up a request that waits 300 s for its other side, as one behind held steps may.
    export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3600
fi
declare -A pid dps
mvp_width sglang "${config/pd/tp1}"
ranks=$dp
mvp_small_copy sglang "${gpus%%,*}"
tool=$(python3 -m compass.tools.parity.blocked "$work/tool") || exit 1
for i in "${!servers[@]}"; do
    s=${servers[i]} side=()
    [ "$s" = server ] || mvp_side sglang "$s" "${ports[i]}"
    ln -s "$dir/${s#server}/server.log" "$s.log"
    ROCP_TOOL_LIBRARIES=$tool SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 SGLANG_TIMEOUT_KEEP_ALIVE=1000000 \
        python3 -m compass.engines.sglang.record --gpu "${cards[i]}" --out "$dir/${s#server}" "${stamps[@]}" "$@" -- \
        --model-path "$model" --host 127.0.0.1 --port "${ports[i]}" --skip-server-warmup --context-length "$mvp_context" \
        "${side[@]}" "${width[@]}" >"$s.recorder" 2>&1 &
    pid[$s]=$! dps[$s]=$dp
done
end() {
    local rc=0
    for s in "${!pid[@]}"; do kill -INT "${pid[$s]}"; done >>kill.log 2>&1
    for s in "${servers[@]}"; do wait "${pid[$s]}" || rc=$?; done
    return $rc
}
trap 'end; cat "${servers[@]/%/.recorder}"' EXIT
serving() { for s in "${servers[@]}"; do grep -qs "Application startup complete" "$s.log" || return 1; done; }
mvp_up "$wait_s" serving "${servers[@]}" || exit 1
[ "$config" != pd ] || mvp_routed "$out/atomesh" || exit 1
mvp_warm "${servers[@]}"
if ((${#stamps[@]})); then
    mvp_loops "$model" "$port" 0 "$dir/warm.jsonl" &&
        mvp_aiperf "$model" "$port" "$out/traces" "$dir" "$wait_s" "$duration" python3 -c "$COMPASS_REAL_AIPERF" \
            "$root/compass_harness/compass_harness/session_ids.py" >"$dir/aiperf.log" 2>&1 &&
        mvp_loops "$model" "$port" 1 "$dir/streams.jsonl" || exit 1
else
    driven=()
    for ((rank = 0; rank < ranks; rank++)); do
        of=()
        ((ranks == 1)) || of=("$rank")
        python3 "$root/scripts/compass/acceptance/sglang_laws.py" drive "127.0.0.1:$port" "$model" "$((seed + rank))" \
            "$out/load-$((seed + rank)).txt" "$config" "${of[@]}" &
        driven+=($!)
    done
    for one in "${driven[@]}"; do wait "$one" || exit 1; done
fi
end
EOF_SERVE
)
recorded() {
    [ "$config" != pd ] || cp -L "${ATOMESH:?ATOMESH names an atomesh executable on this host}" "$out/atomesh"
    mvp_smi "$rec" bash -c "$serve" serve "$root" "$out" "$model" "${WAIT_S:-600}" "${DURATION_S:-60}" "$GPUS" "$gpu" \
        "$1" "$config" "${at[@]}"
}
read -ra seeds <<<"${SEEDS:-6203 6204}"
record() {
    local seed
    for seed in "${seeds[@]}"; do recorded "record-$seed" || return; done
}
# each COMMAND: runs COMMAND for the one server, or for each of a pair, by its place in sides.
each() { local i; for i in "${!sides[@]}"; do "$1" "$i" "${sides[i]}" || return; done; }
operators() { each operators_of; }
operators_of() {
    local form=()
    [ "$config" != tp2 ] || form=(--tp-size 2)
    # A decode server's steps hold a row a request.
    [ "$2" != /decode ] || form=(--rows 1024)
    mkdir -p "$(dirname "$out/operators$2.json")"
    mvp_smi "$rec" env SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 python3 -m compass.engines.sglang.operators \
        --gpu "${gpus[$1]}" --model "$model" "${at[@]}" --out "$out/operators$2.json" --context-length "$mvp_context" "${form[@]}"
}
fit() { each fit_of; }
fit_of() {
    local records=("${seeds[@]/#/$out/record-}")
    records=("${records[@]/%/$2}")
    mvp_smi "$rec" python3 -m compass.engines.sglang.fit "${records[@]}" --operators "$out/operators$2.json" --out "$out/laws$2" &&
        mvp_smi "$rec" python3 "$here/sglang_laws.py" ones "$out/laws$2" "${records[@]}"
}
tokenizer() { each tokenizer_of; }
tokenizer_of() { mvp_smi "$rec" python3 "$here/sglang_laws.py" tokenizer "$model" "$out/laws$2" "$(hostname)"; }
compare() {
    local rc=0
    # shellcheck disable=SC2086 # pd and its layout are two words
    mvp_beside sglang ${config/%pd/pd tp1} || rc=$?
    ((rc && rc != 3)) || mvp_smi "$rec" python3 "$here/sglang_laws.py" state "$out/compare/real" "$out/card.json" || return
    return $rc
}
stamped() {
    # aiperf on the wall clock, as in mvp_compare.sh's container.
    docker exec -w / "$rec" python3 -m pip uninstall -q -y compass-harness
    mkdir -p "$out/traces"
    head -n "${SESSIONS:-1}" "$TRACES" | command split -l 1 -d -a 5 --additional-suffix=.json - "$out/traces/"
    recorded stamped
}
split() { mvp_smi "$rec" python3 "$here/sglang_laws.py" split "$out/compare/sim/run1" "$out/stamped" "$out/laws"; }
mvp_stages "$@"
