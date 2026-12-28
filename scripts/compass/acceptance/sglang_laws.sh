#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# sglang_laws.sh [STAGE...]: fits SGLang's step law and host law on one MI308X card at TP1,
# compares a run they price with a real serve on the same card, and splits the gap.
# The stages, all of them in this order when none is named:
#   record     a recorded serve (compass.engines.sglang.record) of sglang_laws.py's load
#   fit        both laws, with their held-out errors
#   tokenizer  the tokenizer, timed on this host's CPUs, into the host law
#   compare    mvp_compare.sh sglang tp1 under them
#   stamped    the same serve recorded, no step held; not a compared one
#   split      its gap, by the law the seconds are of
#
# Runs on the docker host of the card's node, whose /opt/rocm it mounts. Takes
# mvp_compare.sh's MODEL, TRACES, DURATION_S, WAIT_S, SIM, MVP_CONTAINER and MVP_RUN_ARGS,
# and: GPUS, the one card, as HIP_VISIBLE_DEVICES, which no other process may use from the
# first stage to the last; and OUT, which holds operators.json, of
# `python -m compass.engines.sglang.operators` on that card, and gets what a later stage
# reads: record, laws (mvp_compare.sh's LAWS), compare (its OUT), stamped, card.json,
# host.jsonl, tokenizer_host.jsonl and each stage's log. The recorded serves and the fit
# run in <MVP_CONTAINER>_rec, made by mvp_env.sh when absent, with OUT mounted;
# mvp_compare.sh takes compass out of the container of its real serve, which mounts OUT too.
# Prints SGLANG_LAWS_RC=<rc> and exits with <rc>, mvp_compare.sh's 3 past its bar.
set -euo pipefail

trap 'rc=$?; echo "SGLANG_LAWS_RC=$rc"; exit $rc' EXIT
trap "exit 143" TERM INT
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
root=$(cd "$here/../../.." && pwd)
. "$here/mvp_serve.sh"
stages="record fit tokenizer compare stamped split"
# shellcheck disable=SC2086 # a word list
(($#)) || set -- $stages
mvp_laws sglang "$stages" "$@"
[ -f "$out/operators.json" ] || { echo "sglang_laws: $out has no operators.json" >&2; exit 2; }

# In the container: ROOT OUT MODEL WAIT_S DURATION_S GPUS GPU record|stamped, then the
# recorder's --host and --image. The recorded serve has the flags of mvp_compare.sh's real
# one, and its warm-up; the stamped one its loads too.
serve=$(
    cat <<'EOF_SERVE'
set -u
. "$1/scripts/compass/_lib.sh"
. "$1/scripts/compass/acceptance/mvp_serve.sh"
root=$1 out=$2 model=$3 wait_s=$4 duration=$5 gpus=$6 gpu=$7 dir=$2/$8 stamps=()
[ "$8" = record ] || stamps=(--stamps)
shift 8
work=$(mktemp -d) && cd "$work"
port=$(compass_held_port)
engine=sglang servers=(server) ports=("$port") ranks=1
declare -A pid dps=([server]=1)
mvp_small_copy sglang "$gpus"
tool=$(python3 -m compass.tools.parity.blocked "$work/tool") || exit 1
ln -s "$dir/server.log" server.log
ROCP_TOOL_LIBRARIES=$tool SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 SGLANG_TIMEOUT_KEEP_ALIVE=1000000 \
    python3 -m compass.engines.sglang.record --gpu "$gpu" --out "$dir" "${stamps[@]}" "$@" -- --model-path "$model" \
    --host 127.0.0.1 --port "$port" --skip-server-warmup --context-length "$mvp_context" >recorder.log 2>&1 &
pid[server]=$! failed=1
trap 'kill -INT "${pid[server]}" >>kill.log 2>&1; wait "${pid[server]}"; rc=$?; cat recorder.log; exit $((failed ? failed : rc))' EXIT
serving() { grep -qs "Application startup complete" server.log; }
mvp_up "$wait_s" serving server || exit 1
mvp_warm tp1
if ((${#stamps[@]})); then
    mvp_loops "$model" "$port" 0 "$dir/warm.jsonl" &&
        mvp_aiperf "$model" "$port" "$out/traces" "$dir" "$wait_s" "$duration" python3 -c "$COMPASS_REAL_AIPERF" \
            "$root/compass_harness/compass_harness/session_ids.py" >"$dir/aiperf.log" 2>&1 &&
        mvp_loops "$model" "$port" 1 "$dir/streams.jsonl" || exit 1
else
    python3 "$root/scripts/compass/acceptance/sglang_laws.py" drive "http://127.0.0.1:$port" "$out/load.txt" || exit 1
fi
failed=0
EOF_SERVE
)
recorded() {
    mvp_smi "$rec" bash -c "$serve" serve "$root" "$out" "$model" "${WAIT_S:-600}" "${DURATION_S:-60}" "$GPUS" "$gpu" \
        "$1" "${at[@]}"
}
record() { recorded record; }
fit() {
    mvp_smi "$rec" python3 -m compass.engines.sglang.fit "$out/record" --operators "$out/operators.json" --out "$out/laws" &&
        mvp_smi "$rec" python3 "$here/sglang_laws.py" ones "$out/record" "$out/laws"
}
tokenizer() { mvp_smi "$rec" python3 "$here/sglang_laws.py" tokenizer "$model" "$out/laws" "$(hostname)"; }
compare() {
    local rc=0
    mvp_beside sglang || rc=$?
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
