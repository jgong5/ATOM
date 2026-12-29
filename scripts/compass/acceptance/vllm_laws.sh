#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# vllm_laws.sh [STAGE...]: fits vLLM's step law and host law on one MI308X card at TP1,
# compares a run they price with a real serve on the same card, and splits the gap.
# The stages, all of them in this order when none is named:
#   record     a recorded serve (compass.engines.vllm.record) of vllm_laws.py's load
#   operators  a layer's matrix products and a decode step's, timed alone on the card
#   fit        both laws, and their held-out errors and elapsed-time check
#   tokenizer  the tokenizer and the block hash, timed on this host's CPUs, into the host law
#   compare    mvp_compare.sh vllm tp1 under them
#   split      its gap, by where the seconds are
#
# Runs on the docker host of the card's node, whose /opt/rocm it mounts. Takes
# mvp_compare.sh's MODEL, TRACES, DURATION_S, WAIT_S, MVP_CONTAINER and MVP_RUN_ARGS, and:
# GPUS, the one card, as HIP_VISIBLE_DEVICES, which no other process may use from the
# first stage to the last; and OUT, which a later stage reads the earlier ones' results
# from: record, operators.json, laws (mvp_compare.sh's LAWS), compare (its OUT), card.json,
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
: "${MODEL:?MODEL names Qwen3-8B's directory, weights included}" "${TRACES:?TRACES names cc-traces-256k's traces.jsonl}"
: "${GPUS:?GPUS names the card, as HIP_VISIBLE_DEVICES}" "${OUT:?OUT names the directory of the results}"
[[ $GPUS =~ ^[0-9]+$ ]] || { echo "vllm_laws: GPUS=$GPUS is not one card" >&2; exit 2; }
(($#)) || set -- record operators fit tokenizer compare split
for stage; do
    [[ " record operators fit tokenizer compare split " == *" $stage "* ]] || { sed -n '6,15s/^# //p' "$0" >&2; exit 2; }
done
model=$(readlink -f -- "$MODEL")
mkdir -p "$OUT"
out=$(cd "$OUT" && pwd)
export MVP_CONTAINER=${MVP_CONTAINER:-compass_mvp_vllm}
rec=${MVP_CONTAINER}_rec
rocm=$(readlink -f /opt/rocm)
mvp_gpu vllm "$rec" "$model" -v "$rocm:$rocm:ro" -v "$out:$out"
docker exec "$rec" test -d "$out" || { echo "vllm_laws: $rec does not mount $out" >&2; exit 2; }
gpu=$(mvp_smi "$rec" python3 "$here/vllm_laws.py" gpu "$GPUS")
at=(--host "$(hostname)" --image "$(mvp_image "$rec")")

# In the container: ROOT OUT MODEL WAIT_S GPU, then the recorder's --host and --image.
# The recorded serve has the flags of mvp_compare.sh's real one, and its warm-up.
serve=$(
    cat <<'EOF_SERVE'
set -u
. "$1/scripts/compass/_lib.sh"
. "$1/scripts/compass/acceptance/mvp_serve.sh"
root=$1 out=$2 model=$3 wait_s=$4 gpu=$5
shift 5
dir=$(mktemp -d) && cd "$dir"
port=$(compass_held_port)
engine=vllm servers=(server) ports=("$port") ranks=1
declare -A pid dps=([server]=1)
mvp_width vllm tp1
tool=$(python3 -m compass.tools.parity.blocked "$dir/tool") || exit 1
ROCP_TOOL_LIBRARIES=$tool VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 python3 -m compass.engines.vllm.record --gpu "$gpu" \
    --out "$out/record" "$@" -- "$model" --host 127.0.0.1 --port "$port" --max-model-len "$mvp_context" \
    "${width[@]}" --enable-logging-iteration-details >server.log 2>&1 &
pid[server]=$!
trap 'kill -INT "${pid[server]}" >>kill.log 2>&1; wait "${pid[server]}"; cat server.log' EXIT
serving() { grep -qs "Application startup complete" "$out/record/server.log"; }
mvp_up "$wait_s" serving server || exit 1
mvp_warm tp1
python3 "$root/scripts/compass/acceptance/vllm_laws.py" drive "http://127.0.0.1:$port" "$model" "$out/load.txt" || exit 1
kill -INT "${pid[server]}"
wait "${pid[server]}"
EOF_SERVE
)
record() { mvp_smi "$rec" bash -c "$serve" serve "$root" "$out" "$model" "${WAIT_S:-600}" "$gpu" "${at[@]}"; }
operators() {
    mvp_smi "$rec" python3 -m compass.engines.vllm.operators --gpu "$gpu" --model "$model" "${at[@]}" --out "$out/operators.json"
}
fit() { mvp_smi "$rec" python3 -m compass.engines.vllm.fit "$out/record" --operators "$out/operators.json" --out "$out/laws"; }
tokenizer() { mvp_smi "$rec" python3 "$here/vllm_laws.py" tokenizer "$model" "$out/laws" "$(hostname)"; }
compare() {
    # The card's and the host's state beside the real serve, whose container alone shows
    # its engine core; the recorder writes the recorded one's.
    local real=${MVP_GPU_CONTAINER:-${MVP_CONTAINER}_gpu}
    mvp_gpu vllm "$real" "$model" -v "$rocm:$rocm:ro" -v "$out:$out" && docker exec "$real" test -d "$out" ||
        { echo "vllm_laws: $real was not made, or does not mount $out" >&2; return 2; }
    mvp_smi "$real" python3 "$here/vllm_laws.py" card "$gpu" "$out/card.json" &
    local rc=0
    LAWS=$out/laws OUT=$out/compare MVP_SERVER_ARGS=--enable-logging-iteration-details "$here/mvp_compare.sh" vllm tp1 || rc=$?
    docker exec "$real" pkill -f "vllm_laws.py card $gpu $out/card.json"
    wait $! && return $rc
}
split() {
    mvp_smi "$rec" python3 "$here/vllm_laws.py" split "$out/compare/sim/run1" "$out/compare/real" "$out/laws" "$out/card.json"
}
missed=0
for stage; do
    echo "vllm_laws: $stage, $(date -u +%FT%TZ)"
    rc=0
    "$stage" > >(tee "$out/$stage.log") 2>&1 || rc=$?
    docker exec "$rec" chown -R "$(id -u):$(id -g)" "$out"
    # A miss is reported with its split.
    [ "$stage $rc" != "compare 3" ] || missed=3 rc=0
    [ $rc = 0 ] || { echo "vllm_laws: $stage exited $rc, see $out" >&2; exit $rc; }
done
exit $missed
