#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# node_prefill.sh: one card's side of the comparison node_prefill.py prints.
#
# On the docker host of an MI308X node, with GPU (its rocm-smi index), MODEL and OUT, a
# directory to make: three 30 s loops (loops.py), then the vLLM TP1 server mvp_compare.sh
# starts, its warm-up lengths, one 63737-token prompt and one more under the torch
# profiler. OUT gets the card's clocks, power and temperatures every 0.2 s, its throttle
# counters and PTL state before and after, and the trace. Leaves the container xb5901_vllm.
set -euo pipefail
ulimit -c 0
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
: "${GPU:?}" "${MODEL:?}" "${OUT:?}"
mkdir "$OUT"
out=$(readlink -f -- "$OUT")
bus=$(rocm-smi -d "$GPU" --showbus | grep -oiE '[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.0' | tr A-F a-f)
card=/sys/bus/pci/devices/$bus
hwmon=$(echo "$card"/hwmon/hwmon*)
state() {
    echo "$1 $(hostname -s | tail -c 3) $bus ptl=$(cat "$card/ptl/ptl_enable") format=$(cat "$card/ptl/ptl_format")" \
        "hbm=$(cat "$card/mem_info_vram_vendor") $(amd-smi metric -g "$GPU" --throttle | grep -oE '[A-Z_]+_ACCUMULATED: [0-9]+' | tr '\n' ' ')"
}
state before >"$out/state.txt"

while :; do
    echo "$(date +%s.%N) $(cat "$hwmon"/{freq1,freq2,power1,temp2,temp3}_input | tr '\n' ' ')"
    sleep 0.2
done >"$out/samples.txt" &
trap 'kill $!' EXIT

root=$(readlink -f -- "$here/..")
docker run -d --name xb5901_vllm --device /dev/kfd --device /dev/dri --ulimit core=0 --shm-size 4g \
    -e HIP_VISIBLE_DEVICES="$GPU" -e HF_HUB_OFFLINE=1 -v "$root:$root:ro" -v "$MODEL:$MODEL:ro" -v "$out:$out" -w "$out" \
    --entrypoint sleep vllm/vllm-openai-rocm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7 infinity
docker exec xb5901_vllm python3 "$here/loops.py" "$bus" | tee "$out/spans.txt"

docker exec -i xb5901_vllm bash -s "$root" "$MODEL" <<'IN' | tee -a "$out/spans.txt"
. "$1/scripts/compass/acceptance/mvp_serve.sh"
p=--profiler-config
mvp_server vllm "$2" 8000 $p.profiler=torch $p.torch_profiler_dir="$PWD/trace" $p.torch_profiler_with_stack=false \
    $p.torch_profiler_use_gzip=true $p.ignore_frontend=true >server.log 2>&1 &
until grep -q "Application startup complete" server.log; do kill -0 $! || exit 1; sleep 2; done
post() { curl -sS --fail -o out.json "http://127.0.0.1:8000/$1" -H 'Content-Type: application/json' "${@:2}"; }
send() { # NAME WORD COUNT: a prompt of COUNT tokens, and its span
    printf '{"model": "%s", "prompt": "%s", "max_tokens": 1}' "$model" "$(printf "$2 %.0s" $(seq "$3"))" >body.json
    local start=$(date +%s.%N)
    post v1/completions -d @body.json
    local end=$(date +%s.%N)
    echo "$1 $start $end $(grep -o '"prompt_tokens":[0-9]*' out.json)"
}
model=$2
for n in 64 64 600 1200 3000 6016 6020 6025 6035 6055 6095 6255; do send warm-up heat $n; done
send prefill apple 63737
post start_profile -X POST
send profiled river 63737
post stop_profile -X POST
kill -- -$!
wait $! || true
chmod -R a+rX .
IN
state after >>"$out/state.txt"
