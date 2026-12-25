#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# vllm_tp1_split.sh: splits the TTFT and decode gap between a simulated and a real
# vLLM TP1 serve of Qwen3-8B into step prices and the rest, on matched turns.
#
# Exports this checkout's HEAD into OUT/tree, applies vllm_tp1_split.patch there and
# runs its mvp_compare.sh twice: the simulated run and a real serve with vLLM's
# iteration log, then a longer real serve under the torch profiler. split.py prints
# the table from the records in OUT.
#
# Runs on the docker host of an MI308X node, with mvp_compare.sh's MODEL, TRACES,
# GPUS (one card) and DURATION_S. OUT is a directory to make. READY is a command
# that says when the first real serve may start, asked every 10 s: a share of half
# or less counts only from a quiet node. Leaves the containers MVP_CONTAINER
# (default compass_vllm_split) and MVP_CONTAINER_gpu.
set -euo pipefail

here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
: "${MODEL:?}" "${TRACES:?}" "${GPUS:?}" "${OUT:?}"
mkdir "$OUT"
out=$(readlink -f -- "$OUT")
mkdir "$out/tree" "$out/second"
git -C "$here/.." archive HEAD | tar -C "$out/tree" -x
patch -d "$out/tree" -p1 <"$here/vllm_tp1_split.patch"

while :; do echo "$(date +%s) $(cut -d' ' -f1 /proc/loadavg)"; sleep 10; done >"$out/load.txt" &
trap 'kill $!' EXIT
export MVP_CONTAINER=${MVP_CONTAINER:-compass_vllm_split} MVP_RUN_ARGS="-v $out:$out"
compare=$out/tree/scripts/compass/acceptance/mvp_compare.sh
split() { docker exec -w / "${MVP_CONTAINER}_gpu" python3 -I "$out/tree/spike/split.py" "$out" "$@"; }

# The simulated side has no extensible KV cache, a default of ROCm vLLM.
fixed=--no-enable-extensible-kv-cache
OUT=$out/first MVP_SERVER_ARGS="$fixed --enable-logging-iteration-details" "$compare" vllm tp1

# The simulated run of the first call serves the second, whose profile ends with the
# last turn both sides finished.
cp -r "$out/first/sim" "$out/second/sim"
turns=$(split turns)
p=--profiler-config
OUT=$out/second READY='' TURNS=$turns DURATION_S=$((4 * ${DURATION_S:-60})) WAIT_S=3000 \
    MVP_SERVER_ARGS="$fixed $p.profiler=torch $p.torch_profiler_dir=/compass_profile $p.torch_profiler_with_stack=false
        $p.torch_profiler_use_gzip=false $p.ignore_frontend=true" "$compare" vllm tp1
docker exec "${MVP_CONTAINER}_gpu" sh -c 'gzip -c /compass_profile/*.json' >"$out/trace.json.gz"
split
