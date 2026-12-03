#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# #4346's cell: DeepSeek-V4-Pro DPA8-EP8 on one node at #1111's decode
# arguments, the routing probe (reach_probe.py) and the parity step record on,
# then aiperf over cc-traces 0 to 255 at each concurrency C for SECONDS as
# #1111's real client sends them, then the server stopped.
#
# Usage, as root in a GPU container, from the repository root:
#   MODEL=... TRACES=... CLIENT_PYTHON=... spike/reach_cell.sh OUT C[:SECONDS] [C[:SECONDS]...]
#   CLIENT_PYTHON  a Python with aiperf 0.12.0
#   DURATION_S     aiperf --benchmark-duration of a run that names no SECONDS (default 900)
set -euo pipefail
OUT=$1
shift
ROOT=$(pwd)
: "${MODEL:?}" "${TRACES:?}" "${CLIENT_PYTHON:?}"
PORT=${PORT:-30000}
mkdir -p "$OUT/traces"
site=$(python3 -c 'import site; print(site.getsitepackages()[0])')
echo 'import os, sys; os.environ.get("SPIKE4346_PROBE") and (sys.path.append(os.environ["SPIKE4346_PROBE"]), __import__("reach_probe"))' >"$site/spike4346.pth"
awk -v d="$OUT/traces" 'NR > 256 {exit} {f = sprintf("%s/%05d.json", d, NR - 1); print > f; close(f)}' "$TRACES"
caps=$(python3 -c 'print(",".join(map(str, [1, 2] + list(range(4, 257, 4)))))')

AITER_BF16_FP8_MOE_BOUND=0 ATOM_MOE_GU_ITLV=1 AITER_LOG_LEVEL=WARNING MORI_SHMEM_HEAP_SIZE=16G \
    PYTHONPATH=$ROOT SPIKE4346_PROBE=$ROOT/spike \
    ATOM_COMPASS_PARITY_RECORD=$OUT/steps ATOM_COMPASS_PARITY_WRITE_THROUGH=1 \
    setsid python3 -m atom.entrypoints.openai_server --model "$MODEL" --trust-remote-code \
    --kv_cache_dtype fp8 --block-size 16 --no-enable_prefix_caching -tp 8 --enable-dp-attention \
    --max-num-seqs 512 --enable-expert-parallel --moe-backend standard \
    --gpu-memory-utilization 0.75 --cudagraph-capture-sizes "[$caps]" --server-port "$PORT" --port "$((PORT + 1))" \
    >"$OUT/server.log" 2>&1 &
server=$!
trap 'kill -TERM -- -$server 2>/dev/null; wait $server' EXIT
for _ in $(seq 540); do
    curl -sf --noproxy '*' "127.0.0.1:$PORT/v1/models" >/dev/null && break
    kill -0 $server || { echo "reach_cell: the server left" >&2; exit 1; }
    sleep 5
done
curl -sf --noproxy '*' "127.0.0.1:$PORT/v1/models" >/dev/null || { echo "reach_cell: not ready in 45 min" >&2; exit 1; }
echo "reach_cell: ready $(date -u +%FT%TZ)"

# The real client's aiperf (scripts/compass/_lib.sh, COMPASS_REAL_AIPERF): its
# benchmark and session ids pinned, so it sends #1111's prompts. Offline, aiperf
# reads a tokenizer only from the hub cache, never from MODEL's directory.
. scripts/compass/_lib.sh
steps() { wc -l 2>/dev/null <"$OUT/steps/dp0.jsonl" || echo 0; }
for run in "$@"; do
    c=${run%%:*} duration=${DURATION_S:-900}
    [[ $run == *:* ]] && duration=${run#*:}
    first=$(steps)
    echo "reach_cell: c=$c from $(date -u +%FT%TZ), step $first"
    (cd "$OUT" && AIPERF_DATASET_MMAP_BASE_PATH=$OUT AIPERF_RECORD_STRIP_PAYLOAD_BYTES=true \
        AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true env -u HF_HUB_OFFLINE timeout -s INT "$((duration + 300))" \
        "$CLIENT_PYTHON" -c "$COMPASS_REAL_AIPERF" "$ROOT/compass_harness/compass_harness/session_ids.py" \
        profile --url "127.0.0.1:$PORT" --model "$MODEL" --tokenizer "$MODEL" \
        --input-file "$OUT/traces" --artifact-dir "$OUT/c$c" --export-level raw \
        --endpoint-type chat --custom-dataset-type weka_trace --concurrency "$c" \
        --benchmark-duration "$duration" --random-seed 20260707 \
        --scenario inferencex-agentx-mvp --unsafe-override --streaming --use-server-token-count \
        --extra-inputs ignore_eos:true --no-server-metrics --no-gpu-telemetry --ui none) \
        >"$OUT/c$c.aiperf.log" 2>&1 || echo "reach_cell: aiperf c=$c exited $?"
    echo "reach_cell: c=$c to $(date -u +%FT%TZ), step $(steps)"
    (($(steps) > first)) || { echo "reach_cell: c=$c ran no step" >&2; exit 1; }
done
