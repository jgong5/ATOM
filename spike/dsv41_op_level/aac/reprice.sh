#!/bin/bash
# reprice.sh S OUT [REPRICE FLAG...]: inside the container, reprice.py against store S with the
# re-keyed host laws (HOST, default f0181b0013ab) under Cell A's arguments, with the reach table
# REACH when set (run file `--reach`); REPRICE FLAGs are --real NAME=RECORD..., --host,
# --price-points PLAN_JSONL...
set -u
S=$1 OUT=$2; shift 2
cd /
# a DP record has no trace run (record --trace refuses DP): its prefill steps are labelled from
# their own device windows, as the step laws of these cells were
export COMPASS_PREFILL_LABEL=record
exec python3 -P "$(dirname "$0")/../reprice.py" --out "$OUT" "$@" --op-graph --device mi355x --ptl disabled \
    --store "$S" --host-laws "${HOST:-f0181b0013ab}" ${REACH:+--reach "$REACH"} -- \
    --model /models/dsv41 --trust-remote-code -tp 4 --enable-dp-attention --moe-backend standard \
    --all2all-backend high-throughput --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization 0.85 \
    --max-num-seqs 64 --max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536 --enable_prefix_caching \
    --block-size 16 --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL \
    --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64]" --method dspark --num-speculative-tokens 5 \
    --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}' --spec-decode-acceptance-length 3.51
