#!/bin/bash
# trace.sh S SHAPE_ARG...: inside the container, `compass trace ops` of DeepSeek-V4.1-Flash at TP 4,
# gfx950 declared, into store S, under Cell A's arguments less the server-only --tool-call-parser.
set -u
S=$1; shift
exec python3 -P "$(dirname "$0")/../trace_held.py" trace ops --model /models/dsv41 --tp 4 --arch gfx950 --store "$S" "$@" -- \
    --trust-remote-code -tp 4 --enable-dp-attention --moe-backend standard --all2all-backend high-throughput \
    --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization 0.85 --max-num-seqs 64 \
    --max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536 --enable_prefix_caching --block-size 16 \
    --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL \
    --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64]" --method dspark --num-speculative-tokens 5 \
    --dspark-config '{"confidence_schedule":false}' --spec-decode-acceptance-length 3.51
