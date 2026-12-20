#!/bin/bash
# check.sh S [RUN FLAG...]: inside the container, `compass run --op-graph --check` against store S under
# Cell A's arguments, with the re-keyed host laws (HOST, default f0181b0013ab).
set -u
S=$1; shift
exec "$T/scripts/compass/compass" run --op-graph --device mi355x --ptl disabled --store "$S" \
    --host-laws "${HOST:-f0181b0013ab}" "$@" --check --out /tmp/check -- \
    --model /models/dsv41 --trust-remote-code -tp 4 --enable-dp-attention --moe-backend standard \
    --all2all-backend high-throughput --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization 0.85 \
    --max-num-seqs 64 --max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536 --enable_prefix_caching \
    --block-size 16 --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL \
    --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64]" --method dspark --num-speculative-tokens 5 \
    --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}' --spec-decode-acceptance-length 3.51
