# DPA4: DeepSeek-V4.1-Flash one node -tp 4 with DP attention (MoE over TP), Perry's Cell A v2 law hcT6PF_hkbc (step
# dcef599e3ea7, host 480610071d0b; IN/laws/DPA4.env from spike/laws.sh), graded at 4b9c9f229 + its tail_peers patch.
# POINT: c1, c8, c32, c64, c128, c256 or c512.
LAWS=$IN/laws/DPA4.env MODEL=$IN/models/dsv41 RUN_SWITCHES="COMPASS_PREFILL_PHASE_MAX=1"
ARGS=(--trust-remote-code -tp 4 --enable-dp-attention --moe-backend standard --all2all-backend high-throughput
  --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization 0.85 --max-num-seqs 64
  --max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536 --enable_prefix_caching --block-size 16
  --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64]"
  --method dspark --num-speculative-tokens 5 --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}'
  --spec-decode-acceptance-length 3.51)
. "$(dirname "${BASH_SOURCE[0]}")/_perry.sh"
