# DEPA2: DeepSeek-V4.1-Flash -tp 2 with DP attention and expert parallelism, Perry's law de2PbPMf1PLFBL_hkb (step
# 1ef15307edea, host a5c20afd8f67; IN/laws/DEPA2.env), graded at a69594a94 with its run_env's switches. POINT: c1 ... c512.
LAWS=$IN/laws/DEPA2.env MODEL=$IN/models/dsv41
RUN_SWITCHES="COMPASS_PREFILL_PHASE_MAX=1 COMPASS_HARNESS_CONN_POOL=1 COMPASS_HARNESS_SEND_ORDER=aiperf COMPASS_TOKENIZER_BATCH_LONGEST=1"
ARGS=(--trust-remote-code -tp 2 --enable-dp-attention --enable-expert-parallel --moe-backend standard
  --all2all-backend high-throughput --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization 0.85
  --max-num-seqs 64 --max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536 --enable_prefix_caching --block-size 16
  --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL
  --cudagraph-capture-sizes "[1,2,4,8,16,24,32,40,48,64]" --method dspark --num-speculative-tokens 5
  --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}' --spec-decode-acceptance-length 3.51
  --disable-uvicorn-access-log)
. "$(dirname "${BASH_SOURCE[0]}")/_perry.sh"
