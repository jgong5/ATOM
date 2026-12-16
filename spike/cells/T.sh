# T: #4315's cell T, DeepSeek-V4.1-Flash one node -tp 4 EP4, agentx c64 for 900 s; #4682's laws (step 63b842157841,
# host 13aeb318eb1c) and recipe (#4315's sim_t.sh), plus the P/D records' aiperf configure bounds (1800 s), which the
# default 300 s missed on a loaded node. POINT: c64.
LAWS=$IN/laws/T.env MODEL=$IN/models/dsv41 TRACES=$IN/traces/cc.jsonl
SWITCHES="ATOM_MONO_ENABLE=1 ATOM_FRONTEND_PREFIX_HASH=1 ATOM_DP_SESSION_AFFINITY=0 ATOM_DISABLE_MORI_EP=1
  ATOM_USE_CUSTOM_ALL_GATHER=0 ATOM_DSPARK_DISABLE_COMPILE=1 ATOM_DISABLE_MMAP=true PYTHONUNBUFFERED=1
  AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1
  AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800"
ARGS=(--trust-remote-code -tp 4 --enable-expert-parallel --moe-backend standard --all2all-backend none --kv_cache_dtype fp8
  --index-cache-dtype fp8 --gpu-memory-utilization 0.85 --max-num-seqs 64 --max-num-batched-tokens 32768
  --attn-prefill-chunk-size 65536 --enable_prefix_caching --block-size 128 --state-checkpoint-interval-tokens 8192
  --level 3 --cudagraph-mode FULL --cudagraph-capture-sizes "[1,2,4,8,16,24,32,40,48,64]" --method dspark
  --num-speculative-tokens 5 --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}'
  --spec-decode-acceptance-length 3.51)
CLIENT=(--agentx --concurrency "${POINT#c}" --duration 900)
. "$(dirname "${BASH_SOURCE[0]}")/_single.sh"
