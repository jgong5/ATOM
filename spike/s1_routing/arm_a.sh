# arm_a.sh, sourced: arm A's real run's sides (LLM-Booster#945, PerryZhang01's brecAx2, its
# runlog/commands.txt), less its gRPC settings (--grpc-port, ATOM_GRPC_ROUTER_PREFIX_HASH, the router's
# --atom-grpc-session and --fastokens-models), its card selection (ATOM_GPU_UUID_ORDER; compass record
# --gpu here) and its port base; plus AITER_LOG_LEVEL=WARNING. Its Store and host addresses are the
# lease's (rec.sh). P DEP2 with EPLB as arm A ran it; D DEP8 with one API server and no EPLB. P runs under
# OMP_NUM_THREADS=4, arm A's client's, as the Cell B record's P did (it inherited it from this file's export).
COMMON_ENV="AITER_LOG_LEVEL=WARNING MC_GID_INDEX=1 MC_DISABLE_HIP=1 MOONCAKE_DISABLE_HIP_DMABUF=1
 ATOM_MOONCAKE_MATCHED_RAILS=auto HSA_ENABLE_IPC_MODE_LEGACY=1 NCCL_IB_DISABLE=0 ATOM_DISABLE_MMAP=true
 ATOM_MONO_ENABLE=1 ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 ATOM_DSPARK_DISABLE_COMPILE=1 ATOM_USE_CUSTOM_ALL_GATHER=0
 ATOM_FRONTEND_PREFIX_HASH=1 ATOM_DP_SESSION_AFFINITY=0 MORI_SHMEM_HEAP_SIZE=17179869184 PYTHONUNBUFFERED=1
 TRITON_CACHE_DIR=/root/.cache/atom/triton NCCL_DEBUG=WARN ATOM_ENABLE_PREFILL_DELAYER=0 MC_NUM_QP_PER_EP=1
 ATOM_PROMPT_IDS_B64=1 MC_TRANSFER_TIMEOUT=300 ATOM_MEGA_MOE_QUANT=a4w4 MC_RDMA_NOTIFY_ENABLED=0"
PREFILL_ENV="$COMMON_ENV OFFLOAD_LOAD_WORKERS=1 ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 ATOM_PD_EARLY_HANDOFF=0
 ATOM_DP_IDLE_WHEN_BLOCKED=1 ATOM_KV_OFFLOAD=mooncake_store MC_MAX_MR_SIZE=1073741824 ATOM_EPLB_MAX_REBALANCES=1
 ATOM_OFFLOAD_MIDFORWARD_LOAD=1 OFFLOAD_PROFILE=1 OMP_NUM_THREADS=4"
DECODE_ENV=$COMMON_ENV
_SHARED="--trust-remote-code --kv_cache_dtype fp8 --block-size 16 --gpu-memory-utilization 0.9
 --max-num-batched-tokens 16384 --method dspark --num-speculative-tokens 5 --state-checkpoint-interval-tokens 8192
 --spec-decode-acceptance-length 3.51"
_TAIL="--cudagraph-mode FULL --level 3 --disable-uvicorn-access-log --index-cache-dtype fp4
 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 --dspark-config {\"confidence_schedule\":false}
 --enable-dp-attention --enable-expert-parallel --moe-backend mega --all2all-backend high-throughput"
PREFILL_ARGS="$_SHARED -tp 2 --max-num-seqs 128 --cudagraph-capture-sizes [1,2,4,8,16,24,32,48,64,96,128] $_TAIL
 --dp-load-balance share_cache --long-prefill-token-threshold 8192 --enable-eplb
 --eplb-config {\"load_window_size\":128,\"rebalance_interval\":4096,\"num_redundant_experts\":32}"
DECODE_ARGS="$_SHARED -tp 8 --max-num-seqs 128 --max-num-batched-tokens 1024
 --cudagraph-capture-sizes [$(seq -s, 1 64),68,72,76,80,84,85,88,92,96,100,104,108,112,116,120,124,128] $_TAIL
 --dp-load-balance least_requests"
ROUTER_ARGS="--prefill-policy cache_aware --decode-policy cache_aware --cache-threshold 1.0 --balance-abs-threshold 0
 --balance-rel-threshold 1.0 --atom-pd-rank-mapping-policy none --backend atom --disable-circuit-breaker
 --request-timeout-secs 1800 --prepare-queue-timeout-ms 5000 --prepare-timeout-ms 15000"
CLIENT_ARGS="--stats-interval 30 --failed-request-threshold 0.1 --num-dataset-entries 393 --slice-duration 1.0
 --tokenizer-trust-remote-code --extra-inputs temperature:1"
export AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300 AIPERF_HTTP_TCP_USER_TIMEOUT=900000
export AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800
export AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true
export AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true TOKENIZERS_PARALLELISM=false
# One line each: record.sh splits them on whitespace.
for v in PREFILL_ENV DECODE_ENV PREFILL_ARGS DECODE_ARGS ROUTER_ARGS CLIENT_ARGS; do
    export "$v=$(echo ${!v})"
done
