# 8P16D: DeepSeek-V4.1-Flash 8P16D at C1228, the sim-speed canonical c1's recipe (x8p16d/b5/tiptree2: sim_tip.sh at
# its ON flags) at this tree. 4 P instances -tp 2 DPA2 EP2 on one Mooncake Store, 4 D instances -tp 4 DPA4, the router
# as an LP; r8's laws as c1 holds them (laws_c1), re-keyed to this tree's digest (IN/laws/X8.env); a fresh copy of the
# tip-warmed token store tok_c1 a run; the record's railwarm (agentx c64, seed 100, 2 warmup requests a lane, for the
# record's railwarm span, IN/x8/rw_s.txt) and then the graded client (c1228 for 900 s). POINT: c1228.
# ATOM_PD_EARLY_HANDOFF=0 on both sides, as r8's ATOM ran and as _pd_m3.sh sets it: r8 was recorded before ATOM's early
# handoff (ROCm/ATOM#3773, 11-30; on by default from ROCm/ATOM#3976, 12-02), and Compass simulates a prefill that
# answers early since 18b6fba2f (12-14) whenever the variable is unset (jgong5/ATOM#5264).
. "$IN/laws/X8.env"
X=$IN/x8
export MODEL=$IN/models/dsv41 TRACES=$IN/traces/cc.jsonl HARNESS_PYTHON=$IN/venv-sim/bin/python WAIT_S=3600
COMMON="AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1 ATOM_FRONTEND_PREFIX_HASH=1 ATOM_DP_SESSION_AFFINITY=0
 ATOM_USE_CUSTOM_ALL_GATHER=0 ATOM_DSPARK_DISABLE_COMPILE=1 ATOM_DISABLE_MMAP=true PYTHONUNBUFFERED=1 NCCL_DEBUG=WARN
 MC_LOG_LEVEL=INFO ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 MC_NUM_QP_PER_EP=1 HSA_ENABLE_IPC_MODE_LEGACY=1
 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_GID_INDEX=1 MC_IB_TC=104 ATOM_MOONCAKE_MATCHED_RAILS=auto NCCL_IB_DISABLE=0
 NCCL_IB_GID_INDEX=1 NCCL_IB_TC=104 ATOM_ENABLE_METRICS_DEVICE_TIMER=1"
for kv in $COMMON; do export "$kv"; done
export PREFILL_ENV=$(echo $COMMON) DECODE_ENV=$(echo $COMMON)
export ATOM_PD_EARLY_HANDOFF=0 PREFILL_ENV="$PREFILL_ENV ATOM_PD_EARLY_HANDOFF=0" DECODE_ENV="$DECODE_ENV ATOM_PD_EARLY_HANDOFF=0"
# By the Ruling on jgong5/ATOM#5257 (a), with its warm store (serve) and --rare-full-gc (FLAGS): a generation-0 threshold
# of 10,000 in every simulated process (atom/utils/gc_utils.py), which every instance takes from deploy.sh's environment.
export ATOM_GC_THRESHOLD=10000,10,1000000
export AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1 \
  AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
  AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300 AIPERF_HTTP_TCP_USER_TIMEOUT=900000 TOKENIZERS_PARALLELISM=false
RECIPE="--stats-interval 30 --failed-request-threshold 0.10 --num-dataset-entries 393 --slice-duration 1.0 --tokenizer-trust-remote-code"
FLAGS="--wide-local-grants --ids-by-ref --stream-bypass --select-serve --rare-full-gc --decode-lead"
args() {  # ROLE (P | D): the record's ATOM arguments (x8.env args)
  local w hbm seqs batch chunk capture lb ep=
  case $1 in
  P) w=2 hbm=0.85 seqs=64 batch=32768 chunk=65536 capture='[1,2,4,8,16,24,32,40,48,64]' ep=--enable-expert-parallel
     lb="--dp-load-balance share_cache" ;;
  D) w=4 hbm=0.75 seqs=128 batch=1024 chunk=16384 capture='[1,2,4,8,16,24,32,48,64,96,128]' lb="--dp-load-balance least_requests" ;;
  esac
  echo --model "$MODEL" --trust-remote-code -tp $w --enable-dp-attention $ep --moe-backend standard \
    --all2all-backend high-throughput $lb --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization $hbm \
    --max-num-seqs $seqs --max-num-batched-tokens $batch --attn-prefill-chunk-size $chunk --enable_prefix_caching \
    --block-size 16 --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL --cudagraph-capture-sizes \
    "$capture" --method dspark --num-speculative-tokens 5 --tool-call-parser dsml_v41 \
    --dspark-config '{"confidence_schedule":false}' --spec-decode-acceptance-length 3.51 --disable-uvicorn-access-log
}
p_env() {  # RDMA_DEVICES: the record's Store requester settings (stated, not priced: the entry prices the Store)
  local x
  x=$(printf '{"mooncake_store.master":"10.19.0.148:27151","mooncake_store.metadata":"http://10.19.0.148:27180/metadata","mooncake_store.protocol":"rdma","mooncake_store.local_hostname":"10.19.0.148","mooncake_store.rdma_devices":"%s","mooncake_store.owner_rdma_devices":"","mooncake_store.load_pool_mib":1024,"mooncake_store.save_pool_mib":1024}' "$1")
  echo --env ATOM_KV_OFFLOAD=mooncake_store --env "ATOM_KV_OFFLOAD_EXTRA_CONFIG=$x" --env OFFLOAD_MIN_LOAD_TOKENS=512 \
    --env OFFLOAD_LOAD_WORKERS=4 --env OFFLOAD_COPY_WORKERS=4
}
serve() {  # OUT: the deployment, after a fresh copy of the token store beside it
  local tok=$1.tok k
  rm -rf "$tok"; mkdir -p "$tok"; "$X/zstd" -dc --long=31 "$X/tok_c1.tar.zst" | tar -x -C "$tok"
  export ATOM_COMPASS_TOKEN_IDS=$tok/tok_warm
  local prefills=() decodes=()
  set -f
  for k in 0 1 2 3; do prefills+=(--prefill $(p_env "rdma$((2 * k)),rdma$((2 * k + 1))") -- $(args P)); done
  for k in 0 1 2 3; do decodes+=(--decode -- $(args D)); done
  "$T/scripts/compass/deploy.sh" "$1" run $FLAGS --kv-over-network --network "$X/link.json" \
    --step-linear "$STEP_P" --step-linear "$STEP_D" --host-laws "$HOST_P" --host-laws "$HOST_D" --device mi355x \
    --ptl disabled --store "$STORE" --mooncake-store "$X/mooncake_store_entry.json" "${prefills[@]}" "${decodes[@]}" \
    --router -- --dp-aware --prefill-policy cache_aware --decode-policy cache_aware --cache-threshold 1.0 \
    --balance-abs-threshold 0 --balance-rel-threshold 1.0 --atom-pd-rank-mapping-policy none --backend atom \
    --model-path "$MODEL" --disable-circuit-breaker --disable-health-check --disable-retries
}
client() {  # OUT: the railwarm into OUT.railwarm, then the graded client on OUT (SMOKE_S: both that many seconds)
  local rw=$1.railwarm
  mkdir -p "$rw"; cp "$1/server.json" "$rw/"
  AIPERF_EXTRA_ARGS="$RECIPE --random-seed 100" OMP_NUM_THREADS=4 "$T/scripts/compass/client.sh" "$rw" --agentx \
    --concurrency 64 --duration "${SMOKE_S:-$(cat "$X/rw_s.txt")}" --warmup-per-lane 2 > "$rw.client.log" 2>&1 || return
  AIPERF_EXTRA_ARGS="$RECIPE" OMP_NUM_THREADS=4 "$T/scripts/compass/client.sh" "$1" --agentx --concurrency 1228 \
    --duration "${SMOKE_S:-900}" --stop
}
