# M31PD: MiniMax-M3.1-Flash (Quark MXFP4) 1P1D: prefill -tp 1 x -pp 4 eager, decode -tp 4 with the indexer CP, DSpark 7
# tokens, a Mooncake Store, chunked P->D transfer. pit2/m31pd's step-linear 1P1D point A-1p1d-POINT as its point.json
# ran it (m31pd/xpyd/full/runs: deploy.sh and client.sh with their environment), at this tree, as #4928 and #5060 ran
# the same deployment at the tip: that point's store (store_xpyd; step 61eb9c870c2e and a467bca8ecac, host
# 33e78b2c6c3d and 74bf51f3f8bc) re-keyed to the tree's ATOM digest (IN/laws/M31PD.env, spike/send_floor/laws.sh), its
# network file and Store entry (IN/m31pd), the model's headers and drafter (IN/models/m31) and the cc traces
# (IN/traces/cc.jsonl, md5 equal to the point's). The record's NIC names (a node setting) become lo.
# POINT: c8 or c64, 900 s as recorded.
. "$IN/laws/M31PD.env"
export MODEL=$IN/models/m31 TRACES=$IN/traces/cc.jsonl HARNESS_PYTHON=$IN/venv-sim/bin/python WAIT_S=5400
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 MC_NUM_QP_PER_EP=1 MC_DISABLE_HIP=1 ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4=0 \
  NCCL_IB_DISABLE=1 RCCL_IB_DISABLE=1 NCCL_NET_PLUGIN=none GLOO_SOCKET_IFNAME=lo MORI_SOCKET_IFNAME=lo \
  NCCL_SOCKET_IFNAME=lo VLLM_PP_LAYER_PARTITION=16,16,16,12 ATOM_KV_OFFLOAD=mooncake_store OFFLOAD_LOAD_WORKERS=1 \
  OFFLOAD_MIN_LOAD_TOKENS=0 OFFLOAD_PROFILE=1 MC_MAX_MR_SIZE=1073741824
export PREFILL_KV_EXTRA='{"handshake_port":6301,"protocol":"rdma","enable_chunked_transfer":true,"chunked_admission_timeout_s":1500}'
export DECODE_KV_EXTRA='{"handshake_port":6301,"protocol":"rdma","ib_device":"rdma4,rdma5,rdma6,rdma7","pd_admission":{"enabled":true,"max_pending_kv_fraction":0.15,"num_reserved_decode_tokens":512}}'
export ATOM_KV_OFFLOAD_EXTRA_CONFIG='{"mooncake_store.master":"10.19.0.127:26051","mooncake_store.metadata":"http://10.19.0.127:26080/metadata","mooncake_store.owner_rdma_devices":"rdma4,rdma5,rdma6,rdma7","mooncake_store.local_hostname":"10.19.0.127","mooncake_store.protocol":"rdma"}'
M=(--model "$MODEL" --trust-remote-code --kv-cache-dtype nvfp4 --index-cache-dtype nvfp4 --block-size 128
  --max-model-len 1048576 --gpu-memory-utilization 0.9 --method dspark --draft-model "$MODEL/dspark"
  --num-speculative-tokens 7 --spec-decode-acceptance-length 4.04 --timeout-keep-alive 900)
serve() {  # OUT; M31PD_RARE_FULL_GC=0 (queue.sh's no-rare-gc, jgong5/ATOM#5758) leaves --rare-full-gc out
  local rare=(--rare-full-gc); [ "${M31PD_RARE_FULL_GC:-1}" = 0 ] && rare=()
  "$T/scripts/compass/deploy.sh" "$1" run --wide-local-grants --select-serve "${rare[@]}" --device mi355x \
    --ptl disabled --store "$STORE" --step-linear "$STEP_P" --step-linear "$STEP_D" --host-laws "$HOST_P" \
    --host-laws "$HOST_D" --mooncake-store "$IN/m31pd/mooncake_store.json" --network "$IN/m31pd/pit2-link.json" \
    --prefill -- "${M[@]}" --tensor-parallel-size 1 --pipeline-parallel-size 4 --enforce-eager --max-num-seqs 128 \
    --max-num-batched-tokens 8192 \
    --decode --on "env -u VLLM_PP_LAYER_PARTITION -u ATOM_KV_OFFLOAD -u ATOM_KV_OFFLOAD_EXTRA_CONFIG -u OFFLOAD_LOAD_WORKERS -u OFFLOAD_MIN_LOAD_TOKENS -u OFFLOAD_PROFILE -u MC_MAX_MR_SIZE ATOM_M3_INDEXER_CP=1" \
    -- "${M[@]}" --tensor-parallel-size 4 --max-num-seqs 256 --max-num-batched-tokens 16384 \
    --cudagraph-capture-sizes "[1,2,4,8,16,32,64,128,256]" \
    --router -- --backend atom --disable-health-check --disable-circuit-breaker --disable-retries \
    --prefill-policy cache_aware --decode-policy cache_aware
}
client() {  # OUT (SMOKE_S: that many graded seconds instead)
  "$T/scripts/compass/client.sh" "$1" --agentx --concurrency "${POINT#c}" --duration "${SMOKE_S:-900}" --stop
}
