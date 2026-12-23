# pair.sh, sourced: the PD cells' sides as the record kit and pair/record.sh take them, from args.sh.
# P: Perry's p752/depa2/a_c8/real1/run.json variables whole, Mooncake producer on the Store
# (rec.sh adds ATOM_KV_OFFLOAD_EXTRA_CONFIG, MC_TCP_BIND_ADDRESS and ATOM_HOST_IP per lease), and
# OFFLOAD_PROFILE=1, whose Store timings the Store entry is fitted on; D: #5075's engine variables
# whole, Mooncake consumer. Both: ATOM_MOONCAKE_MATCHED_RAILS=auto, MC_GID_INDEX=1 (AAC's RoCE GID is
# the IPv6 ULA at index 1) and Mooncake's transport settings below, KV_EXTRA rdma. The router and client as args.sh states them.
. "$(dirname "${BASH_SOURCE[0]}")/../args.sh"
# Mooncake's transport on AAC as #5333's two-node records ran it (arm A's settings, none an engine key):
# the Store offload refuses a Mooncake process without MC_NUM_QP_PER_EP=1, the decode's included.
# COMPASS_KEEP_COMPILED=1: each start reuses its configuration's kept Triton, Inductor and compiled-graph
# cache (on the node's NVMe), so a record's points compile nothing an earlier start compiled
COMMON_ENV="${ENGINE_ENV[*]} ATOM_MOONCAKE_MATCHED_RAILS=auto MC_GID_INDEX=1 MC_NUM_QP_PER_EP=1 MC_DISABLE_HIP=1
 MOONCAKE_DISABLE_HIP_DMABUF=1 HSA_ENABLE_IPC_MODE_LEGACY=1 MC_TRANSFER_TIMEOUT=300 MC_RDMA_NOTIFY_ENABLED=0
 COMPASS_KEEP_COMPILED=1"
PREFILL_ENV="$COMMON_ENV TRITON_CACHE_AUTOTUNING=1 TRITON_CACHE_DIR=/root/.triton/cache ATOM_COMPASS_PARITY_WRITE_THROUGH=0
 ATOM_KV_OFFLOAD=mooncake_store OFFLOAD_PROFILE=1"
DECODE_ENV=$COMMON_ENV
# P_MONO=0: P's engine runs without ATOM's mono decode kernels (ATOM_MONO_ENABLE=0); D keeps #5075's
PREFILL_ENV=${PREFILL_ENV/ATOM_MONO_ENABLE=1/ATOM_MONO_ENABLE=${P_MONO:-1}}
PREFILL_ARGS="${P_ARGS[*]} ${SERVE[*]}"
DECODE_ARGS="${D_ARGS[*]} ${SERVE[*]}"
ROUTER_ARGS="${ROUTER[*]} --request-timeout-secs 1800"
KV_EXTRA='{"protocol": "rdma"}'
# One line each: record.sh splits them on whitespace (the dspark config holds none).
for v in PREFILL_ENV DECODE_ENV PREFILL_ARGS DECODE_ARGS ROUTER_ARGS KV_EXTRA; do
    export "$v=$(echo ${!v})"
done
