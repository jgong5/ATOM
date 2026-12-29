#!/bin/bash
# SPDX-License-Identifier: MIT
# spike/clock_flags/run.sh CELL SETTING OUT: one simulated run of CELL on this tree, every clock flag at this tree's
# default but SETTING's, from this tree's root in a timing container (P and Q: node2's xingjche_s4922_node2, CPUs 0-15;
# X: g08's xingjche_s4922_g08, CPUs 32-47; batch.sh holds the set's lock). Writes OUT/timing.json: wall stamps, exit codes and `measure.py sample`'s figures over the
# whole run (run-queue wait, own and outside load on the container's CPUs and on their sibling threads); logs in
# OUT.logs, with sample's rows in OUT.logs/load.jsonl.
#   CELL     x  8P16D C1228, as the sim-speed c1 canonical (x8p16d/b5/tiptree2, its runner b5/tiptree/bin/sim_tip.sh):
#               4 prefill `-tp 2` DP2 EP and 4 decode `-tp 4` DP4 instances, router LP, Mooncake Store; a rail warmup
#               client run (c 64, 194 s, OUT/railwarm), then the graded one (c 1228, 900 s). Its clients keep idle
#               connections 3600 s, not aiperf's 300 s: on node2 the graded warmup outlasted 300 s, and its 1,100 lanes
#               reconnecting at once flooded the router's port
#               jgong5/ATOM#6596: with ATOM_PD_EARLY_HANDOFF=0 in the cell's own environment and both sides' (the
#               three exports of #5338): r8 was recorded before ATOM's early handoff, which the tree simulates
#               whenever the variable is unset (#5264); on AAC spike/x6596/node.sh starts it, one run a container
#            p  DeepSeek-V4.1-Flash 1P1D c 256, cell P's graded point p_c256_r2, as agent_team/m3exit/kit/sim_p.sh
#            q  Qwen3.8-Flash-Next TP1 MTP 2 c 64, its Cell A (law q38a1r_sldsrpt), by `compass run` as its graded run
#   SETTING  default, no-local-grants, no-wide-local-grants, no-select-serve or decode-lead
#   OUT      an absent directory
# IN (default /data/xingjche/spk/4922/in) holds prep.sh's inputs; ATOMESH defaults to IN/atomesh, HARNESS_PYTHON to
# IN/../venv/bin/python. DURATION, for a smoke, shortens the graded client run (seconds; X's rail warmup then takes a
# fifth of it). The records' socket interface eno0 is lo here: node2 has none, and the engines' gloo groups only spend
# wall time on it.
set -u
CELL=${1:?cell} SETTING=${2:?setting} OUT=${3:?out}
T=$(cd "$(dirname -- "$0")/../.." && pwd) IN=${IN:-/data/xingjche/spk/4922/in}
case $SETTING in
default) FLAGS=() ;;
no-local-grants | no-wide-local-grants | no-select-serve | decode-lead) FLAGS=("--$SETTING") ;;
*) echo "run: unknown setting $SETTING" >&2; exit 2 ;;
esac
[[ -f $IN/$CELL/laws.env && ! -e $OUT ]] || { echo "run: no $IN/$CELL/laws.env, or $OUT exists" >&2; exit 2; }
. "$IN/$CELL/laws.env"   # the re-keyed tokens: STEP_P HOST_P STEP_D HOST_D, or STEP HOST
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T AITER_LOG_LEVEL=WARNING WAIT_S=3600 GIT_CONFIG_COUNT=1 \
    GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*' ATOMESH=${ATOMESH:-$IN/atomesh} \
    HARNESS_PYTHON=${HARNESS_PYTHON:-$IN/../venv/bin/python}
ulimit -n 1048576 2>/dev/null || ulimit -n 65536
LAWS=(--device mi355x --ptl disabled --store "$IN/$CELL/store")
RECIPE="--stats-interval 30 --failed-request-threshold 0.10 --num-dataset-entries 393 --slice-duration 1.0 --tokenizer-trust-remote-code"
set -f
case $CELL in
x)  # sim_tip.sh's deployment, environment (x8p16d/x8.env) and clients
    export MODEL=/share_nfs/xingjche/x8p16d/models/dsv41 TRACES=/share_nfs/xingjche/x8p16d/inputs/cc/traces.jsonl
    COMMON="AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1 ATOM_FRONTEND_PREFIX_HASH=1 ATOM_DP_SESSION_AFFINITY=0
      ATOM_USE_CUSTOM_ALL_GATHER=0 ATOM_DSPARK_DISABLE_COMPILE=1 ATOM_DISABLE_MMAP=true PYTHONUNBUFFERED=1 NCCL_DEBUG=WARN
      MC_LOG_LEVEL=INFO ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 MC_NUM_QP_PER_EP=1 HSA_ENABLE_IPC_MODE_LEGACY=1
      MOONCAKE_DISABLE_HIP_DMABUF=1 MC_GID_INDEX=1 MC_IB_TC=104 ATOM_MOONCAKE_MATCHED_RAILS=auto NCCL_IB_DISABLE=0
      NCCL_IB_GID_INDEX=1 NCCL_IB_TC=104 NCCL_SOCKET_IFNAME=eno0 GLOO_SOCKET_IFNAME=eno0 ATOM_ENABLE_METRICS_DEVICE_TIMER=1"
    COMMON="$(echo ${COMMON//eno0/lo}) ATOM_PD_EARLY_HANDOFF=0"
    export $COMMON PREFILL_ENV=$COMMON DECODE_ENV=$COMMON ATOM_HOST_IP=127.0.0.1
    export AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1 \
        AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
        AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300 AIPERF_HTTP_TCP_USER_TIMEOUT=900000 AIPERF_HTTP_KEEPALIVE_TIMEOUT=3600 \
        TOKENIZERS_PARALLELISM=false
    args() {  # P | D: x8.env's args
        local w=4 hbm=0.75 seqs=128 batch=1024 chunk=16384 capture='[1,2,4,8,16,24,32,48,64,96,128]' ep= lb="--dp-load-balance least_requests"
        [[ $1 == D ]] || { w=2 hbm=0.85 seqs=64 batch=32768 chunk=65536 capture='[1,2,4,8,16,24,32,40,48,64]' ep=--enable-expert-parallel lb="--dp-load-balance share_cache"; }
        echo --model $MODEL --trust-remote-code -tp $w --enable-dp-attention $ep --moe-backend standard \
            --all2all-backend high-throughput $lb --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization $hbm \
            --max-num-seqs $seqs --max-num-batched-tokens $batch --attn-prefill-chunk-size $chunk --enable_prefix_caching \
            --block-size 16 --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL \
            --cudagraph-capture-sizes "$capture" --method dspark --num-speculative-tokens 5 --tool-call-parser dsml_v41 \
            --dspark-config '{"confidence_schedule":false}' --spec-decode-acceptance-length 3.51 --disable-uvicorn-access-log
    }
    p_env() {  # NICS: the record's Store variables (stated; the Store entry prices the Store)
        local x=$(printf '{"mooncake_store.master":"10.19.0.148:27151","mooncake_store.metadata":"http://10.19.0.148:27180/metadata","mooncake_store.protocol":"rdma","mooncake_store.local_hostname":"10.19.0.148","mooncake_store.rdma_devices":"%s","mooncake_store.owner_rdma_devices":"","mooncake_store.load_pool_mib":1024,"mooncake_store.save_pool_mib":1024}' "$1")
        echo --env ATOM_KV_OFFLOAD=mooncake_store --env "ATOM_KV_OFFLOAD_EXTRA_CONFIG=$x" --env OFFLOAD_MIN_LOAD_TOKENS=512 \
            --env OFFLOAD_LOAD_WORKERS=4 --env OFFLOAD_COPY_WORKERS=4
    }
    SERVER=("$T/scripts/compass/deploy.sh" "$OUT" run "${FLAGS[@]}" --kv-over-network --network "$IN/x/src/inputs/link.json"
        --step-linear "$STEP_P" --step-linear "$STEP_D" --host-laws "$HOST_P" --host-laws "$HOST_D" "${LAWS[@]}"
        --mooncake-store "$IN/x/src/inputs/mooncake_store_entry.json")
    for k in 0 1 2 3; do SERVER+=(--prefill $(p_env "rdma$((2 * k)),rdma$((2 * k + 1))") -- $(args P)); done
    for k in 0 1 2 3; do SERVER+=(--decode -- $(args D)); done
    SERVER+=(--router -- --dp-aware --prefill-policy cache_aware --decode-policy cache_aware --cache-threshold 1.0
        --balance-abs-threshold 0 --balance-rel-threshold 1.0 --atom-pd-rank-mapping-policy none --backend atom
        --model-path $MODEL --disable-circuit-breaker --disable-health-check --disable-retries)
    rail=194; [[ -z ${DURATION:-} ]] || rail=$((DURATION / 5))
    RAIL=(--agentx --concurrency 64 --duration $rail --warmup-per-lane 2)
    CLIENT=(--agentx --concurrency 1228 --duration ${DURATION:-900} --stop) ;;
p)  # sim_p.sh: the record's variables, switches and deployment, less COMPASS_NIC_MODEL: this tree's prefill answers
    # early by default (ATOM_PD_EARLY_HANDOFF, the run file's kv_early_handoff), under which decode posts no P->D write
    # for the NIC model to price, and the run refuses the switch (compass/engines/atom/kv/fabric.py)
    S=$IN/p/src/runs/p/p_c256_r2/logs
    while IFS= read -r kv; do export "${kv//eno0/lo}"; done < <(grep -E '^(PREFILL_ENV|DECODE_ENV|MODEL|TRACES|AIPERF_[A-Z_]+|TOKENIZERS_PARALLELISM|ATOM_(MONO_ENABLE|FRONTEND_PREFIX_HASH|DP_SESSION_AFFINITY|USE_CUSTOM_ALL_GATHER|DSPARK_DISABLE_COMPILE|DISABLE_MMAP|DSV41_MOE_FP8_ACTIVATIONS)|AITER_LOG_LEVEL)=' "$S/env.txt")
    export WAIT_S=7200 PREFIX_S=300 COMPASS_HOST_QUEUE=1 COMPASS_DP_DUMMY_NO_DRAFT=1 COMPASS_TOKENIZER_GIL=1 \
        COMPASS_DP_WAKE_ASYM=1 COMPASS_HTTP_INTAKE_UVLOOP=1 COMPASS_ROUTER_POOL=1 COMPASS_ROUTER_SEED_FROM_ORDER=1 \
        COMPASS_STORE_OWNER_MODEL=1 COMPASS_INTAKE_HULL_EXTRAP=1.10 COMPASS_HTTP_INTAKE_ORDER=send \
        COMPASS_RELAY_LATENCY=fixed COMPASS_COPY_CONTENTION=load COMPASS_LP_PLACE=2 COMPASS_HTTP_ADMIT=dsv41_cal2 \
        COMPASS_HARNESS_AIPERF_START=dsv41_cal2 COMPASS_P_WAKE=dsv41_cal1 \
        COMPASS_TOPOLOGY=$IN/p/src/sims/inputs/dsv41_cal_layoutA.json
    eval "REC=($(cat "$S/deploy_cmd.txt"))"   # deploy.sh REAL record <flags> <instances> --router -- <args>
    SERVER=("$T/scripts/compass/deploy.sh" "$OUT" run "${FLAGS[@]}" --kv-over-network --network "$IN/p/src/sims/inputs/link.json"
        --step-linear "$STEP_P" --step-linear "$STEP_D" --host-laws "$HOST_P" --host-laws "$HOST_D" "${LAWS[@]}"
        --mooncake-store "$IN/p/store_entry.json")
    i=3 router=0
    while ((i < ${#REC[@]})); do
        w=${REC[i]}
        if ((router)); then
            case $w in --request-timeout-secs | --prepare-queue-timeout-ms | --prepare-timeout-ms) i=$((i + 1)) ;; *) SERVER+=("$w") ;; esac
        else
            case $w in --kv-over-network) ;; --store | --gpu | --on | --host) i=$((i + 1)) ;; --router) router=1 SERVER+=("$w") ;; *) SERVER+=("$w") ;; esac
        fi
        i=$((i + 1))
    done
    SERVER+=(--disable-health-check --disable-retries)
    CLIENT=(--agentx --concurrency 256 --duration ${DURATION:-900} --stop) ;;
q)  # the graded run's own command (its run.json argv) and client (its client_run.json), its engine's recorded env;
    # its host law prices the prefill launch's short_log2 column, which this tree prices only under
    # COMPASS_HOST_SHORT_LAUNCH=1 (compass/engines/atom/launch_features.py) and refuses otherwise
    export MODEL=/share_nfs/models/Qwen/Qwen3.8-Flash-Next-FP8 TRACES=$IN/q/traces.jsonl ATOM_MONO_ENABLE=1 \
        COMPASS_HOST_SHORT_LAUNCH=1
    SERVER=("$T/scripts/compass/compass" run --step-linear "$STEP" --host-laws "$HOST" "${LAWS[@]}" "${FLAGS[@]}"
        --out "$OUT" -- --model "$MODEL" --trust-remote-code -tp 1 --kv_cache_dtype fp8 --index-cache-dtype bf16
        --block-size 64 --enable_prefix_caching --max-model-len 262144 --max-num-seqs 256 --max-num-batched-tokens 16384
        --gpu-memory-utilization 0.9 --method mtp --num-speculative-tokens 2 --spec-decode-acceptance-length 1.88)
    RECIPE= CLIENT=(--agentx --concurrency 64 --duration ${DURATION:-1800} --stop) ;;
*) echo "run: unknown cell $CELL" >&2; exit 2 ;;
esac
set +f
stamp() { date +%s.%N; }
mkdir -p "$OUT.logs"
if [[ $CELL == x ]]; then   # a fresh copy of the token store: the run writes whole-prompt entries into it
    cp -a "$IN/x/tok" "$OUT.tok" || exit 1
    export ATOM_COMPASS_TOKEN_IDS=$OUT.tok/tok_warm
fi
python3 "$T/spike/clock_flags/measure.py" sample "$OUT.logs/load.json" "$OUT.logs/stop" &
SAMPLER=$!
trap 'touch "$OUT.logs/stop"; wait $SAMPLER; rm -rf "$OUT.tok"' EXIT
t0=$(stamp)
cd /
"${SERVER[@]}" >"$OUT.logs/server.log" 2>&1 &
SPID=$!
until [[ -s $OUT/server.json ]]; do
    kill -0 $SPID 2>/dev/null || { echo "run: the server left before it answered" >&2; exit 1; }
    sleep 2
done
t_up=$(stamp)
if [[ $CELL == x ]]; then
    mkdir -p "$OUT/railwarm" && cp "$OUT/server.json" "$OUT/railwarm/"
    AIPERF_EXTRA_ARGS="$RECIPE --random-seed 100" OMP_NUM_THREADS=4 "$T/scripts/compass/client.sh" "$OUT/railwarm" \
        "${RAIL[@]}" >"$OUT.logs/railwarm.log" 2>&1
    echo "railwarm rc=$?" >>"$OUT.logs/rc"
fi
t_graded=$(stamp)
AIPERF_EXTRA_ARGS="$RECIPE" OMP_NUM_THREADS=4 "$T/scripts/compass/client.sh" "$OUT" "${CLIENT[@]}" >"$OUT.logs/client.log" 2>&1
crc=$?
wait $SPID
src=$?
t_end=$(stamp)
touch "$OUT.logs/stop"
wait $SAMPLER
trap 'rm -rf "$OUT.tok"' EXIT
echo "client rc=$crc server rc=$src" >>"$OUT.logs/rc"
python3 - "$OUT/timing.json" "$OUT.logs/load.json" "$CELL" "$SETTING" "$(git -C "$T" rev-parse HEAD)" "$t0" "$t_up" \
    "$t_graded" "$t_end" $crc $src <<'EOF'
import json, sys
out, load, cell, setting, head, t0, up, graded, end, crc, src = sys.argv[1:]
t0, up, graded, end = map(float, (t0, up, graded, end))
json.dump({"cell": cell, "setting": setting, "head": head, "start": t0, "startup_s": up - t0,
           "graded_start_s": graded - t0, "wall_s": end - t0, "client_rc": int(crc), "server_rc": int(src),
           **json.load(open(load))}, open(out, "w"), indent=1)
EOF
((crc == 0 && src == 0))
