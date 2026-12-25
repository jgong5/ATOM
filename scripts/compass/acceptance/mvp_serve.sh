# shellcheck shell=bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# The serve and the aiperf load mvp.sh's simulated run and mvp_compare.sh's
# real one share, and the prefill-decode pair behind atomesh of `mvp.sh pd`.
# Sourced on the docker host (mvp_width alone) and in the engine's container.

# mvp_width ENGINE CONFIG: sets width, the engine's flags for CONFIG, and dp
# and tp; exits 2 with the caller's usage for a pair it does not name. vLLM is
# eager with its extensible KV cache off, but for its default starts.
# shellcheck disable=SC2034 # read by the caller
mvp_width() {
    local eager=(--enforce-eager --no-enable-extensible-kv-cache)
    [[ $2 != default* ]] || eager=()
    case $1:$2 in
    vllm:tp1 | vllm:default) width=("${eager[@]}") dp=1 tp=1 ;;
    vllm:tp2 | vllm:default_tp2) width=("${eager[@]}" --tensor-parallel-size 2) dp=1 tp=2 ;;
    vllm:dp2 | vllm:default_dp2) width=("${eager[@]}" --data-parallel-size 2 --api-server-count 1) dp=2 tp=1 ;;
    sglang:tp1) width=() dp=1 tp=1 ;;
    sglang:tp2) width=(--tp-size 2) dp=1 tp=2 ;;
    sglang:dp2) width=(--dp-size 2) dp=2 tp=1 ;;
    *)
        echo "usage: $0 vllm|sglang tp1|tp2|dp2${usage_pd:-}, or $0 vllm default|default_tp2|default_dp2" >&2
        exit 2
        ;;
    esac
}

# The servers' context: traces outgrow Qwen3-8B's 40960 tokens.
mvp_context=262144

# mvp_server ENGINE MODEL PORT FLAG...: becomes the engine's server, so run it
# in the background: $! is then its process group, which its workers stop with.
mvp_server() {
    local engine=$1 model=$2 port=$3
    shift 3
    if [ "$engine" = vllm ]; then
        VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 exec setsid vllm serve "$model" --host 127.0.0.1 --port "$port" \
            --max-model-len "$mvp_context" "$@"
    else
        SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 SGLANG_TIMEOUT_KEEP_ALIVE=1000000 exec setsid \
            python3 -m sglang.launch_server --model-path "$model" --host 127.0.0.1 --port "$port" \
            --skip-server-warmup --context-length "$mvp_context" "$@"
    fi
}

# mvp_aiperf MODEL PORT TRACES DIR WAIT_S DURATION_S START...: aiperf, started
# by the command START, drives the server on PORT into DIR/artifacts.
mvp_aiperf() {
    local model=$1 port=$2 traces=$3 dir=$4 wait_s=$5 duration=$6
    shift 6
    # aiperf reads the tokenizer from the model directory, which it refuses offline.
    (unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
        AIPERF_DATASET_MMAP_BASE_PATH=$dir AIPERF_RECORD_STRIP_PAYLOAD_BYTES=true exec timeout "$((wait_s + duration))" \
            "$@" profile --url "127.0.0.1:$port" --model "$model" --tokenizer "$model" \
            --input-file "$traces" --artifact-dir "$dir/artifacts" --export-level raw \
            --endpoint-type chat --custom-dataset-type weka_trace --concurrency 1 --benchmark-duration "$duration" \
            --random-seed 20260707 --scenario inferencex-agentx-mvp --unsafe-override --streaming \
            --use-server-token-count --extra-inputs ignore_eos:true --no-server-metrics --no-gpu-telemetry \
            --ui none --trajectory-start-min-ratio 0 --trajectory-start-max-ratio 0)
}

# mvp_side ENGINE prefill|decode PORT: for the server on PORT, sets side, the
# flags that make it that side of a pair at the DP and TP widths dp and tp, and
# adds its URL to workers, the router's.
mvp_side() {
    local ranks=$((dp * tp)) role=kv_producer
    side=() workers+=("--$2" "http://127.0.0.1:$3")
    if [ "$1" = vllm ]; then
        [ "$2" = prefill ] || role=kv_consumer
        # An idle connection of the router would time out on the run's clock.
        export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=1000000
        side=(--kv-transfer-config "{\"kv_connector\": \"MoRIIOConnector\", \"kv_role\": \"$role\",
            \"kv_connector_extra_config\": {\"read_mode\": true, \"host_ip\": \"127.0.0.1\", \"http_port\": $3,
            \"handshake_port\": $(compass_held_port $ranks), \"notify_port\": $(compass_held_port $ranks)}}")
    else
        side=(--disaggregation-mode "$2" --disaggregation-bootstrap-port "$(compass_held_port)")
        # The router's prefill worker is its URL and its bootstrap port.
        [ "$2" = decode ] || workers+=("${side[-1]}")
    fi
}

# mvp_router_flags ENGINE: sets router, atomesh's flags for a pair of ENGINE's
# servers: its dispatch, and no detector or retry on the wall clock.
mvp_router_flags() {
    router=(--backend "$1" --policy random --disable-health-check --disable-circuit-breaker --disable-retries
        --log-level info)
    [ "$1" != vllm ] || router+=(--vllm-kv-connector moriio-read)
}

# mvp_router ATOMESH PORT FLAG...: becomes atomesh on PORT, before workers.
mvp_router() {
    local atomesh=$1 port=$2
    shift 2
    exec "$atomesh" launch --host 127.0.0.1 --port "$port" --pd-disaggregation "${workers[@]}" "${router[@]}" "$@"
}

# mvp_up WAIT_S READY NAME...: waits until the command READY succeeds. Fails,
# naming it and its exit code, once a process of NAME... leaves (its pid is
# pid[NAME], its log NAME.log here), and after WAIT_S seconds, naming late, the
# process READY waits for, where it sets that.
mvp_up() {
    local wait_s=$1 ready=$2 i name gone=
    shift 2
    for ((i = 0; i < wait_s; i++)); do
        for name; do
            if ! kill -0 "${pid[$name]}" >>kill.log 2>&1; then
                wait "${pid[$name]}"
                echo "mvp: $name exited $? as the run started, see $PWD/$name.log" >&2
                gone=1
            fi
        done
        [ -z "$gone" ] || return 1
        ! "$ready" || return 0
        sleep 1
    done
    echo "mvp: not every one of $* in $PWD is up after $i s${late:+: $late is not}" >&2
    return 1
}

# mvp_left WAIT_S NAME...: waits WAIT_S seconds for each of NAME... to leave.
# Fails where one stays, or with the first exit code that is not 0, naming it.
mvp_left() {
    local wait_s=$1 i name one rc=0
    shift
    for name; do
        for ((i = 0; i < wait_s; i++)); do kill -0 "${pid[$name]}" >>kill.log 2>&1 || break; sleep 1; done
        ((i < wait_s)) || { echo "mvp: $name in $PWD is up $wait_s s after aiperf" >&2; return 1; }
        one=0
        wait "${pid[$name]}" || one=$?
        ((one == 0)) || echo "mvp: $name exited $one, see $PWD/$name.log" >&2
        rc=$((rc ? rc : one))
    done
    return $rc
}
