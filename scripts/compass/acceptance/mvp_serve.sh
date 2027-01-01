# shellcheck shell=bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# The serve and the aiperf load mvp.sh's simulated run and mvp_compare.sh's
# real one share, the warm-up of that one and of the recorded serves of vllm_laws.sh
# and sglang_laws.sh, the prefill-decode pair behind atomesh of `mvp.sh pd`, and those
# two scripts' stages.
# Sourced in the engine's container and on the docker host, where mvp_width is used and
# mvp_gpu and what follows it.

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

# mvp_lawful ENGINE CONFIG [LAYOUT]: exits 2 where no laws of a run's LAWS price CONFIG.
mvp_lawful() {
    [[ "$*" =~ ^(vllm|sglang)\ (tp1|tp2|dp2|pd\ tp1)\ *$ ]] || { echo "$0: LAWS price no $*" >&2; exit 2; }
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

# mvp_loops MODEL PORT SEED OUT: the closed loops of sglang_laws.py that follow the
# conversation of the caller's engine under LAWS: one client run, on the clock of the run
# ATOM_COMPASS_RUN names, if any. OUT gets a line a request, or OUT.apart.
mvp_loops() { python3 "$(dirname "${BASH_SOURCE[0]}")/sglang_laws.py" loops "127.0.0.1:$2" "$1" "$3" "$4" "$engine" ${servers[1]:+pd}; }

# mvp_small_copy ENGINE GPU: builds on HIP's GPU the kernels SGLang copies inputs by.
# SGLang copies a prefill's inputs by a Triton kernel built for each kind of token
# count, batch size (1, a multiple of 16, neither) and KV slot offset (even, odd) at
# its first use. Which ones a warm-up meets depends on how requests batch, so all are
# built here, into the disk cache the servers read.
mvp_small_copy() {
    [ "$1" != sglang ] || HIP_VISIBLE_DEVICES=$2 python3 -c 'from itertools import product
import torch
from sglang.kernels.ops.memory.small_copy import try_small_copy
def zeros(n): return torch.zeros(n, dtype=torch.int64, device="cuda")
for tokens, batch, slot in product((1, 64, 65), (1, 2, 16), (0, 1)):
    sizes = [tokens] * 3 + [batch] * 2
    srcs = [zeros(n) for n in sizes]
    srcs[2] = zeros(slot + tokens)[slot:]
    assert try_small_copy([zeros(n) for n in sizes], srcs), (tokens, batch, slot)' >small_copy.log 2>&1 ||
        { echo "mvp: building SGLang's input-copy kernels failed, see small_copy.log in $PWD" >&2; exit 1; }
}

# mvp_out NAME: opens 3 on NAME.log, and for a pair's side on server.log, by whole lines in order.
mvp_out() { if [ "$1" = server ]; then exec 3>server.log; else exec 3> >(exec sed -u "w $1.log" >>server.log); fi; }

# mvp_side ENGINE prefill|decode PORT: for the server on PORT, sets side, the
# flags that make it that side of a pair at the DP and TP widths dp and tp, and
# adds its URL to workers, the router's. vLLM's connector moves the KV by kv_backend, else RDMA.
mvp_side() {
    local ranks=$((dp * tp)) role=kv_producer
    side=() workers+=("--$2" "http://127.0.0.1:$3")
    if [ "$1" = vllm ]; then
        [ "$2" = prefill ] || role=kv_consumer
        # An idle connection of the router would time out on the run's clock.
        export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=1000000
        side=(--kv-transfer-config "{\"kv_connector\": \"MoRIIOConnector\", \"kv_role\": \"$role\",
            \"kv_connector_extra_config\": {\"read_mode\": true, \"backend\": \"${kv_backend:-rdma}\", \"host_ip\": \"127.0.0.1\", \"http_port\": $3,
            \"handshake_port\": $(compass_held_port $ranks), \"notify_port\": $(compass_held_port $ranks)}}")
    else
        side=(--disaggregation-mode "$2" --disaggregation-bootstrap-port "$(compass_held_port)")
        # The router's prefill worker is its URL and its bootstrap port.
        [ "$2" = decode ] || workers+=("${side[-1]}")
        # SGLang's default decode pool leaves an MI308X too little for the attention
        # workspace it sizes by requests times context: at TP2 it runs out of memory.
        [ "$2" = prefill ] || side+=(--mem-fraction-static 0.75)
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

# mvp_routed ATOMESH: starts atomesh on the caller's port, and waits until it answers.
mvp_routed() {
    mvp_router_flags "$engine"
    mvp_router "$1" "$port" --prometheus-port "$(compass_held_port)" >router.log 2>&1 &
    pid[router]=$! late=router
    routing() { curl -sf --max-time 10 "http://127.0.0.1:$port/v1/models" >>kill.log 2>&1; }
    mvp_up "$wait_s" routing router "${servers[@]}"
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

# warm ADDRESS MODEL RANKS SECONDS PASS: sends the server at ADDRESS each prompt once for
# each of its RANKS DP ranks, which take them in turn. SGLang builds one attention
# kernel at the first prefill of many tokens and one at the first of a single
# token, as the repeated prompt leaves. The Triton kernels that copy the indices of
# a prefill's KV slots build once for slots at an even place in the free list and
# once at an odd one, where 65 prompt tokens and 9 new ones, the last without a
# slot, put the second prompt. A prefill server has no new ones, and takes a prompt
# twice where decode has two ranks, which leaves an even place: "warm" grows by 3
# tokens a pass, so that a later pass copies new tokens from an odd one. No chat
# prompt starts with these. A chat request takes top_k and top_p from the model's
# generation_config.json, and the first to set them loads PyTorch's sort, clamp, min,
# max, bitwise and scatter kernels: these are the values of Qwen3-8B, the one model
# served here.
# SGLang copies a prefill's inputs by another kernel once a chunk passes 8192 tokens.
# A vLLM pair's attention builds one kernel for prompts of 256 tokens or more, and past 512
# tokens of context one for each count of segments, 8 to 128, it splits the context
# into: a decode more the longer its context, here 16, 32, 64 and 128, and a prefill
# fewer the more tokens its cached prefix leaves, here 5, 10, 20, 40, 80 and 176. A
# single vLLM server runs another attention, whose one prefill kernel any of these builds.
warm() {
    local prompt prompts=("warm $((64 + 3 * $5))" "heat 64" "heat 64")
    if [ "$engine" = sglang ]; then prompts+=("heat 10200"); else prompts+=("heat "{600,1200,3000,6016,6020,6025,6035,6055,6095,6255}); fi
    for prompt in "${prompts[@]}"; do
        curl -sSf --fail-early -m "$4" "http://$1/v1/completions?[1-$3]" -H "Content-Type: application/json" \
            -d "{\"model\": \"$2\", \"prompt\": \"$(printf "${prompt% *} %.0s" $(seq "${prompt#* }"))\", \"max_tokens\": 9, \"top_k\": 20, \"top_p\": 0.95}" || return
    done
}
# warmed: whether every rank took the prompts of warm: each rank of the one SGLang
# server or its prefill, by its log, the long one, one again, and new tokens from an
# even and from an odd place of its free list; and each vLLM server, by its
# count of prompt tokens, in one pass: warm's come to 47506 at the first and to 3 more
# at each later one. A sum over passes could hide a prompt a rank never took. An SGLang
# prefill takes them at random, not in turn: its rank comes from the bootstrap room,
# which atomesh draws.
warmed() {
    local i rc=0
    if [ "$engine" = sglang ]; then
        awk -v ranks="${dps[${servers[0]}]}" -v decoded=$(($# == 1 ? 8 : 0)) '/Prefill batch/ {
            rank = match($0, / DP[0-9]+/) ? substr($0, RSTART, RLENGTH) : ""
            match($0, /#new-token: [0-9]+/)
            new = substr($0, RSTART + 12, RLENGTH - 12) + 0
            if (new > 1 && new <= 8192 && new % 16) at[rank, place[rank] % 2] = 1
            place[rank] += new + decoded
            again[rank] += new == 1
            long[rank] += new > 8192
        } END { for (rank in place) n += ((rank, 0) in at) && ((rank, 1) in at) && again[rank] && long[rank]; exit n < ranks }' "${servers[0]}.log"
        return
    fi
    for i in "${!servers[@]}"; do
        # Every server is read after every pass, so that a rank's last two lines are one pass apart.
        curl -sf -m 10 --retry 5 "http://127.0.0.1:${ports[i]}/metrics" | grep '^vllm:prompt_tokens_total' >>"${servers[i]}.tokens" ||
            { echo "mvp: ${servers[i]} gave no count of prompt tokens, see its log in $dir" >&2; exit 1; }
        awk -v ranks="${dps[${servers[i]}]}" '{ gain[$1] = $2 - last[$1]; last[$1] = $2; pass[$1]++ }
            END { for (rank in gain) n += gain[rank] >= 47503 + 3 * pass[rank]; exit n < ranks }' "${servers[i]}.tokens" || rc=1
    done
    return $rc
}
waited() { for ((i = 0; i < $2; i++)); do kill -0 "$1" >>kill.log 2>&1 || return 0; sleep 1; done; return 1; }

# mvp_warm CONFIG...: warms the servers of CONFIG... until `warmed`. It, `warm` and
# `warmed` read the caller's engine, servers, ports, dps, dir, port, model, ranks and wait_s.
mvp_warm() {
    local i
    for ((i = 0; i < 20; i++)); do
        warm "127.0.0.1:$port" "$model" "$ranks" "$wait_s" "$i" >>warm.log 2>&1 ||
            { echo "mvp: the warm-up failed, see warm.log and the logs of ${servers[*]} in $dir" >&2; exit 1; }
        ! warmed "$@" || break
    done
    ((i < 20)) || { echo "mvp: the warm-up did not reach every rank, see the logs of ${servers[*]} in $dir" >&2; exit 1; }
}

# On the docker host, beside mvp_env.sh in here:
# mvp_gpu ENGINE CONTAINER MODEL ARG...: makes CONTAINER by mvp_env.sh with the GPUs,
# MODEL, ARG... and MVP_RUN_ARGS, a word list, for `docker run`, when absent.
mvp_gpu() {
    [ -z "$(docker ps -aq --filter "name=^$2\$")" ] || return 0
    MVP_CONTAINER=$2 MVP_RUN_ARGS="--device /dev/kfd --device /dev/dri --group-add video --ulimit core=0 -v $3:$3:ro ${*:4} ${MVP_RUN_ARGS:-}" \
        "$here/mvp_env.sh" "$1"
}
# mvp_smi CONTAINER COMMAND...: runs COMMAND in CONTAINER with this tree's compass and the
# host's rocm-smi, which the engine's image does not ship: `docker run` mounts its ROCm.
mvp_smi() {
    docker exec -i -w / -e PYTHONPATH="$root" "$1" bash -c 'PATH=$PATH:$0/bin exec "$@"' "$(readlink -f /opt/rocm)" "${@:2}"
}
# mvp_image CONTAINER: prints the digest of the image CONTAINER runs.
mvp_image() { docker inspect -f '{{.Config.Image}}' "$1" | grep -o 'sha256:[0-9a-f]*$'; }

# For vllm_laws.sh and sglang_laws.sh, which set `here` and `root`:
# mvp_laws ENGINE STAGES STAGE...: sets out, model, rec, gpu and at from the environment
# ENGINE_laws.sh's head tells of, and makes the container rec when absent. GPUS names the
# caller's `cards` cards, 1 where it sets none. A STAGE that is not of the word list
# STAGES exits 2 with that head's.
# shellcheck disable=SC2034 # read by the caller
mvp_laws() {
    laws=$1_laws
    local engine=$1 stages=$2 stage
    shift 2
    : "${MODEL:?MODEL names the directory of Qwen3-8B, weights included}" "${TRACES:?TRACES names traces.jsonl of cc-traces-256k}"
    : "${GPUS:?GPUS names the cards, as HIP_VISIBLE_DEVICES}" "${OUT:?OUT names the directory of the results}"
    [[ $GPUS =~ ^[0-9]+(,[0-9]+){$((${cards:-1} - 1))}$ ]] || { echo "$laws: GPUS=$GPUS is not ${cards:-1} card(s)" >&2; exit 2; }
    for stage; do
        [[ " $stages " == *" $stage "* ]] || { sed -n "/^# $laws.sh \[/,/^#\$/s/^# //p" "$0" >&2; exit 2; }
    done
    model=$(readlink -f -- "$MODEL")
    mkdir -p "$OUT"
    out=$(cd "$OUT" && pwd)
    export MVP_CONTAINER=${MVP_CONTAINER:-compass_mvp_$engine}
    rec=${MVP_CONTAINER}_rec
    mvp_mounts "$engine" "$rec"
    gpu=$(mvp_smi "$rec" python3 "$here/vllm_laws.py" gpu "$GPUS")
    at=(--host "$(hostname)" --image "$(mvp_image "$rec")")
}
# mvp_mounts ENGINE CONTAINER: makes CONTAINER with the GPUs and `out` when absent.
mvp_mounts() {
    local rocm
    rocm=$(readlink -f /opt/rocm)
    mvp_gpu "$1" "$2" "$model" -v "$rocm:$rocm:ro" -v "$out:$out" && docker exec "$2" test -d "$out" ||
        { echo "$laws: $2 was not made, or does not mount $out" >&2; exit 2; }
}
# mvp_beside ENGINE CONFIG...: mvp_compare.sh under out's laws. The cards' and the host's state is
# read beside its real serve, whose container alone shows the engine's processes; the
# recorder writes the recorded one's.
mvp_beside() {
    local rc=0 real
    export MVP_GPU_CONTAINER=${MVP_GPU_CONTAINER:-${MVP_CONTAINER}_gpu}
    real=$MVP_GPU_CONTAINER
    mvp_mounts "$1" "$real"
    mvp_smi "$real" python3 "$here/vllm_laws.py" card "$gpu" "$out/card.json" &
    LAWS=$out/laws OUT=$out/compare "$here/mvp_compare.sh" "$@" || rc=$?
    docker exec "$real" pkill -f "vllm_laws.py card $gpu $out/card.json"
    wait $! && return $rc
}
# mvp_stages STAGE...: runs the caller's functions of these names, each into its log.
# Exits with the first exit code that is not 0, or with mvp_compare.sh's 3 past its bar
# once the stages after `compare` ran: a miss is reported with its split.
mvp_stages() {
    local stage rc missed=0
    for stage; do
        echo "$laws: $stage, $(date -u +%FT%TZ)"
        rc=0
        "$stage" > >(tee "$out/$stage.log") 2>&1 || rc=$?
        docker exec "$rec" chown -R "$(id -u):$(id -g)" "$out"
        [ "$stage $rc" != "compare 3" ] || missed=3 rc=0
        [ $rc = 0 ] || { echo "$laws: $stage exited $rc, see $out" >&2; exit $rc; }
    done
    exit $missed
}
