# args.sh: sourced. Each side's ATOM arguments after --model, as the PD cells run them.
# P: Cell A v2's P configuration, DEPA2 (Perry's p752/depa2/a_c8/real1/run.json); D: its D, DPA4
# (#5075's). SERVE: the server-only arguments a record adds; a trace or a measure-ops unit drops
# them. ENGINE_ENV: the engine variables both sides' servers, traces and units run under (a trace
# keys its graphs by the performance environment, which a reader must match).
COMMON=(--trust-remote-code --enable-dp-attention --moe-backend standard --all2all-backend high-throughput
    --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization 0.85 --max-num-seqs 64
    --max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536 --enable_prefix_caching --block-size 16
    --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL)
DRAFT=(--method dspark --num-speculative-tokens 5 --dspark-config '{"confidence_schedule":false}'
    --spec-decode-acceptance-length 3.51)
P_ARGS=(-tp 2 --enable-expert-parallel "${COMMON[@]}" --cudagraph-capture-sizes "[1,2,4,8,16,24,32,40,48,64]" "${DRAFT[@]}")
D_ARGS=(-tp 4 "${COMMON[@]}" --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64]" "${DRAFT[@]}")
SERVE=(--tool-call-parser dsml_v41 --disable-uvicorn-access-log)
ENGINE_ENV=(AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1)
# The router between the sides (DSV41_MI355.md's Cell B): HTTP, no --dp-aware, so ATOM's own DP dispatch
# picks each side's rank. ROUTER_SIM: as a simulated run takes it, its wall-clock detectors off.
ROUTER=(--backend atom --model-path /models/dsv41 --policy cache_aware --prefill-policy cache_aware
    --decode-policy cache_aware --cache-threshold 1.0 --balance-abs-threshold 0 --balance-rel-threshold 1.0
    --disable-circuit-breaker)
ROUTER_SIM=("${ROUTER[@]}" --disable-health-check --disable-retries)
# side_args SIDE: sets ARGS and TP to SIDE's (P or D)
side_args() {
    case $1 in
    P) ARGS=("${P_ARGS[@]}") TP=2 ;;
    D) ARGS=("${D_ARGS[@]}") TP=4 ;;
    *) echo "side is P or D, not $1" >&2; return 2 ;;
    esac
}
