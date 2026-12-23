# GLM-5.3_1P1D: Perry's cell B for GLM-5.3-Flash, 1P1D on one node (P -tp 4 eager, D -tp 4 with graphs to 256), its
# KV priced on the network file glmB-cal1-link (IN/glmB/link.json), graded as glmBcal3 (c128 glmBcal3w5, the same laws)
# at 45d500256: the law files law_P_cal2.json and law_D_cal3.json (Cell A's calv2a12345 laid out per side, each holding
# its host laws and memory readings), re-keyed to this tree by spike/lawfile_rekey.py into IN/glmB/rekeyed/ (the Ruling
# of 2026-12-16 06:39 UTC), and Cell A's store re-keyed to this tree (IN/laws/GLM.env).
# Switches no artifact records: COMPASS_PREFILL_WAITS_PREVIOUS=1, under which calv2a12345 was fitted; ATOM_PD_EARLY_HANDOFF=0,
# as the reals' ATOM (6eccd5dd4) had no early handoff. Client as GLM-5.3_TP4's (c512: grace 3600 s) but c128's 5 warmup
# requests a lane.
# POINT: c1 ... c512.
LAWS=$IN/laws/GLM.env MODEL=$IN/models/glm53 LAWFILES=$IN/glmB/rekeyed RUN_SWITCHES="COMPASS_PREFILL_WAITS_PREVIOUS=1 ATOM_PD_EARLY_HANDOFF=0"
case $POINT in c128) WARMUP=5 ;; c256) WARMUP=3 ;; c512) WARMUP=1 GRACE=3600 ;; esac
. "$(dirname "${BASH_SOURCE[0]}")/_perry.sh"
serve() {  # OUT: the graded sims' deploy.sh command, at this tree
  local m=(--model "$MODEL" --trust-remote-code -tp 4 --kv_cache_dtype fp8 --enable_prefix_caching --max-model-len 1048576
    --max-num-seqs 512) s=(--method mtp --num-speculative-tokens 3 --spec-decode-acceptance-length 2.34 --timeout-keep-alive 900)
  "$T/scripts/compass/deploy.sh" "$1" run --rare-full-gc --kv-over-network --network "$IN/glmB/link.json" \
    --step-linear "$LAWFILES/law_P_cal2.json" --step-linear "$LAWFILES/law_D_cal3.json" \
    --host-laws "$LAWFILES/law_P_cal2.json" --host-laws "$LAWFILES/law_D_cal3.json" \
    --device mi355x --ptl disabled --store "$STORE" \
    --prefill -- "${m[@]}" --max-num-batched-tokens 8192 --gpu-memory-utilization 0.85 --enforce-eager --level 3 \
    --cudagraph-mode FULL "${s[@]}" \
    --decode -- "${m[@]}" --max-num-batched-tokens 2048 --gpu-memory-utilization 0.94 --level 3 --cudagraph-mode FULL \
    --cudagraph-capture-sizes "[1,2,4,$(seq -s, 8 8 256)]" "${s[@]}" \
    --router -- --backend atom --log-level info --disable-health-check --disable-circuit-breaker --disable-retries \
    --prefill-policy round_robin --decode-policy round_robin --atom-pd-rank-mapping-policy none
}
