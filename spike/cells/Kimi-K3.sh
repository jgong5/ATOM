# Kimi-K3: Perry's Cell A (one node, TP8; DCP8 above c1), graded at c2ee1db10 (dash_k3/grade_c*_*.txt). POINT: c1, c8, c16,
# c32, c64, c72 or c128. Each point's recipe is /shared_nfs/perzhang/kimi/k3/env_k3_cell.sh's (c72: env_k3_agg.sh's CI
# agg cell), its engine environment and ATOM arguments as the graded sims ran them; the graded law, re-keyed to this tree
# by spike/laws_k3.sh and stating its prefill buckets by spike/laws_k3b.sh (IN/laws_b/K3A.env: kmergeD-WL-mad8 at c1,
# -pw at c8-c32, main-pw at c64/c128; IN/laws_b/K3F.env: kmergeWL-final at c72); above c1, the graded DCP config, which
# the laws were fitted under, stated (--dcp-config: comm_backend a2a; the head's default, auto, takes mailbox on gfx950,
# which it refuses those laws for); COMPASS_PREFILL_WAITS_PREVIOUS=1 for the -pw laws, as k3/sim/sim_run.sh set it; the point's
# LMCache offload entry (RS/offload/cC.json) where the recipe offloads; the graded draw s1 (send-order seed 1), agentx
# for 3600 s with 10 warmup requests a lane, as k3/sim/sim_run.sh ran it.
C=${POINT#c}
_T=$T _R=${R-}
. /shared_nfs/perzhang/kimi/k3/env_k3_cell.sh "$C" > /dev/null || return 2
export T=$_T; R=$_R
RS=/shared_nfs/perzhang/kimi/data/k3-cellA
unset COMPASS_PREFILL_WAITS_PREVIOUS COMPASS_HARNESS_SEND_ORDER_SEED
case $C in
  1)          . "$IN/laws_b/K3A.env"; STEP=$STEP_1;   HOST=$HOST_1 ;;
  8|16|32)    . "$IN/laws_b/K3A.env"; STEP=$STEP_32;  HOST=$HOST_32;  export COMPASS_PREFILL_WAITS_PREVIOUS=1 ;;
  64|128)     . "$IN/laws_b/K3A.env"; STEP=$STEP_128; HOST=$HOST_128; export COMPASS_PREFILL_WAITS_PREVIOUS=1 ;;
  72)         . "$IN/laws_b/K3F.env" ;;
  *) echo "Kimi-K3: no point $POINT"; return 2 ;;
esac
[ "$C" = 1 ] || ATOM_ARGS+=(--dcp-config \
  '{"interleave_size": 1, "enable_query_replication": true, "enable_project_before_merge": true, "comm_backend": "a2a"}')
OFF=()
printf '%s\n' "${ATOM_ARGS[@]}" | grep lmcache_offload > /dev/null && OFF=(--lmcache-offload "$RS/offload/c$C.json")
export HARNESS_PYTHON=$DATA/venv-sim/bin/python COMPASS_HARNESS_SEND_ORDER_SEED=${SEED:-1}
serve() {
  HF_HUB_OFFLINE=1 "$T/scripts/compass/compass" run --step-linear "$STEP" --host-laws "$HOST" "${OFF[@]}" --device mi355x \
    --ptl disabled --store "$STORE" --out "$1" -- "${ATOM_ARGS[@]}"
}
client() {  # OUT (SMOKE_S: that many graded seconds instead)
  "$T/scripts/compass/client.sh" "$1" --agentx --concurrency "$C" --duration "${SMOKE_S:-3600}" --warmup-per-lane 10 --stop
}
