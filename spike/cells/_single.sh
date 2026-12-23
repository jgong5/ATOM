# _single.sh: serve/client for a one-server cell, sourced by spike/cells/<CELL>.sh after it sets
#   LAWS      IN/laws/<SET>.env from spike/laws.sh: STORE, STEP and HOST, the graded laws re-keyed to this tree
#   ARGS      ATOM's arguments after --model, as the graded simulated run's command gave them
#   SWITCHES  NAME=VALUE words the graded run ran under: the law's run switches and the engine environment it keys
#   CLIENT    client.sh's arguments after OUT, as the graded run gave them (--stop is added)
#   MODEL TRACES; SEED, the graded draw's COMPASS_HARNESS_SEND_ORDER_SEED (unset: none)
#   GRACE     aiperf's agentic warmup grace in seconds where the graded run's differs from client.sh's fixed 1800, set
#             for those points only: the client then runs through spike/client_grace.sh
# A timing follows one run of the same cell and POINT over its token-ids store (ATOM_COMPASS_TOKEN_IDS, default beside
# TRACES: TRACES less .jsonl, plus .token_ids), which that run warms: a fresh store's first run encodes its texts cold.
. "$LAWS"
export MODEL TRACES HARNESS_PYTHON=$IN/venv-sim/bin/python
for kv in $SWITCHES; do export "$kv"; done
if [ -n "${SEED-}" ]; then export COMPASS_HARNESS_SEND_ORDER_SEED=$SEED; else unset COMPASS_HARNESS_SEND_ORDER_SEED; fi
# By the Ruling on jgong5/ATOM#5257 (a), what changes only the sim's wall, no simulated record: the trace set's token-ids
# store, from which a run reads back the ids an earlier run over the same traces wrote, each tokenizer's apart
# (compass/engines/atom/run/token_ids.py); a generation-0 threshold of 10,000 in every simulated process
# (atom/utils/gc_utils.py); and serve's --rare-full-gc (#5260).
export ATOM_COMPASS_TOKEN_IDS=${ATOM_COMPASS_TOKEN_IDS:-${TRACES%.jsonl}.token_ids} ATOM_GC_THRESHOLD=10000,10,1000000
serve() {
  HF_HUB_OFFLINE=1 "$T/scripts/compass/compass" run --rare-full-gc --step-linear "$STEP" --host-laws "$HOST" \
    --device mi355x --ptl disabled --store "$STORE" --out "$1" -- --model "$MODEL" "${ARGS[@]}"
}
client() {  # OUT (SMOKE_S: that many graded seconds instead)
  local c=() w d=0
  for w in "${CLIENT[@]}"; do ((d)) && [ -n "${SMOKE_S:-}" ] && w=$SMOKE_S; [ "$w" = --duration ] && d=1 || d=0; c+=("$w"); done
  local cs=("$T/scripts/compass/client.sh"); [ -n "${GRACE:-}" ] && cs=(bash "$T/spike/client_grace.sh" "$GRACE")
  "${cs[@]}" "$1" "${c[@]}" --stop
}
