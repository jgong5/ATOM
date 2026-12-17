# _single.sh: serve/client for a one-server cell, sourced by spike/cells/<CELL>.sh after it sets
#   LAWS      IN/laws/<SET>.env from spike/laws.sh: STORE, STEP and HOST, the graded laws re-keyed to this tree
#   ARGS      ATOM's arguments after --model, as the graded simulated run's command gave them
#   SWITCHES  NAME=VALUE words the graded run ran under: the law's run switches and the engine environment it keys
#   CLIENT    client.sh's arguments after OUT, as the graded run gave them (--stop is added)
#   MODEL TRACES; SEED, the graded draw's COMPASS_HARNESS_SEND_ORDER_SEED (unset: none)
#   GRACE     aiperf's agentic warmup grace in seconds where the graded run's differs from client.sh's fixed 1800, set
#             for those points only: the client then runs through spike/client_grace.sh
# Copied from task-4921 (16e1c6da8, GRACE from 18c2ef30c2); the host-law flags are spike/run.sh's `host` for the run's arm.
. "$LAWS"
export MODEL TRACES HARNESS_PYTHON=$IN/venv-sim/bin/python
for kv in $SWITCHES; do export "$kv"; done
if [ -n "${SEED-}" ]; then export COMPASS_HARNESS_SEND_ORDER_SEED=$SEED; else unset COMPASS_HARNESS_SEND_ORDER_SEED; fi
serve() {
  HF_HUB_OFFLINE=1 "$T/scripts/compass/compass" run --step-linear "$STEP" $(host "$HOST") --device mi355x \
    --ptl disabled --store "$STORE" --out "$1" -- --model "$MODEL" "${ARGS[@]}"
}
client() {  # OUT (SMOKE_S: that many graded seconds instead)
  local c=() w d=0
  for w in "${CLIENT[@]}"; do ((d)) && [ -n "${SMOKE_S:-}" ] && w=$SMOKE_S; [ "$w" = --duration ] && d=1 || d=0; c+=("$w"); done
  local cs=("$T/scripts/compass/client.sh"); [ -n "${GRACE:-}" ] && cs=(bash "$T/spike/client_grace.sh" "$GRACE")
  "${cs[@]}" "$1" "${c[@]}" --stop
}
