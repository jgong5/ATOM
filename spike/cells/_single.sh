# _single.sh: serve/client for a one-server cell, sourced by spike/cells/<CELL>.sh after it sets
#   LAWS        the file spike/laws.sh wrote for the cell: STORE, STEP and HOST, the graded laws re-keyed to T
#   ARGS        ATOM's arguments after --model, as the graded simulated run's run.json argv holds them
#   SWITCHES    NAME=VALUE words: the graded law's run switches and the engine environment its key states
#   MODEL TRACES DURATION (default 1800) SEED (the graded draw's COMPASS_HARNESS_SEND_ORDER_SEED; unset: canonical)
# POINT is cN: the client's concurrency N.
. "$LAWS"
export MODEL TRACES HARNESS_PYTHON=${HARNESS_PYTHON:-/share_nfs/xingjche/x8p16d/venv-sim/bin/python} AITER_LOG_LEVEL=WARNING
for kv in $SWITCHES; do export "$kv"; done
if [ -n "${SEED-}" ]; then export COMPASS_HARNESS_SEND_ORDER_SEED=$SEED; else unset COMPASS_HARNESS_SEND_ORDER_SEED; fi
serve() {
  PYTHONPATH=$T HF_HUB_OFFLINE=1 "$T/scripts/compass/compass" run --step-linear "$STEP" --host-laws "$HOST" \
    --device mi355x --ptl disabled --store "$STORE" --out "$1" -- --model "$MODEL" "${ARGS[@]}"
}
client() {
  PYTHONPATH=$T "$T/scripts/compass/client.sh" "$1" --agentx --concurrency "${POINT#c}" --duration "${DURATION:-1800}" ${CLIENT_EXTRA:-} --stop
}
