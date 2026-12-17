# _perry.sh: what every Perry Cell A cell (DPA4, DEPA2, M3.1_TP4, GLM-5.3_TP4, Qwen3.8_TP1) shares, sourced by its
# spike/cells/<CELL>.sh after it sets LAWS, MODEL, ARGS and RUN_SWITCHES (its law's run_env); then spike/cells/_single.sh.
# The graded draw (SEED, its send-order seed; default 0, draw s0), agentx for 1800 s at POINT's concurrency with the
# graded runs' warmup requests a lane (WARMUP, default 10) and warmup grace (GRACE, default client.sh's 1800 s), the
# engine environment the law keys (ENGINE_ENV) and the P/D records' aiperf configure bounds (1800 s), a client wall-clock
# bound only.
TRACES=${TRACES:-$IN/traces/cc.jsonl} SEED=${SEED:-0}
SWITCHES="AITER_LOG_LEVEL=WARNING ${ENGINE_ENV:-ATOM_MONO_ENABLE=1} $RUN_SWITCHES
  AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800"
CLIENT=(--agentx --concurrency "${POINT#c}" --duration 1800 --warmup-per-lane "${WARMUP:-10}")
. "$(dirname "${BASH_SOURCE[0]}")/_single.sh"
