# K2P: MiniMax-M3.1-Flash 1P1D (prefill -tp 1 x -pp 4, decode -tp 4) at one of K2's graded points
# (wuhuikx/LLM-Booster#823) at this tree, with the words Perry's launcher in K2's input package prints
# (IN/k2pkg/cmds/run_k2_point.sh, PRINT=1): K2's environment and arguments, its law store re-keyed to the tree
# (IN/laws/K2 and the new tokens in IN/laws/K2.tokens, spike/send_floor/k2laws.sh), the Store entry without draft keys,
# ATOM_PD_EARLY_HANDOFF=0, send-order seed 1, and K2's first-compile stalls unpriced: COMPASS_FIRST_LAUNCH_KEY and
# COMPASS_FIRST_COMPILE_SEED are left out, since the tip refuses their host entry, fitted under another aiter, by the
# Ruling on #5671 (option (b)). With K2_SETTING=1 the run's setting (spike/send_floor/queue.sh) alone sets
# COMPASS_SEND_FLOOR, COMPASS_CA_TAR_CUT and COMPASS_PP_QUIET; else the launcher's (all three on) stand. The client's
# wall, launch to return (warmup in, the deployment's startup out), goes to OUT/client_wall.json: the figure K2's sims
# were timed by (#823's simulated minutes); then the client stops the deployment, as the launcher does. POINT: a row
# of IN/k2pkg/cmds/points.tsv.
PKG=$IN/k2pkg
K=$(env | grep -E '^COMPASS_(SEND_FLOOR|CA_TAR_CUT|PP_QUIET)=')
mapfile -t L < <(PRINT=1 PKG=$PKG T=$T MODEL=$IN/models/m31 TRACES=$IN/traces/cc.jsonl STORE=$IN/laws/K2 \
  LAWS="$(cat "$IN/laws/K2.tokens")" bash "$PKG/cmds/run_k2_point.sh" "$POINT" /K2OUT 1)
pick() {  # KEY: the launcher's words under KEY, NUL-terminated, but the first-compile pair; under K2_SETTING, none of the three switches
  local l w; for l in "${L[@]}"; do [[ $l == "$1 "* ]] || continue; w=${l#"$1 "}
    [[ $w =~ ^COMPASS_FIRST_(LAUNCH_KEY|COMPILE_SEED)= ]] && continue
    [ -n "${K2_SETTING:-}" ] && [[ $w =~ ^COMPASS_(SEND_FLOOR|CA_TAR_CUT|PP_QUIET)= ]] && continue; printf '%s\0' "$w"; done
}
mapfile -d '' ALL < <(pick ALL); mapfile -d '' PE < <(pick P_ENV); mapfile -d '' DE < <(pick D_ENV)
mapfile -d '' DEPLOY < <(pick DEPLOY); mapfile -d '' CENV < <(pick CLIENT_ENV); mapfile -d '' CLIENT < <(pick CLIENT)
[ ${#DEPLOY[@]} -gt 2 ] && [ ${#CLIENT[@]} -gt 2 ] || { echo "K2P: the launcher printed no command for $POINT"; exit 2; }
[ -n "${K2_SETTING:-}" ] && unset COMPASS_SEND_FLOOR COMPASS_CA_TAR_CUT COMPASS_PP_QUIET
export "${ALL[@]}"
# K2's tree has no COMPASS_LP_PLACE; the tip places frames at every loop iteration by default (#4961) and refuses that
# beside K2's COMPASS_LOOP_PLACE_ON_LOOP=1, so the tip's placement goes off, as on K2.
export COMPASS_LP_PLACE=0
[ -z "${K2_SETTING:-}" ] || for kv in $K; do export "$kv"; PE+=("$kv"); done
export PREFILL_ENV="${PE[*]}" DECODE_ENV="${DE[*]}" PREFILL_KV_EXTRA="$(pick P_KV | tr -d '\0')" \
  DECODE_KV_EXTRA="$(pick D_KV | tr -d '\0')" MODEL=$IN/models/m31 TRACES=$IN/traces/cc.jsonl \
  HARNESS_PYTHON=$IN/venv-sim/bin/python
serve() {  # OUT: the deployment, its pid in OUT.serve_pid for client() to stop
  local s=("${DEPLOY[@]}"); s[1]=$1
  # K2_RARE_FULL_GC=1 (queue.sh's timing settings, jgong5/ATOM#5758): serve's --rare-full-gc (#5260), as _pd_m3.sh (#5535).
  [ -n "${K2_RARE_FULL_GC:-}" ] && s=("${s[@]:0:3}" --rare-full-gc "${s[@]:3}")
  printf '%q ' "${s[@]}" > "$1.server_cmd.txt"
  echo $BASHPID > "$1.serve_pid"
  exec "${s[@]}"
}
client() {  # OUT (SMOKE_S: that many graded seconds instead)
  local c=("${CLIENT[@]}") i t0 rc; c[1]=$1
  for i in "${!c[@]}"; do [ "${c[i]}" = --duration ] && [ -n "${SMOKE_S:-}" ] && c[i + 1]=$SMOKE_S; done
  printf '%q ' "${c[@]}" > "$1.client_cmd.txt"
  t0=$(date +%s.%N)
  env -u HF_HUB_OFFLINE "${CENV[@]}" "${c[@]}"; rc=$?
  python3 -I -c 'import json, sys, time; a = float(sys.argv[2]); b = time.time()
json.dump({"start": a, "end": b, "client_wall_s": round(b - a, 1), "rc": int(sys.argv[3])}, open(sys.argv[1], "w"))' \
    "$1/client_wall.json" "$t0" "$rc"
  kill -TERM "$(cat "$1.serve_pid")" 2>/dev/null  # the launcher's client words carry no --stop
  return $rc
}
