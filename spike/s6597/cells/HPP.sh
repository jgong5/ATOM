# HPP: MiniMax-M3.1-Flash 1P1D (prefill -tp 1 -pp 4, decode -tp 4) at one of the eight graded points on the second
# landing's model (#6253: its laws and switches), at this tree, for jgong5/ATOM#6597. #5758's cells/K2P.sh with K2's
# launcher swapped for the second landing's: the words IN/hppkg/cmds/run_hp_point.sh prints (PRINT=1; the contract of
# K2's run_k2_point.sh: lines "ALL w", "P_ENV w", "D_ENV w", "P_KV json", "D_KV json", "DEPLOY w", "CLIENT_ENV w",
# "CLIENT w"), given T, MODEL, TRACES, STORE=IN/laws/HP (the law store as setup laid it out for this tree) and
# LAWS (IN/laws/HP.tokens), and the send-order seed HP_SEED (default 1, as #5824's K2 runs). The words are used as
# printed; this cell adds only what the measurement fixes, each as far as the tree has it (its tree.env, stage.sh):
#   - PR #5824's timing setting (#5257's three, as _pd_m3.sh sets them): ATOM_GC_THRESHOLD=10000,10,1000000, serve's
#     --rare-full-gc (HAS_RARE_GC), and the token-ids store, whose ATOM_COMPASS_TOKEN_IDS the lane sets (HAS_TOKSTORE);
#   - early handoff off: ATOM_PD_EARLY_HANDOFF=0 in every process where the tree reads it (HAS_EARLY_HANDOFF); words
#     that turn it on refuse the run;
#   - COMPASS_LP_PLACE=0 where the tree has it and the words carry COMPASS_LOOP_PLACE_ON_LOOP=1 (the tip refuses the
#     two together; K2P.sh does the same for K2's words).
# The client's wall, launch to return (warmup in, the deployment's startup out), goes to OUT/client_wall.json, the
# figure #5824's table compares; then the client stops the deployment, as the launchers do. Every word added is
# listed in OUT.words.txt beside the launcher's. POINT: a row of IN/hppkg/cmds/points.tsv.
PKG=$IN/hppkg
[ -s "$IN/hppkg.env" ] && . "$IN/hppkg.env"  # intake.sh's: the launcher's name, the tokens
TE=$T/../tree.env
[ -s "$TE" ] || { echo "HPP: no $TE (setup.sh lays it beside the tree)"; exit 2; }
. "$TE"
[ -s "$IN/laws/HP.tokens" ] || { echo "HPP: no $IN/laws/HP.tokens (setup.sh's laws step)"; exit 2; }
mapfile -t L < <(PRINT=1 PKG=$PKG T=$T MODEL=$IN/models/m31 TRACES=$IN/traces/cc.jsonl STORE=$IN/laws/HP \
  LAWS="$(cat "$IN/laws/HP.tokens")" bash "$PKG/${HP_LAUNCHER:-cmds/run_hp_point.sh}" "$POINT" /HPOUT "${HP_SEED:-1}")
pick() {  # KEY: the launcher's words under KEY, NUL-terminated
  local l; for l in "${L[@]}"; do [[ $l == "$1 "* ]] && printf '%s\0' "${l#"$1 "}"; done
}
mapfile -d '' ALL < <(pick ALL); mapfile -d '' PE < <(pick P_ENV); mapfile -d '' DE < <(pick D_ENV)
mapfile -d '' DEPLOY < <(pick DEPLOY); mapfile -d '' CENV < <(pick CLIENT_ENV); mapfile -d '' CLIENT < <(pick CLIENT)
[ ${#DEPLOY[@]} -gt 2 ] && [ ${#CLIENT[@]} -gt 2 ] || { echo "HPP: the launcher printed no command for $POINT"; exit 2; }
ADDED=()
if [ "$HAS_EARLY_HANDOFF" = 1 ]; then
  if printf '%s\n' "${ALL[@]}" "${PE[@]}" "${DE[@]}" | grep -qE '^ATOM_PD_EARLY_HANDOFF=(1|true|on)$'; then
    echo "HPP: the launcher turns early handoff on; #6597 times it off: refused"; exit 2
  fi
  printf '%s\n' "${ALL[@]}" | grep -qx 'ATOM_PD_EARLY_HANDOFF=0' || { ALL+=(ATOM_PD_EARLY_HANDOFF=0); ADDED+=(ALL:ATOM_PD_EARLY_HANDOFF=0); }
  printf '%s\n' "${PE[@]}" | grep -qx 'ATOM_PD_EARLY_HANDOFF=0' || { PE+=(ATOM_PD_EARLY_HANDOFF=0); ADDED+=(P_ENV:ATOM_PD_EARLY_HANDOFF=0); }
  printf '%s\n' "${DE[@]}" | grep -qx 'ATOM_PD_EARLY_HANDOFF=0' || { DE+=(ATOM_PD_EARLY_HANDOFF=0); ADDED+=(D_ENV:ATOM_PD_EARLY_HANDOFF=0); }
fi
if [ "$HAS_LP_PLACE" = 1 ] && printf '%s\n' "${ALL[@]}" | grep -qx 'COMPASS_LOOP_PLACE_ON_LOOP=1' &&
  ! printf '%s\n' "${ALL[@]}" | grep -q '^COMPASS_LP_PLACE='; then
  ALL+=(COMPASS_LP_PLACE=0); ADDED+=(ALL:COMPASS_LP_PLACE=0)
fi
ALL+=(ATOM_GC_THRESHOLD=10000,10,1000000); ADDED+=(ALL:ATOM_GC_THRESHOLD=10000,10,1000000)
export "${ALL[@]}"
export PREFILL_ENV="${PE[*]}" DECODE_ENV="${DE[*]}" PREFILL_KV_EXTRA="$(pick P_KV | tr -d '\0')" \
  DECODE_KV_EXTRA="$(pick D_KV | tr -d '\0')" MODEL=$IN/models/m31 TRACES=$IN/traces/cc.jsonl \
  HARNESS_PYTHON=$IN/venv-sim/bin/python
serve() {  # OUT: the deployment, its pid in OUT.serve_pid for client() to stop
  local s=("${DEPLOY[@]}"); s[1]=$1
  if [ "$HAS_RARE_GC" = 1 ]; then s=("${s[@]:0:3}" --rare-full-gc "${s[@]:3}"); ADDED+=(DEPLOY:--rare-full-gc); fi
  { printf 'launcher %s\n' "${L[@]}"; printf 'added %s\n' "${ADDED[@]}"; } > "$1.words.txt"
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
