# HPP: MiniMax-M3.1-Flash 1P1D (prefill -tp 1 -pp 4, decode -tp 4) at one of the eight graded points on the second
# landing's model (#6253: its laws and switches), at this tree, for jgong5/ATOM#6597. #5758's cells/K2P.sh with K2's
# launcher swapped for the second landing's: the words IN/hppkg/<HP_LAUNCHER> (default cmds/run_hp_point.sh) prints
# under PRINT=1, given T, MODEL, TRACES and the seed HP_SEED (default 1: send order, launch scatter and KV rank seed).
# Its lines: "ALL w", "P_ENV w", "D_ENV w", "P_KV json", "D_KV json", "DEPLOY w", and one "CLIENT_<i> <env words>
# <client.sh and its words>" a client segment, run one after another against one deployment, 15 s apart, as the
# launcher runs them (c120's server runs c160, then c120, as its real did; the c160 segment is the same, request for
# request, as a c160 run of its own). The words are used as printed; this cell adds only what the measurement fixes,
# each as far as the tree has it (its tree.env, stage.sh):
#   - PR #5824's timing setting (#5257's three, as _pd_m3.sh sets them): ATOM_GC_THRESHOLD=10000,10,1000000, serve's
#     --rare-full-gc (HAS_RARE_GC), and the token-ids store, whose ATOM_COMPASS_TOKEN_IDS the lane sets (HAS_TOKSTORE);
#   - early handoff off: ATOM_PD_EARLY_HANDOFF=0 in every process where the tree reads it (HAS_EARLY_HANDOFF); words
#     that turn it on refuse the run;
#   - COMPASS_LP_PLACE=0 where the tree has it and the words carry COMPASS_LOOP_PLACE_ON_LOOP=1 (the tip refuses the
#     two together; K2P.sh does the same for K2's words).
#   - OFFLOAD_PROFILE=1 taken out of P's words (#6597 logging (a): it only adds log lines), unless
#     HPP_KEEP_OFFLOAD_PROFILE=1.
# Words that set AITER_CONFIG_GEMM_BF16 for P refuse the run (the second landing's P runs without it).
# Each segment's client wall, launch to return (warmup in, the deployment's startup out), goes to its directory's
# client_wall.json: the last segment's directory is OUT itself (what result.py and window.py read), an earlier one
# OUT/seg_<conc> (lane.sh posts it as its own point). SMOKE_S: that many graded seconds a segment instead. Every word
# added is listed in OUT.words.txt beside the launcher's. POINT: a row of the package's cmds/points.tsv.
PKG=$IN/hppkg
[ -s "$IN/hppkg.env" ] && . "$IN/hppkg.env"  # intake.sh's: the launcher's name
TE=$T/../tree.env
[ -s "$TE" ] || { echo "HPP: no $TE (setup.sh lays it beside the tree)"; exit 2; }
. "$TE"
[ -s "$IN/laws/HP.tokens" ] || { echo "HPP: no $IN/laws/HP.tokens (setup.sh's laws step)"; exit 2; }
mapfile -t L < <(PRINT=1 PKG=$PKG T=$T MODEL=$IN/models/m31 TRACES=$IN/traces/cc.jsonl \
  bash "$PKG/${HP_LAUNCHER:-cmds/run_hp_point.sh}" "$POINT" /HPOUT "${HP_SEED:-1}")
pick() {  # KEY: the launcher's words under KEY, NUL-terminated
  local l; for l in "${L[@]}"; do [[ $l == "$1 "* ]] && printf '%s\0' "${l#"$1 "}"; done
}
mapfile -d '' ALL < <(pick ALL); mapfile -d '' PE < <(pick P_ENV); mapfile -d '' DE < <(pick D_ENV)
mapfile -d '' DEPLOY < <(pick DEPLOY)
SEGS=(); for l in "${L[@]}"; do [[ $l =~ ^CLIENT_[0-9]+\  ]] && SEGS+=("${l#* }"); done
[ ${#DEPLOY[@]} -gt 2 ] && [ ${#SEGS[@]} -gt 0 ] || { echo "HPP: the launcher printed no command for $POINT"; exit 2; }
if printf '%s\n' "${ALL[@]}" "${PE[@]}" | grep -q '^AITER_CONFIG_GEMM_BF16='; then echo "HPP: P's words set AITER_CONFIG_GEMM_BF16: refused"; exit 2; fi
ADDED=()
if [ "$HAS_EARLY_HANDOFF" = 1 ]; then
  if printf '%s\n' "${ALL[@]}" "${PE[@]}" "${DE[@]}" | grep -qE '^ATOM_PD_EARLY_HANDOFF=(1|true|on)$'; then
    echo "HPP: the launcher turns early handoff on; #6597 times it off: refused"; exit 2
  fi
  printf '%s\n' "${ALL[@]}" | grep -qx 'ATOM_PD_EARLY_HANDOFF=0' || { ALL+=(ATOM_PD_EARLY_HANDOFF=0); ADDED+=(ALL:ATOM_PD_EARLY_HANDOFF=0); }
  printf '%s\n' "${PE[@]}" | grep -qx 'ATOM_PD_EARLY_HANDOFF=0' || { PE+=(ATOM_PD_EARLY_HANDOFF=0); ADDED+=(P_ENV:ATOM_PD_EARLY_HANDOFF=0); }
  printf '%s\n' "${DE[@]}" | grep -qx 'ATOM_PD_EARLY_HANDOFF=0' || { DE+=(ATOM_PD_EARLY_HANDOFF=0); ADDED+=(D_ENV:ATOM_PD_EARLY_HANDOFF=0); }
fi
# #6597 logging (a): the package's P_ENV carries OFFLOAD_PROFILE=1 (cmds/k2_words.sh), which in a simulated run only
# writes the Store worker's [OFFLOAD-SAVE-PROF] / [OFFLOAD-LOAD-PROF] lines and the minute's [OFFLOAD-PERF] line; no
# check, judge, table or causality tool reads them. Timing runs drop it; HPP_KEEP_OFFLOAD_PROFILE=1 keeps it.
if [ -z "${HPP_KEEP_OFFLOAD_PROFILE:-}" ]; then
  kept=(); for w in "${PE[@]}"; do [ "$w" = OFFLOAD_PROFILE=1 ] || kept+=("$w"); done
  if [ ${#kept[@]} -lt ${#PE[@]} ]; then PE=("${kept[@]}"); ADDED+=(P_ENV:-OFFLOAD_PROFILE=1); fi
fi
if [ "$HAS_LP_PLACE" = 1 ] && printf '%s\n' "${ALL[@]}" | grep -qx 'COMPASS_LOOP_PLACE_ON_LOOP=1' &&
  ! printf '%s\n' "${ALL[@]}" | grep -q '^COMPASS_LP_PLACE='; then
  ALL+=(COMPASS_LP_PLACE=0); ADDED+=(ALL:COMPASS_LP_PLACE=0)
fi
ALL+=(ATOM_GC_THRESHOLD=10000,10,1000000); ADDED+=(ALL:ATOM_GC_THRESHOLD=10000,10,1000000)
export "${ALL[@]}"
unset COMPASS_HARNESS_DROP_IDLE_TIMERS  # as the launcher: only its last segment's words carry it
export PREFILL_ENV="${PE[*]}" DECODE_ENV="${DE[*]}" PREFILL_KV_EXTRA="$(pick P_KV | tr -d '\0')" \
  DECODE_KV_EXTRA="$(pick D_KV | tr -d '\0')" MODEL=$IN/models/m31 TRACES=$IN/traces/cc.jsonl \
  HARNESS_PYTHON=$IN/venv-sim/bin/python
segment() {  # LINE -> SENV (env words, AIPERF_EXTRA_ARGS whole) and SCMD (client.sh and its words)
  local w x=() extra= inx=0; SENV=(); SCMD=()
  read -r -a x <<< "$1"
  for w in "${x[@]}"; do
    if [ ${#SCMD[@]} -gt 0 ] || [[ $w == */client.sh ]]; then SCMD+=("$w")
    elif [[ $w == AIPERF_EXTRA_ARGS=* ]]; then extra=${w#AIPERF_EXTRA_ARGS=}; inx=1
    elif [ $inx = 1 ] && ! [[ $w =~ ^[A-Z_][A-Z0-9_]*= ]]; then extra="$extra $w"
    else inx=0; SENV+=("$w"); fi
  done
  [ -n "$extra" ] && SENV+=("AIPERF_EXTRA_ARGS=$extra")
}
serve() {  # OUT: the deployment, its pid in OUT.serve_pid for client() to stop
  local s=("${DEPLOY[@]}"); s[1]=$1
  if [ "$HAS_RARE_GC" = 1 ]; then s=("${s[@]:0:3}" --rare-full-gc "${s[@]:3}"); ADDED+=(DEPLOY:--rare-full-gc); fi
  { printf 'launcher %s\n' "${L[@]}"; printf 'added %s\n' "${ADDED[@]}"; } > "$1.words.txt"
  printf '%q ' "${s[@]}" > "$1.server_cmd.txt"
  echo $BASHPID > "$1.serve_pid"
  exec "${s[@]}"
}
client() {  # OUT: each segment in turn; a failing one ends the run
  local i n=${#SEGS[@]} c d t0 rc=0
  for ((i = 0; i < n; i++)); do
    segment "${SEGS[i]}"; c=("${SCMD[@]}")
    d=$1; [ $i -lt $((n - 1)) ] && { d=$1/seg_$(basename "${c[1]}"); mkdir -p "$d"; cp "$1/server.json" "$d/" 2> /dev/null; }
    c[1]=$d
    for j in "${!c[@]}"; do [ "${c[j]}" = --duration ] && [ -n "${SMOKE_S:-}" ] && c[j + 1]=$SMOKE_S; done
    { printf '%q ' "${SENV[@]}"; printf '%q ' "${c[@]}"; echo; } >> "$1.client_cmd.txt"
    t0=$(date +%s.%N)
    env -u HF_HUB_OFFLINE "${SENV[@]}" "${c[@]}"; rc=$?
    python3 -I -c 'import json, sys, time; a = float(sys.argv[2]); b = time.time()
json.dump({"start": a, "end": b, "client_wall_s": round(b - a, 1), "rc": int(sys.argv[3])}, open(sys.argv[1], "w"))' \
      "$d/client_wall.json" "$t0" "$rc"
    [ $rc = 0 ] || break
    [ $i -lt $((n - 1)) ] && sleep 15
  done
  kill -TERM "$(cat "$1.serve_pid")" 2>/dev/null  # the launcher's client words carry no --stop
  return $rc
}
