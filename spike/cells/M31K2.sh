# M31K2: MiniMax-M3.1-Flash 1P1D (prefill -tp 1 x -pp 4, decode -tp 4) at one of K2's points
# (#4640, wuhuikx/LLM-Booster#823), from K2's own recorded sim command for POINT, IN/k2/points/POINT.json, rewritten to this
# tree by spike/send_floor/k2cmd.py: K2's law store re-keyed to the tree (IN/laws/K2, spike/send_floor/k2laws.sh), its
# other inputs under IN/k2 by IN/k2/paths.json, the Store draft keys off (HEAD refuses them by name). The run's switch
# setting (spike/send_floor/queue.sh) alone sets the switches it compares: k2cmd.py leaves K2's own out. POINT: any
# point IN/k2/points holds, K2's kit c8 (#4640's named result) and its eight graded points c1 to c256.
P=$IN/k2/points/$POINT.json
words() { python3 -I "$T/spike/send_floor/k2cmd.py" "$P" "$1" "$2"; }
while IFS= read -r -d '' kv; do export "$kv"; done < <(words - env)
serve() {  # OUT
  local s; mapfile -d '' s < <(words "$1" server)
  [ ${#s[@]} -gt 2 ] || { echo "M31K2: no server command for $POINT"; return 2; }
  printf '%q ' "${s[@]}" > "$1.server_cmd.txt"
  "${s[@]}"
}
client() {  # OUT (SMOKE_S: that many graded seconds instead)
  local c e; mapfile -d '' c < <(words "$1" client); mapfile -d '' e < <(words "$1" client_env)
  [ ${#c[@]} -gt 2 ] || { echo "M31K2: no client command for $POINT"; return 2; }
  printf '%q ' "${c[@]}" > "$1.client_cmd.txt"
  env "${e[@]}" "${c[@]}"
}
