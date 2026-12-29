# other.sh, sourced by drive.sh and lane.sh: other_wait WHAT holds untimed work (setup's compiles and copies, smoke,
# warm and traced runs) while the task on the node's other socket has a run up (ctrix, 12-29: once timing starts on
# either socket, neither side compiles, smoke-runs or copies large files; the second waits for the other's current run
# to end and works between runs). The other task's run is up while
#   OTHER_CTR    (an extended regex) names a running container of this uid (`podman ps`), or
#   OTHER_STATE  (a glob) matches a file, as our own L/cur_<LANE> does while our run is up.
# With neither set there is nothing to wait for (ctrix, 12-29 11:28: on socket 0, laws.sh, smokes and traced runs may
# run beside #6596's timed runs, so the steps run with neither set: a safety valve). Checked every 30 s, logged each
# 10 min; it returns 1 once HARD (the job's end less 10 min) is reached, and 0 on the stop file. Needs log().
other_busy() {  # a podman ps that fails or hangs (30 s) counts as the other's run up: wait
  local o
  if [ -n "${OTHER_CTR:-}" ]; then
    o=$(timeout 30 podman ps --format '{{.Names}}' 2> /dev/null) || return 0
    echo "$o" | grep -qE "$OTHER_CTR" && return 0
  fi
  if [ -n "${OTHER_STATE:-}" ] && compgen -G "$OTHER_STATE" > /dev/null; then return 0; fi
  return 1
}
other_wait() {
  local n=0
  while other_busy; do
    [ -e "${L:-/nonexistent}/stop" ] && return 0
    if [ -n "${HARD:-}" ] && [ "$(date +%s)" -ge "$HARD" ]; then log "$1: HARD reached while waiting"; return 1; fi
    [ $((n % 20)) = 0 ] && log "$1 waits: the other socket's task has a run up (${OTHER_CTR:+containers /$OTHER_CTR/}${OTHER_STATE:+ state $OTHER_STATE})"
    n=$((n + 1)); sleep 30
  done
  [ $n = 0 ] || log "$1: the other socket's run ended after ~$((n / 2)) min"
}
