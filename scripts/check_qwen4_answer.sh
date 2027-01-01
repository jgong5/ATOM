#!/bin/sh
# Run after each start of a server of serve_qwen4_fixes.sh, before anything uses it:
#   PORT=<http port> NAME=<container> EVIDENCE=<directory> scripts/check_qwen4_answer.sh
# Some starts answer every request with "!" (token 0, the argmax of NaN logits).
# Asks one question; after such an answer restarts the container, at most twice.
# Exit 0: the server answers. Exit 1: it does not, and must not be used.
# One text question does not see damage in experts it does not use or in the vision weights.
# Before each restart, EVIDENCE gets the log and the checksums of the weights as
# they are then, and after it those of the good start: a tensor that differs was damaged,
# except `shard_bases` (host addresses). It gets the log of a stopped container too.
set -eu
: "${PORT:?}" "${NAME:?}" "${EVIDENCE:?}"
url="http://127.0.0.1:$PORT"
wait_s=600
sums() {
  curl -sf -m 300 "$url/debug/weight_sums" >"$1" || echo "$NAME: no checksums in $1" >&2
}
save_log() {
  mkdir -p "$EVIDENCE"
  save="$EVIDENCE/$NAME.$(date +%Y%m%d-%H%M%S)"
  docker logs "$NAME" >"$save.log" 2>&1 || echo "$NAME: no log" >&2
}
for start in 1 2 3; do
  end=$(($(date +%s) + wait_s))
  until curl -sf -m 5 "$url/health" >/dev/null; do
    [ "$(docker inspect -f "{{.State.Running}}" "$NAME")" = true ] || { save_log; echo "$NAME: stopped" >&2; exit 1; }
    [ "$(date +%s)" -lt "$end" ] || { echo "$NAME: no /health after $wait_s s" >&2; exit 1; }
    sleep 3
  done
  # The first request compiles kernels, which takes up to a minute.
  reply=$(curl -sf -m 300 "$url/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "model": "Qwen/Qwen4-35B-A3B", "temperature": 0, "max_tokens": 16,
    "chat_template_kwargs": {"enable_thinking": false},
    "messages": [{"role": "user", "content": "What is the capital of France? One word."}]}') || reply=
  case "$reply" in
    *'!!!!'*) echo "$NAME: answers only \"!\", start $start of 3" >&2 ;;
    *Paris*)
      [ "$start" = 1 ] || sums "$save.good.json"
      echo "$NAME: answers"
      exit 0
      ;;
    *) echo "$NAME: wrong or no answer: $reply" >&2; exit 1 ;;
  esac
  save_log
  sums "$save.bad.json"
  [ "$start" = 3 ] || docker restart "$NAME" >/dev/null
done
echo "$NAME: three starts answer only \"!\"; do not use this server" >&2
exit 1
