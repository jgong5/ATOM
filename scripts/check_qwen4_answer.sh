#!/bin/sh
# Run after each start of a server of serve_qwen4_fixes.sh, before anything uses it:
#   PORT=<http port> NAME=<container> scripts/check_qwen4_answer.sh
# Some starts answer every request with "!" (token 0, the argmax of NaN logits).
# Asks one question; after such an answer restarts the container, at most twice.
# Exit 0: the server answers. Exit 1: it does not, and must not be used.
# One text question does not see damage in experts it does not use or in the vision weights.
set -eu
: "${PORT:?}" "${NAME:?}"
url="http://127.0.0.1:$PORT"
wait_s=600
for start in 1 2 3; do
  end=$(($(date +%s) + wait_s))
  until curl -sf -m 5 "$url/health" >/dev/null; do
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
    *Paris*) echo "$NAME: answers"; exit 0 ;;
    *) echo "$NAME: wrong or no answer: $reply" >&2; exit 1 ;;
  esac
  [ "$start" = 3 ] || docker restart "$NAME" >/dev/null
done
echo "$NAME: three starts answer only \"!\"; do not use this server" >&2
exit 1
