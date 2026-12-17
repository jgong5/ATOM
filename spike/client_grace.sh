#!/bin/bash
# client_grace.sh GRACE_S OUT ARGS...: the measured tree's scripts/compass/client.sh OUT ARGS... with aiperf's agentic
# warmup grace at GRACE_S seconds in place of the 1800 it fixes, nothing else changed: for the points whose graded runs
# used 3600 s (the Ruling of 2026-12-17 03:01 UTC). Runs a copy written beside OUT (OUT/../client_grace.sh) whose only
# other change is the path it sources the tree's _lib.sh from, and refuses a copy differing from client.sh elsewhere.
set -euo pipefail
G=${1:?grace seconds}; OUT=${2:?out}; shift
[[ $G =~ ^[1-9][0-9]*$ ]] || { echo "client_grace: GRACE_S takes whole seconds, not $G" >&2; exit 2; }
T=$(cd "$(dirname "$0")/.." && pwd); src=$T/scripts/compass/client.sh; c=$(dirname "$OUT")/client_grace.sh
lib='. "$(dirname -- "${BASH_SOURCE[0]}")/_lib.sh"' flag='--agentic-warmup-grace-period 1800'
while IFS= read -r line; do
  [ "$line" = "$lib" ] && line=". \"$T/scripts/compass/_lib.sh\""
  printf '%s\n' "${line//"$flag"/--agentic-warmup-grace-period $G}"
done < "$src" > "$c"
n=$(diff "$src" "$c" | grep -c '^>' || true)  # one line out for each line in
[ "$n" = 2 ] || { echo "client_grace: $c changes $n lines of $src, not the 2 it is to change" >&2; exit 1; }
exec bash "$c" "$@"
