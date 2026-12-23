#!/bin/bash
# cx.sh NAME CMD...: run CMD in #5384's container NAME from /, PYTHONPATH the tree T, under the
# engine variables (args.sh ENGINE_ENV) and no other: a trace keys its graphs by the performance
# environment, which a reader must match.
B=$(cd "$(dirname "$0")/.." && pwd)
. "$B/args.sh"
T=${T:?T, the tree on AAC}
E=()
for e in "${ENGINE_ENV[@]}"; do E+=(-e "$e"); done
[ -z "${P_MONO:-}" ] || E+=(-e "P_MONO=$P_MONO")  # trace.sh and unit.sh read it for P alone
exec podman exec -w / -e PYTHONPATH="$T" -e T="$T" "${E[@]}" "$1" "${@:2}"
