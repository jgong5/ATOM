#!/bin/bash
# trace.sh SIDE S SHAPE_ARG...: inside the container, `compass trace ops` of DeepSeek-V4.1-Flash
# under SIDE's arguments (args.sh: P DEPA2 at TP 2, D DPA4 at TP 4), gfx950 declared, into store S.
# SHAPE_ARGs are trace ops' (--prefill T B, --width W, --population RECORD); a graph S already
# holds is skipped (trace_held.py, #5075's).
set -u
B=$(cd "$(dirname "$0")/.." && pwd)
. "$B/args.sh"
side_args "$1" || exit 2
# P_MONO: P's ATOM_MONO_ENABLE, which keys P's graphs (D keeps #5075's)
[ "$1" != P ] || [ -z "${P_MONO:-}" ] || export ATOM_MONO_ENABLE=$P_MONO
S=$2; shift 2
exec python3 -P "$B/trace_held.py" trace ops --model /models/dsv41 --tp "$TP" --arch gfx950 \
    --store "$S" "$@" -- "${ARGS[@]}"
