#!/bin/bash
# steps_side.sh SIDE S OUT [REPRICE FLAG...]: reasons_side.sh, through steps_kinds.py beside this script (per-step terms by kind).
set -u
B=$T/spike/dsv41_pd_op_level
. "$B/args.sh"
SIDE=$1 S=$2 OUT=$3
shift 3
side_args "$SIDE" || exit 2
: "${HOST:?HOST, the host laws token of the side}"
export "${ENGINE_ENV[@]}"
[ "$SIDE" != P ] || [ -z "${P_MONO:-}" ] || export ATOM_MONO_ENABLE=$P_MONO
cd /
export COMPASS_PREFILL_LABEL=record
exec python3 -P "$(dirname "$0")/steps_kinds.py" "$B/reprice.py" --out "$OUT" "$@" --op-graph --device mi355x \
    --ptl disabled --store "$S" --host-laws "$HOST" -- --model /models/dsv41 "${ARGS[@]}" "${SERVE[@]}"
