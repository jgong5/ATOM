#!/bin/bash
# reprice_side.sh SIDE S OUT [REPRICE FLAG...]: inside a GPU-less container, reprice.py of one side's records
# (`--real NAME=RECORD`, each a graded real's prefill/ or decode/) against store S under SIDE's arguments (args.sh:
# P DEPA2, D DPA4, with SERVE's), its op graphs keyed as that side's engine ran (P_MONO: P's ATOM_MONO_ENABLE),
# the side's host laws HOST (the pair fit's token). reprice.sh's, per side for the PD pair.
set -u
B=$(cd "$(dirname "$0")/.." && pwd)
. "$B/args.sh"
SIDE=$1 S=$2 OUT=$3
shift 3
side_args "$SIDE" || exit 2
: "${HOST:?HOST, the host laws token of the side}"
export "${ENGINE_ENV[@]}"
[ "$SIDE" != P ] || [ -z "${P_MONO:-}" ] || export ATOM_MONO_ENABLE=$P_MONO
cd /
# a DP record has no trace run: its prefill steps are labelled from their own device windows (#5075's reprice.sh)
export COMPASS_PREFILL_LABEL=record
exec python3 -P "$B/reprice.py" --out "$OUT" "$@" --op-graph --device mi355x --ptl disabled --store "$S" \
    --host-laws "$HOST" -- --model /models/dsv41 "${ARGS[@]}" "${SERVE[@]}"
