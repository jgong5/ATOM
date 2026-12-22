#!/bin/bash
# lease_unit.sh NAME SIDE STORE OUT SPEC...: from g27, one pit2 measure-ops unit under its own gpool lease:
# `gpool acquire -g 1 --wait` (NODES, if set, its --node), unit.sh on the granted card (T, EXTRA as
# unit.sh takes them), the outputs a root container wrote handed back to this user, then the lease
# released by id with the unit's last line. Log: OUT.lease.log.
set -u
NAME=$1 SIDE=$2 STORE=$3 OUT=$4; shift 4
B=$(cd "$(dirname "$0")" && pwd)
G=/share_nfs/yajizhan/gpu-pool/bin/gpool
IMG=rocm/atom-dev@sha256:b1dba76e168983ee538bb6aecd7275efdc020dc33638750b3f577c64321bd788
mkdir -p "$(dirname "$OUT")"
exec >> "$OUT.lease.log" 2>&1
echo "$(date -u +%FT%TZ) acquire for $NAME ($SIDE): $*"
out=$($G acquire -g 1 ${NODES:+--node $NODES} -t "${HOURS:-3h}" --wait \
    -p "#5384 measure-ops unit $NAME: DSV4.1-Flash $SIDE side, one card, $# shapes" 2>&1)
echo "$out"
LEASE=$(sed -nE 's/^GRANTED (L[0-9a-f]+).*/\1/p' <<< "$out")
read -r NODE GPU < <(sed -nE 's/^ +pit2-p03-(g[0-9]+) +GPUs +([0-9]+).*/\1 \2/p' <<< "$out")
[ -n "$LEASE" ] && [ -n "${NODE:-}" ] || { echo "not granted"; exit 1; }
bash "$B/unit.sh" "$NODE" "$GPU" "$NAME" "$SIDE" "$STORE" "$OUT" "$@"
last=$(tail -1 "$OUT/unit.log")
ssh -o BatchMode=yes "pit2-p03-$NODE" docker run --rm --entrypoint chown -v "$OUT:/w" -v "$STORE:/s" "$IMG" \
    -R "$(id -u):$(id -g)" /w /s
$G release "$LEASE" --note "#5384 $NAME: $last"
echo "$(date -u +%FT%TZ) released $LEASE: $last"
