#!/bin/bash
# go.sh NAME TIME STEP...: one lease of #5384's PD pair on AAC, from g27, under the pool's rules (#5333's
# go.sh): `agp acquire -g 2,4 --priority PRIO` (default normal) (P DEPA2 on 2 cards of one node, D DPA4 on 4 of another;
# --wait; NODES, if set, its --node and --strict), the weights on each node's NVMe, the P container
# (ctr.sh, the P cards, their NUMA node's CPUs) and the D one, then rec.sh STEP... in the P container,
# the tree T; at its end, or a failure, every container of this task on both nodes removed and the
# lease released by id with rec.sh's last line (KEEP=1: kept, for another go.sh with GRANT_FILE).
# Log: LOGS/go_NAME.log.
set -u
NAME=$1 HOURS=$2; shift 2  # HOURS: agp -t, such as 3h30m
STEPS="$*"
ON=/share_nfs/xingjche/agent_team/setup/onaac.sh
LOGS=/share_nfs/xingjche/agent_team/scratch/5384/logs
H=/shared/amdgpu/home/xingjche_qle OUT=$H/agent_team/5384/pair
: "${T:?T, the tree on AAC}"
K=$T/spike/dsv41_pd_op_level/aac
PB=${PB:-25400}
mkdir -p "$LOGS"
$ON login mkdir -p "$OUT" "$H/agent_team/5384/logs" "$H/agent_team/5384/store"
exec >> "$LOGS/go_$NAME.log" 2>&1
log() { echo "$(date -u +%FT%TZ) go $NAME: $*"; }
if [ -n "${GRANT_FILE:-}" ]; then  # a lease already granted: its acquire's output
    out=$(cat "$GRANT_FILE") rc=0
else
    log "acquire -g 2,4 -t $HOURS for: $STEPS"
    out=$($ON agp acquire -g 2,4 -t "$HOURS" ${NODES:+--node $NODES --strict} --priority "${PRIO:-normal}" --wait --timeout 12h \
        -p "jgong5/ATOM#5384 $NAME ($STEPS): DSv4.1-Flash 1P1D, P DEPA2 + D DPA4, Mooncake KV and Store, at ${T##*@}" 2>&1)
    rc=$?
fi
echo "$out"
LEASE=$(grep -oE 'GRANTED A[0-9a-f]+' <<< "$out" | awk '{print $2}')
[ $rc = 0 ] && [ -n "$LEASE" ] || { log "not granted (rc $rc)"; exit 1; }
mapfile -t G < <(sed -nE 's/^ +mi355-gpu-([0-9]+) +GPUs +([0-9,]+) .*/\1 \2/p' <<< "$out")
for g in "${G[@]}"; do
    read -r n c <<< "$g"
    [ "$(tr ',' '\n' <<< "$c" | wc -l)" = 2 ] && { PNODE=$n; PCARDS=$c; } || { DNODE=$n; DCARDS=$c; }
done
# A partial node's cards as acquire prints them; a whole node's, which it does not print, every card's.
rocr() {
    sed -nE "s/^ +mi355-gpu-$1: export ROCR_VISIBLE_DEVICES=([^ ]+).*/\1/p" <<< "$out" | grep . ||
        $ON "$1" bash -c 'cat /sys/class/drm/card*/device/unique_id | sort -u | sed "s/^/GPU-/" | paste -sd,'
}
release() {
    for n in ${PNODE:-} ${DNODE:-}; do
        $ON "$n" bash -c 'for c in $(podman ps -a --format "{{.Names}}" | grep "^xingjche_5384_"); do podman rm -f -t 30 $c > /dev/null; done; podman ps --format "{{.Names}}" | grep xingjche_5384_ || true'
    done
    for i in 1 2 3 4 5 6; do
        $ON agp release "$LEASE" --note "$1" && { log "released $LEASE: $1"; return; }
        log "release refused ($i): waiting"
        sleep 30
    done
}
[ -n "${PNODE:-}" ] && [ -n "${DNODE:-}" ] || { log "grant unreadable: ${G[*]}"; release "#5384 $NAME: grant unreadable, nothing run"; exit 1; }
PROCR=$(rocr "$PNODE") DROCR=$(rocr "$DNODE")
log "GRANTED $LEASE: P mi355-gpu-$PNODE cards $PCARDS ($PROCR), D mi355-gpu-$DNODE cards $DCARDS ($DROCR)"
# The weights: #5075's NVMe copy where the node has it whole, else this task's, copied from the AAC home.
weights() {
    $ON "$1" bash -c 'src=$HOME/models/DeepSeek-V4.1-Flash; want=$(du -sb --apparent-size "$src" | cut -f1)
for w in /media/NVME/var/tmp/$USER/5075/models/DeepSeek-V4.1-Flash /media/NVME/var/tmp/$USER/5333/models/DeepSeek-V4.1-Flash /media/NVME/var/tmp/$USER/5384/models/DeepSeek-V4.1-Flash; do
    [ "$(du -sb --apparent-size "$w" 2>/dev/null | cut -f1)" = "$want" ] && { echo "$w"; exit 0; }
done
cd "$src" && find . -type d -exec mkdir -p "$w"/{} \; && find . -type f | xargs -P 16 -I{} cp -n {} "$w"/{} &&
    [ "$(du -sb --apparent-size "$w" | cut -f1)" = "$want" ] && echo "$w"'
}
PW=$(weights "$PNODE" | tail -1) DW=$(weights "$DNODE" | tail -1)
log "weights: P $PW, D $DW"
[ -n "$PW" ] && [ -n "$DW" ] || { release "#5384 $NAME: weights not on NVMe, nothing run"; exit 1; }
# NODE NAME ROCR WEIGHTS. REUSE=1 keeps a container of the name already running on the lease: the
# FlyDSL builds an earlier record made live in the container's own aiter tree, which a new
# container loses, so the next record would build them again while it serves.
start() {
    if [ -n "${REUSE:-}" ] && $ON "$1" podman container inspect -f '{{.State.Running}}' "$2" 2> /dev/null | grep -q true; then
        log "$2 reused on mi355-gpu-$1"
        return 0
    fi
    $ON "$1" env WEIGHTS="$4" bash "$K/ctr.sh" "$2" auto "$3"
}
start "$PNODE" xingjche_5384_P "$PROCR" "$PW" && start "$DNODE" xingjche_5384_D "$DROCR" "$DW" ||
    { release "#5384 $NAME: a container failed to start, nothing run"; exit 1; }
read -r P_GPU P_NICS _ < <($ON "$PNODE" podman exec xingjche_5384_P python3 "$K/gpus.py")
read -r D_GPU _ OWNER_NUMA OWNER_NIC < <($ON "$DNODE" podman exec xingjche_5384_D python3 "$K/gpus.py")
log "P GPUs $P_GPU NICs $P_NICS; D GPUs $D_GPU, Store owner on its $OWNER_NIC (NUMA $OWNER_NUMA)"
[ -n "$P_GPU" ] && [ -n "$D_GPU" ] || { release "#5384 $NAME: cards unreadable, nothing run"; exit 1; }
$ON "$PNODE" podman exec -d -e PNODE="$PNODE" -e DNODE="$DNODE" -e DCONT=xingjche_5384_D -e PB="$PB" -e T="$T" -e P_MONO="${P_MONO:-1}" -e SERVE_T="${SERVE_T:-}" \
    -e P_GPU="$P_GPU" -e D_GPU="$D_GPU" -e P_NICS="$P_NICS" -e OWNER_NIC="$OWNER_NIC" -e OWNER_NUMA="$OWNER_NUMA" \
    xingjche_5384_P bash -c "exec setsid bash $K/rec.sh $STEPS > $OUT/rec_$NAME.out 2>&1"
log "rec.sh $STEPS started"
# pgrep's 1: rec.sh is gone; ssh's 255 is a failed look, not an end (12-23 17:52Z: one ended l4reals's wait while
# c128_r2 still ran)
while sleep 60; do
    $ON "$PNODE" podman exec xingjche_5384_P pgrep -f "rec.sh $STEPS" > /dev/null
    case $? in 0 | 255) ;; *) break ;; esac
done
last=$($ON login tail -1 "$OUT/rec.log")
log "rec.sh ended: $last"
$ON login tail -5 "$OUT/rec_$NAME.out"
# KEEP=1 with GRANT_FILE: the lease and its containers stay for the next go.sh on it
if [ -n "${KEEP:-}" ]; then log "kept $LEASE for the next steps"; exit 0; fi
release "#5384 $NAME: ${last#* rec: }"
