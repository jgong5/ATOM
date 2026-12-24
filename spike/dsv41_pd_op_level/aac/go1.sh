#!/bin/bash
# go1.sh NAME TIME NODE AVOID_JOBS STEP...: go.sh's pair on ONE node (#5384 (a): P and D both on NODE, a topology
# departure from the graded reals, which ran P on 55 and D on 40): `agp acquire -g 6 --node NODE --strict`, P DEPA2
# on two of the granted cards on NUMA node 0, D DPA4 on the other four; each container pinned to the lease's own OS
# CPUs (slurm_cpus.sh), P's on NUMA 0, D's the rest, refused where they meet any Slurm job's of AVOID_JOBS (comma-
# separated: leases beside it); rec.sh STEP... in the P container at nice 10, D's processes at nice 10 (D_NICE); META (if set) written beside a
# trace. At its end, or a failure, every container of this task on NODE removed and the lease released by id.
# GRANT_FILE: a lease already granted (its acquire's output). Log: LOGS/go1_NAME.log.
set -u
NAME=$1 HOURS=$2 NODE=$3 AVOID=$4; shift 4
STEPS="$*"
ON=/share_nfs/xingjche/agent_team/setup/onaac.sh
S5=/share_nfs/xingjche/agent_team/scratch/5384
LOGS=$S5/logs
H=/shared/amdgpu/home/xingjche_qle OUT=$H/agent_team/5384/pair
: "${T:?T, the tree on AAC}"
K=$T/spike/dsv41_pd_op_level/aac
PB=${PB:-25400}
mkdir -p "$LOGS"
exec >> "$LOGS/go1_$NAME.log" 2>&1
log() { echo "$(date -u +%FT%TZ) go1 $NAME: $*"; }
G=/tmp/c5384/grant_go1_$NAME.txt
mkdir -p /tmp/c5384
if [ -n "${GRANT_FILE:-}" ]; then
    cp "$GRANT_FILE" "$G"
else
    log "acquire -g 6 --node $NODE --strict -t $HOURS for: $STEPS"
    $ON agp acquire -g 6 -t "$HOURS" --node "$NODE" --strict --priority normal --wait --timeout 12h \
        -p "jgong5/ATOM#5384 (a) $NAME ($STEPS): DSv4.1-Flash 1P1D on one node, P DEPA2 + D DPA4, traced, attribution only" > "$G" 2>&1
fi
cat "$G"
LEASE=$(grep -oE 'GRANTED A[0-9a-f]+' "$G" | awk '{print $2}')
[ -n "$LEASE" ] || { log "not granted"; exit 1; }
release() {
    $ON "$NODE" bash -c 'for c in $(podman ps -a --format "{{.Names}}" | grep -E "^xingjche_5384_(P|D)$"); do podman rm -f -t 30 $c > /dev/null; done'
    for i in 1 2 3 4 5 6; do
        $ON agp release "$LEASE" --note "$1" && { log "released $LEASE: $1"; return; }
        log "release refused ($i): waiting"
        sleep 30
    done
}
ROCR=$(sed -nE "s/^ +mi355-gpu-$NODE: export ROCR_VISIBLE_DEVICES=([^ ]+).*/\1/p" "$G")
[ "$(tr ',' '\n' <<< "$ROCR" | grep -c .)" = 6 ] || { release "#5384 $NAME: grant names not 6 cards ($ROCR), nothing run"; exit 1; }
# each card's NUMA node, by its unique id in the node's sysfs
mapfile -t CARDS < <($ON "$NODE" bash -c "for u in ${ROCR//,/ }; do h=\${u#GPU-}; h=\${h#\${h%%[!0]*}}; f=\$(grep -il \"\$h\" /sys/class/drm/card*/device/unique_id | head -1); echo \"\$u \$(cat \$(dirname \$f)/numa_node)\"; done")
P0=$(printf '%s\n' "${CARDS[@]}" | awk '$2 == 0 {print $1}' | head -2 | paste -sd,)
[ "$(tr ',' '\n' <<< "$P0" | grep -c .)" = 2 ] || { release "#5384 $NAME: fewer than two granted cards on NUMA 0, nothing run"; exit 1; }
D0=$(printf '%s\n' "${CARDS[@]}" | awk '{print $1}' | grep -vxF -f <(tr ',' '\n' <<< "$P0") | paste -sd,)
# the lease's OS CPUs, split by NUMA node (0-63,128-191 is node 0 on these nodes), and the neighbour's
MINE=$(bash "$S5/slurm_cpus.sh" "$G") || { release "#5384 $NAME: no CPU_IDs, nothing run"; exit 1; }
THEIRS=""
for j in ${AVOID//,/ }; do THEIRS="$THEIRS,$(bash "$S5/slurm_cpus.sh" "$j")"; done
THEIRS=${THEIRS#,}
expand() { python3 -c 'import sys; print(" ".join(str(x) for p in sys.argv[1].split(",") if p for a, _, b in [p.partition("-")] for x in range(int(a), int(b or a) + 1)))' "$1"; }
fold() { python3 -c 'import sys
xs = sorted(map(int, sys.argv[1:]))
out, s = [], xs[0]
for p, c in zip(xs, xs[1:] + [None]):
    if c != p + 1:
        out.append(f"{s}" if s == p else f"{s}-{p}")
        s = c
print(",".join(out))' $1; }
both=$(comm -12 <(expand "$MINE" | tr ' ' '\n' | sort) <(expand "$THEIRS" | tr ' ' '\n' | sort))
[ -z "$both" ] || { release "#5384 $NAME: the lease's CPUs meet jobs $AVOID's ($both), nothing run"; exit 1; }
PC=$(fold "$(for x in $(expand "$MINE"); do if ((x < 64 || (x >= 128 && x < 192))); then echo $x; fi; done)")
DC=$(fold "$(for x in $(expand "$MINE"); do if ! ((x < 64 || (x >= 128 && x < 192))); then echo $x; fi; done)")
[ -n "$PC" ] && [ -n "$DC" ] || { release "#5384 $NAME: the lease's CPUs do not span both NUMA nodes ($MINE), nothing run"; exit 1; }
log "GRANTED $LEASE on $NODE: P $P0 cpus $PC; D $D0 cpus $DC; jobs $AVOID hold ${THEIRS:-none}"
W=$($ON "$NODE" bash -c 'for w in /media/NVME/var/tmp/$USER/5075/models/DeepSeek-V4.1-Flash /media/NVME/var/tmp/$USER/5333/models/DeepSeek-V4.1-Flash; do [ -f $w/config.json ] && { echo $w; exit; }; done')
[ -n "$W" ] || { release "#5384 $NAME: no weights on NVMe, nothing run"; exit 1; }
$ON "$NODE" env WEIGHTS="$W" bash "$K/ctr.sh" xingjche_5384_P "$PC" "$P0" &&
    $ON "$NODE" env WEIGHTS="$W" bash "$K/ctr.sh" xingjche_5384_D "$DC" "$D0" ||
    { release "#5384 $NAME: a container failed to start, nothing run"; exit 1; }
read -r P_GPU P_NICS _ < <($ON "$NODE" podman exec xingjche_5384_P python3 "$K/gpus.py")
read -r D_GPU _ OWNER_NUMA OWNER_NIC < <($ON "$NODE" podman exec xingjche_5384_D python3 "$K/gpus.py")
log "P GPUs $P_GPU NICs $P_NICS; D GPUs $D_GPU, Store owner on its $OWNER_NIC (NUMA $OWNER_NUMA)"
[ -n "$P_GPU" ] && [ -n "$D_GPU" ] || { release "#5384 $NAME: cards unreadable, nothing run"; exit 1; }
$ON "$NODE" podman exec -d -e PNODE="$NODE" -e DNODE="$NODE" -e DCONT=xingjche_5384_D -e PB="$PB" -e T="$T" \
    -e P_MONO="${P_MONO:-0}" -e SERVE_T="${SERVE_T:-}" -e D_NICE=10 -e META="${META:-}" \
    -e P_GPU="$P_GPU" -e D_GPU="$D_GPU" -e P_NICS="$P_NICS" -e OWNER_NIC="$OWNER_NIC" -e OWNER_NUMA="$OWNER_NUMA" \
    xingjche_5384_P bash -c "exec setsid nice -n 10 bash $K/rec.sh $STEPS > $OUT/rec_$NAME.out 2>&1"
log "rec.sh $STEPS started"
while sleep 60; do
    $ON "$NODE" podman exec xingjche_5384_P pgrep -f "rec.sh $STEPS" > /dev/null
    case $? in 0 | 255) ;; *) break ;; esac
done
last=$($ON login tail -1 "$OUT/rec.log")
log "rec.sh ended: $last"
release "#5384 $NAME: ${last#* rec: }"
