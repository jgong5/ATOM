#!/bin/bash
# go2.sh NAME TIME PNODE DNODE AVOID_JOBS STEP...: go.sh's two-node pair (#5384 (a), the reals' layout: P DEPA2 on 2 cards
# of PNODE, D DPA4 and the Store on 4 of DNODE) in ONE agp request, `-g 2,4 --node PNODE,DNODE --strict`; each container
# pinned to its own node's Slurm job's OS CPUs (slurm_cpus.sh) less the cores others' processes are pinned to
# (free_cpus.sh), refused where they meet any job's of AVOID_JOBS (comma-
# separated: leases beside it); rec.sh STEP... in the P container at nice 10, D's processes at nice 10 (D_NICE); META (if
# set) written beside a trace. At its end, or a failure, every container of this task on both nodes removed and the
# lease released by id, the Store's container (store.sh) on both nodes as well. GRANT_FILE: a lease already granted (its acquire's output). Log: LOGS/go2_NAME.log.
set -u
NAME=$1 HOURS=$2 PNODE=$3 DNODE=$4 AVOID=$5; shift 5
STEPS="$*"
ON=/share_nfs/xingjche/agent_team/setup/onaac.sh
S5=/share_nfs/xingjche/agent_team/scratch/5384
LOGS=$S5/logs
H=/shared/amdgpu/home/xingjche_qle OUT=$H/agent_team/5384/pair
: "${T:?T, the tree on AAC}"
K=$T/spike/dsv41_pd_op_level/aac
PB=${PB:-25400}
mkdir -p "$LOGS"
exec >> "$LOGS/go2_$NAME.log" 2>&1
log() { echo "$(date -u +%FT%TZ) go2 $NAME: $*"; }
G=/tmp/c5384/grant_go2_$NAME.txt
mkdir -p /tmp/c5384
if [ -n "${GRANT_FILE:-}" ]; then
    [ "$GRANT_FILE" -ef "$G" ] || cp "$GRANT_FILE" "$G"
else
    log "acquire -g 2,4 --node $PNODE,$DNODE --strict -t $HOURS for: $STEPS"
    $ON agp acquire -g 2,4 -t "$HOURS" --node "$PNODE,$DNODE" --strict --priority normal --wait --timeout 12h \
        -p "jgong5/ATOM#5384 (a) $NAME ($STEPS): DSv4.1-Flash 1P1D, P DEPA2 on $PNODE + D DPA4 and the Store on $DNODE, traced, attribution only" > "$G" 2>&1
fi
cat "$G"
LEASE=$(grep -oE 'GRANTED A[0-9a-f]+' "$G" | awk '{print $2}')
[ -n "$LEASE" ] || { log "not granted"; exit 1; }
release() {
    # the owner's 12-24 rule: none of the lease's containers left on any of its nodes (podman ps -a), then release by id
    bash /share_nfs/xingjche/agent_team/scratch/5384/finish_lease.sh "$LEASE" "$PNODE,$DNODE" '^xingjche_5384_(P|D|store)$' "$1" &&
        log "released $LEASE: $1" || log "NOT released $LEASE: a container is left"
}
# each node's line: "  mi355-gpu-N   GPUs a,b   job J  ends ..."
line() { grep -E "^ +mi355-gpu-$1 +GPUs" "$G" | head -1; }
PJOB=$(line "$PNODE" | grep -oE 'job [0-9]+' | awk '{print $2}') DJOB=$(line "$DNODE" | grep -oE 'job [0-9]+' | awk '{print $2}')
PCARDS=$(line "$PNODE" | awk '{print $3}') DCARDS=$(line "$DNODE" | awk '{print $3}')
[ "$(tr ',' '\n' <<< "$PCARDS" | grep -c .)" = 2 ] && [ "$(tr ',' '\n' <<< "$DCARDS" | grep -c .)" = 4 ] && [ -n "$PJOB" ] && [ -n "$DJOB" ] ||
    { release "#5384 $NAME: grant not 2 cards on $PNODE and 4 on $DNODE ($PCARDS / $DCARDS), nothing run"; exit 1; }
rocr() { sed -nE "s/^ +mi355-gpu-$1: export ROCR_VISIBLE_DEVICES=([^ ]+).*/\1/p" "$G" | head -1; }
PROCR=$(rocr "$PNODE") DROCR=$(rocr "$DNODE")
[ "$(tr ',' '\n' <<< "$PROCR" | grep -c .)" = 2 ] && [ "$(tr ',' '\n' <<< "$DROCR" | grep -c .)" = 4 ] ||
    { release "#5384 $NAME: card UUIDs unreadable ($PROCR / $DROCR), nothing run"; exit 1; }
PC=$(bash "$S5/slurm_cpus.sh" "$PJOB") && DC=$(bash "$S5/slurm_cpus.sh" "$DJOB") ||
    { release "#5384 $NAME: no CPU_IDs, nothing run"; exit 1; }
# off every core another user's process is pinned to (free_cpus.sh: the owner's 12-24 ~21:50Z rule)
PC=$(bash "$S5/free_cpus.sh" "$PNODE" "$PC") && DC=$(bash "$S5/free_cpus.sh" "$DNODE" "$DC") ||
    { release "#5384 $NAME: no lease CPU free of others' pinned cores, nothing run"; exit 1; }
THEIRS=""
for j in ${AVOID//,/ }; do THEIRS="$THEIRS,$(bash "$S5/slurm_cpus.sh" "$j")"; done
THEIRS=${THEIRS#,}
expand() { python3 -c 'import sys; print(" ".join(str(x) for p in sys.argv[1].split(",") if p for a, _, b in [p.partition("-")] for x in range(int(a), int(b or a) + 1)))' "$1"; }
# AVOID's jobs sit on PNODE (#5384's c128 sim): P's CPUs must not meet them
both=$(comm -12 <(expand "$PC" | tr ' ' '\n' | sort) <(expand "$THEIRS" | tr ' ' '\n' | sort))
[ -z "$both" ] || { release "#5384 $NAME: P's CPUs meet jobs $AVOID's ($both), nothing run"; exit 1; }
log "GRANTED $LEASE: P mi355-gpu-$PNODE cards $PCARDS job $PJOB cpus $PC; D mi355-gpu-$DNODE cards $DCARDS job $DJOB cpus $DC; jobs $AVOID hold ${THEIRS:-none}"
weights() {
    $ON "$1" bash -c 'for w in /media/NVME/var/tmp/$USER/5075/models/DeepSeek-V4.1-Flash /media/NVME/var/tmp/$USER/5333/models/DeepSeek-V4.1-Flash /media/NVME/var/tmp/$USER/5384/models/DeepSeek-V4.1-Flash; do [ -f $w/config.json ] && { echo $w; exit; }; done'
}
PW=$(weights "$PNODE") DW=$(weights "$DNODE")
log "weights: P $PW, D $DW"
[ -n "$PW" ] && [ -n "$DW" ] || { release "#5384 $NAME: weights not on NVMe, nothing run"; exit 1; }
$ON "$PNODE" env WEIGHTS="$PW" bash "$K/ctr.sh" xingjche_5384_P "$PC" "$PROCR" &&
    $ON "$DNODE" env WEIGHTS="$DW" bash "$K/ctr.sh" xingjche_5384_D "$DC" "$DROCR" ||
    { release "#5384 $NAME: a container failed to start, nothing run"; exit 1; }
read -r P_GPU P_NICS _ < <($ON "$PNODE" podman exec xingjche_5384_P python3 "$K/gpus.py")
read -r D_GPU _ OWNER_NUMA OWNER_NIC < <($ON "$DNODE" podman exec xingjche_5384_D python3 "$K/gpus.py")
log "P GPUs $P_GPU NICs $P_NICS; D GPUs $D_GPU, Store owner on its $OWNER_NIC (NUMA $OWNER_NUMA)"
[ -n "$P_GPU" ] && [ -n "$D_GPU" ] || { release "#5384 $NAME: cards unreadable, nothing run"; exit 1; }
$ON "$PNODE" taskset -c "$PC" podman exec -d -e P_CPUS="$PC" -e D_CPUS="$DC" -e PNODE="$PNODE" -e DNODE="$DNODE" -e DCONT=xingjche_5384_D -e PB="$PB" -e T="$T" \
    -e P_MONO="${P_MONO:-0}" -e SERVE_T="${SERVE_T:-}" -e D_NICE=10 -e META="${META:-}" \
    -e P_GPU="$P_GPU" -e D_GPU="$D_GPU" -e P_NICS="$P_NICS" -e OWNER_NIC="$OWNER_NIC" -e OWNER_NUMA="$OWNER_NUMA" \
    xingjche_5384_P bash -c "exec setsid nice -n 10 bash $K/rec.sh $STEPS > $OUT/rec_$NAME.out 2>&1"
log "rec.sh $STEPS started"
while sleep 60; do
    $ON "$PNODE" podman exec xingjche_5384_P pgrep -f "rec.sh $STEPS" > /dev/null
    case $? in 0 | 255) ;; *) break ;; esac
done
last=$($ON login tail -1 "$OUT/rec.log")
log "rec.sh ended: $last"
release "#5384 $NAME: ${last#* rec: }"
