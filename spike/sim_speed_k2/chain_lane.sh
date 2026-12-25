#!/bin/bash
# chain_lane.sh LANE CPUS SIBS SOCKET N:PLAN...: on the node, one of #5758's timed lanes on a socket of its own: each
# N:PLAN in turn (tree N, plan spike/sim_speed_k2/PLAN), each run only once the socket's CPUs outside the lane (SOCKET
# less CPUS, siblings included) show at most 0.5 busy cores over 30 s (rechecked each minute, logged). Monitor on the
# lane's last sibling. CPUs from the lease's Slurm CPU_IDs (`scontrol show job -d`: OS = x // 2 + 128 * (x % 2)).
# With LANESTORE=1 the lane first copies the node's token-ids store (RUNS/../tok5758) to one of its own and runs over
# that (queue.sh's TOKSTORE), so a run's logged store growth is its own (jgong5/ATOM#5758); RUNSD names the runs
# directory (default 5758). Run from a node-local
# copy, beside go5758.sh's (L).
LN=$1 C=$2 SB=$3 SOCK=$4; shift 4
L=/media/NVME/var/tmp/xingjche_qle/s5758
log() { echo "$(date -u +%FT%TZ) $*"; }
outside() {  # busy cores on SOCK outside C and SB over 30 s
  python3 -I - "$SOCK" "$C,$SB" <<'PY'
import sys, time
def cpus(spec):
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out
sock, lane = cpus(sys.argv[1]), cpus(sys.argv[2])
def snap():
    d = {}
    for l in open("/proc/stat"):
        if l.startswith("cpu") and l[3].isdigit():
            p = l.split(); d[int(p[0][3:])] = (sum(map(int, p[1:])), int(p[4]) + int(p[5]))
    return d
a = snap(); time.sleep(30); b = snap()
print(f"{sum(1 - (b[c][1] - a[c][1]) / max(b[c][0] - a[c][0], 1) for c in sock - lane):.2f}")
PY
}
free() { while podman container exists xingjche_5758_$LN; do sleep 20; done; }
if [ -n "${LANESTORE:-}" ]; then
  B=/media/NVME/var/tmp/$USER/spk/4921
  rm -rf $B/tok5758_$LN && mkdir -p $B/tok5758_$LN && cp -a $B/tok5758/cc.token_ids $B/tok5758_$LN/
  export TOKSTORE=/tmp/xingjche_spk/4921/tok5758_$LN/cc.token_ids
  log "lane $LN store: $(find $B/tok5758_$LN -type f | wc -l) files, copied from the node's"
fi
for np in "$@"; do
  n=${np%%:*} plan=${np#*:}
  free
  for i in $(seq 60); do o=$(outside); log "socket $SOCK outside lane $LN: $o busy cores"; python3 -I -c "import sys; sys.exit(float(sys.argv[1]) > 0.5)" "$o" && break; sleep 30; done
  log "lane $LN: $n $plan"
  N=$n RUNSD=${RUNSD:-5758} bash $L/go5758.sh $LN $C $SB ${SB##*-} $plan >> $L/go_$LN.out 2>&1
  sleep 60; free; log "lane $LN: $plan done"
done
log "chain_lane $LN done"
