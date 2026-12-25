#!/bin/bash
# runs.sh ROCR CPUS MEM SHA SET...: #5880's runs in turn on one lease, one run.sh a set (one width a process, so a death
# or a full card loses one); the whole under the caller's one timeout. A set: tW the target's E1/E2 at rung W, dW the
# drafter's at width W, qtW / qdW the same with every stream on one hardware queue (SPIKE_HW_QUEUES=1), e3tW / e3dW
# E3's switch cost by kind at the target's rung or the drafter's width W. Each set's
# end, failed or not, is a line of X/logs/runs.log; the last "runs5880 done". A set starts once no process holds
# memory on the card (KFD's per-process VRAM, as `drive.gpu` reads it), waiting at most 600 s: a container removed
# a moment before can leave its process on the card, and measure ops then refuses the run.
set -u
ROCR=$1 CPUS=$2 MEM=$3 SHA=$4; shift 4
X=/media/NVME/var/tmp/xingjche_qle/5075/r5880 L=/shared/amdgpu/home/xingjche_qle/agent_team/trees/5880@$SHA/ATOM/spike/in_sequence_cause
mkdir -p $X/logs
held() {  # the pids holding memory on the card with unique id $1
    python3 - "$1" << 'PY'
import glob, os, sys
u, gid = int(sys.argv[1].removeprefix("GPU-"), 16), None
for d in glob.glob("/sys/class/kfd/kfd/topology/nodes/*"):
    try:
        props = dict(line.split() for line in open(d + "/properties") if len(line.split()) == 2)
        if int(props.get("unique_id", 0)) == u:
            gid = open(d + "/gpu_id").read().strip()
    except (OSError, ValueError):
        pass
pids = []
for p in glob.glob("/sys/class/kfd/kfd/proc/*"):
    try:
        if int(open(f"{p}/vram_{gid}").read()) > 0:
            pids.append(os.path.basename(p))
    except (OSError, ValueError):
        pass
print(" ".join(pids))
PY
}
for s in "$@"; do
    case $s in
        t[0-9]*) A=(E12 -- --width ${s#t} --context 8192) ;;
        d[0-9]*) A=(E12 -- --drafter --width ${s#d} --context 8192) ;;
        qt[0-9]*) A=(E12 SPIKE_HW_QUEUES=1 -- --width ${s#qt} --context 8192) ;;
        qd[0-9]*) A=(E12 SPIKE_HW_QUEUES=1 -- --drafter --width ${s#qd} --context 8192) ;;
        e3t[0-9]*) A=(E3 -- --width ${s#e3t} --context 8192) ;;
        e3d[0-9]*) A=(E3 -- --drafter --width ${s#e3d} --context 8192) ;;
        *) echo "$(date -u +%FT%TZ) unknown set $s" >> $X/logs/runs.log; continue ;;
    esac
    for _ in $(seq 120); do [ -z "$(held $ROCR)" ] && break; sleep 5; done
    [ -n "$(held $ROCR)" ] && echo "$(date -u +%FT%TZ) $s: card still held by $(held $ROCR)" >> $X/logs/runs.log
    bash $L/run.sh xingjche_5880_$s "$ROCR" "$CPUS" "$MEM" "$SHA" $s "${A[@]}"
    echo "$(date -u +%FT%TZ) $s: $(wc -l < $X/$s.jsonl 2>/dev/null || echo 0) records; $(tail -1 $X/logs/xingjche_5880_$s.log)" >> $X/logs/runs.log
done
echo "$(date -u +%FT%TZ) runs5880 done" >> $X/logs/runs.log
