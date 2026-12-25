#!/bin/bash
# runs.sh ROCR CPUS MEM SHA SET...: #5880's runs in turn on one lease, one run.sh a set (one width a process, so a death
# or a full card loses one); the whole under the caller's one timeout. A set: tW the target's E1/E2 at rung W, dW the
# drafter's at width W, qtW / qdW the same with every stream on one hardware queue (SPIKE_HW_QUEUES=1). Each set's
# end, failed or not, is a line of X/logs/runs.log; the last "runs5880 done".
set -u
ROCR=$1 CPUS=$2 MEM=$3 SHA=$4; shift 4
X=/media/NVME/var/tmp/xingjche_qle/5075/r5880 L=/shared/amdgpu/home/xingjche_qle/agent_team/trees/5880@$SHA/ATOM/spike/in_sequence_cause
mkdir -p $X/logs
for s in "$@"; do
    case $s in
        t[0-9]*) A=(E12 -- --width ${s#t} --context 8192) ;;
        d[0-9]*) A=(E12 -- --drafter --width ${s#d} --context 8192) ;;
        qt[0-9]*) A=(E12 SPIKE_HW_QUEUES=1 -- --width ${s#qt} --context 8192) ;;
        qd[0-9]*) A=(E12 SPIKE_HW_QUEUES=1 -- --drafter --width ${s#qd} --context 8192) ;;
        *) echo "$(date -u +%FT%TZ) unknown set $s" >> $X/logs/runs.log; continue ;;
    esac
    bash $L/run.sh xingjche_5880_$s "$ROCR" "$CPUS" "$MEM" "$SHA" $s "${A[@]}"
    echo "$(date -u +%FT%TZ) $s: $(wc -l < $X/$s.jsonl 2>/dev/null || echo 0) records; $(tail -1 $X/logs/xingjche_5880_$s.log)" >> $X/logs/runs.log
done
echo "$(date -u +%FT%TZ) runs5880 done" >> $X/logs/runs.log
