#!/bin/bash
# runs.sh ROCR CPUS MEM SHA SET...: #5880's runs in turn on one lease, one run.sh a set so a death loses one; the whole
# under the caller's one timeout. Sets: t1_16 (target E1/E2 at rungs 1 and 16), trest (the other seven rungs), draft
# (the drafter's nine widths), q1t (rungs 4 and 32, every stream on one hardware queue), q1d (drafter widths 2 and 24,
# the same). Log X/logs/runs.log, last line "runs5880 done".
set -u
ROCR=$1 CPUS=$2 MEM=$3 SHA=$4; shift 4
X=/media/NVME/var/tmp/xingjche_qle/5880 L=/shared/amdgpu/home/xingjche_qle/agent_team/trees/5880@$SHA/ATOM/spike/in_sequence_cause
mkdir -p $X/logs
for s in "$@"; do
    case $s in
        t1_16) A=(E12 -- --width 1 --width 16 --context 8192) ;;
        trest) A=(E12 -- --width 2 --width 4 --width 8 --width 24 --width 32 --width 48 --width 64 --context 8192) ;;
        draft) A=(E12 -- --drafter --width 1 --width 2 --width 4 --width 8 --width 16 --width 24 --width 32 --width 48 --width 64 --context 8192) ;;
        q1t) A=(E12 GPU_MAX_HW_QUEUES=1 -- --width 4 --width 32 --context 8192) ;;
        q1d) A=(E12 GPU_MAX_HW_QUEUES=1 -- --drafter --width 2 --width 24 --context 8192) ;;
        *) echo "unknown set $s" >> $X/logs/runs.log; continue ;;
    esac
    bash $L/run.sh xingjche_5880_$s "$ROCR" "$CPUS" "$MEM" "$SHA" $s "${A[@]}"
    echo "$(date -u +%FT%TZ) $s: $(tail -1 $X/logs/xingjche_5880_$s.log)" >> $X/logs/runs.log
done
echo "$(date -u +%FT%TZ) runs5880 done" >> $X/logs/runs.log
