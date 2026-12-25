#!/bin/bash
#SBATCH -J xj4957
#SBATCH -A amd-aifw-dev
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 12:00:00
#SBATCH -o /shared_nfs/xingjche/spk4957/runs/job-%j.out
# jgong5/ATOM#4957 on one exclusive node, unattended: two timing containers (lane A: CPUs 64-94 even on NUMA0, lane B:
# 182-212 even on NUMA1, 16 physical cores each, one thread a core), a 60-graded-second smoke per lane (c8 on A, c1 on
# B; any refusal stops the job, as the brief says a head that refuses the cell stops the spike), then each lane's queue
# (spike/kq.sh). Results go to /shared_nfs/xingjche/spk4957/runs as each run ends; the job then removes its containers
# and exits, so the node is not held idle.
set -u
P=/shared_nfs/xingjche/spk4957; W=/shared_nfs/xingjche/w4957; IN=$P/in; SAVE=$P/runs; R=/tmp/xingjche_spk/4957
ST=$SAVE/STATUS; mkdir -p "$SAVE"
st() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
A_CPUS=$(seq -s, 64 2 94); A_SIBS=$(seq -s, 65 2 95); B_CPUS=$(seq -s, 182 2 212); B_SIBS=$(seq -s, 183 2 213)
ex() { local lane=$1 cpus=$2 sibs=$3 runs=$4; shift 4
  docker exec -w / -e CPUS="$cpus" -e SIBS="$sibs" -e RUNS="$runs" -e IN="$IN" -e T="$W" -e SAVE="$SAVE" "xingjche_4957_$lane" "$@"; }
finish() { docker exec xingjche_4957_A chown -R 50109788:1000 "$SAVE" "$IN/laws_b" 2>/dev/null
  docker rm -f xingjche_4957_A xingjche_4957_B > /dev/null 2>&1; st "$1"; exit "${2:-0}"; }
st "job ${SLURM_JOB_ID:-?} on $(hostname), $(lscpu | sed -n 's/^Model name: *//p'), load $(cut -d' ' -f1-3 /proc/loadavg)"
bash $P/n3.sh A "$A_CPUS" >> "$ST" 2>&1 && bash $P/n3.sh B "$B_CPUS" >> "$ST" 2>&1 || finish "FAIL: containers" 1
ex A "$A_CPUS" "$A_SIBS" $R/x bash $P/mkstub.sh > "$SAVE/mkstub.out" 2>&1 & pa=$!
ex B "$B_CPUS" "$B_SIBS" $R/x bash $W/spike/laws_k3b.sh > "$SAVE/laws_k3b.out" 2>&1 & pb=$!
wait $pa; ra=$?; wait $pb; rb=$?; cat "$SAVE/mkstub.out" "$SAVE/laws_k3b.out" >> "$ST"
[ $ra = 0 ] || finish "FAIL: model stub" 1; [ $rb = 0 ] || finish "FAIL: laws_k3b (bucket-stating re-key)" 1
st "smoke start"
ex A "$A_CPUS" "$A_SIBS" $R/smoke-${SLURM_JOB_ID:-x} env SMOKE_S=60 timeout 2400 bash $W/spike/timed.sh Kimi-K3 c8 smoke-c8 > "$SAVE/smoke-c8.out" 2>&1 & pa=$!
ex B "$B_CPUS" "$B_SIBS" $R/smoke-${SLURM_JOB_ID:-x} env SMOKE_S=60 timeout 2400 bash $W/spike/timed.sh Kimi-K3 c1 smoke-c1 > "$SAVE/smoke-c1.out" 2>&1 & pb=$!
wait $pa; wait $pb
ex A "$A_CPUS" "$A_SIBS" $R/smoke-${SLURM_JOB_ID:-x} bash -c "cd $R/smoke-${SLURM_JOB_ID:-x} && find . -type f -size -100M ! -path '*/steps/*' -print0 | tar --null -czf $SAVE/smoke.tgz -T -"
ex A "$A_CPUS" "$A_SIBS" $R/smoke-${SLURM_JOB_ID:-x} python3 -I $P/smokechk.py $R/smoke-${SLURM_JOB_ID:-x}/smoke-c8 $R/smoke-${SLURM_JOB_ID:-x}/smoke-c1 2>&1 | tee -a "$ST"
[ "${PIPESTATUS[0]}" = 0 ] || finish "STOP: smoke failed or refused (see smoke-c*.out, smoke.tgz); no timed runs" 2
st "queues start"
ex A "$A_CPUS" "$A_SIBS" $R/runs bash $W/spike/kq.sh $P/planA.txt > "$SAVE/laneA.out" 2>&1 & pa=$!
ex B "$B_CPUS" "$B_SIBS" $R/runs bash $W/spike/kq.sh $P/planB.txt > "$SAVE/laneB.out" 2>&1 & pb=$!
wait $pa; ra=$?; wait $pb; rb=$?
cat $SAVE/results.planA.tsv $SAVE/results.planB.tsv 2>/dev/null | sort -u > "$SAVE/results.tsv"
finish "DONE: lane A rc=$ra, lane B rc=$rb"
