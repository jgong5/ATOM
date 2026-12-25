#!/bin/bash
#SBATCH -J xj4957h
#SBATCH -A amd-aifw-dev
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:30:00
#SBATCH -o /shared_nfs/xingjche/spk4957h/runs/job-%j.out
# job4957h.sh PLAN_A PLAN_B (W= the measured worktree): jgong5/ATOM#4957's repeat runs at the branch head, on one
# exclusive node, unattended. As job4957.sh: two timing containers (lane A: CPUs 64-94 even on NUMA0, lane B: 182-212
# even on NUMA1, 16 physical cores each, one thread a core), a 60-graded-second smoke per lane (c8 on A, c1 on B; any
# refusal stops the job), then each lane's queue (spike/kq.sh). It differs in three ways: the tree is W, the head's
# worktree; this job's inputs are its own, IN=P/in_JOB, the read-only copies of Perry's two law stores that
# spike/laws_k3.sh made (spk4957/in/src) re-keyed again at the head by spike/laws_k3b.sh; and each lane runs the plan
# named on the command line. A TERM (the time limit, scancel) removes the containers, which outlive the job otherwise.
set -u
W=${W:?W, the measured worktree}; PA=${1:?plan for lane A}; PB=${2:?plan for lane B}
P=/shared_nfs/xingjche/spk4957h; J=${SLURM_JOB_ID:-x}; K=$W/spike/k3
IN=$P/in_$J; SAVE=$P/runs; R=/tmp/xingjche_spk/4957h; ST=$SAVE/STATUS.$J
mkdir -p "$SAVE" "$IN"; ln -sfn /shared_nfs/xingjche/spk4957/in/src "$IN/src"
st() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
A_CPUS=$(seq -s, 64 2 94); A_SIBS=$(seq -s, 65 2 95); B_CPUS=$(seq -s, 182 2 212); B_SIBS=$(seq -s, 183 2 213)
ex() { local lane=$1 cpus=$2 sibs=$3 runs=$4; shift 4
  docker exec -w / -e CPUS="$cpus" -e SIBS="$sibs" -e RUNS="$runs" -e IN="$IN" -e T="$W" -e SAVE="$SAVE" "xingjche_4957_$lane" "$@"; }
finish() { docker exec xingjche_4957_A chown -R 50109788:1000 "$SAVE" "$IN" 2> /dev/null
  docker rm -f xingjche_4957_A xingjche_4957_B > /dev/null 2>&1; st "$1"; exit "${2:-0}"; }
trap 'finish "TERM: containers removed" 143' TERM
st "job $J on $(hostname), $(lscpu | sed -n 's/^Model name: *//p'), load $(cut -d' ' -f1-3 /proc/loadavg)," \
  "tree $W ($(git -C "$W" rev-parse HEAD)), siblings of 64: $(cat /sys/devices/system/cpu/cpu64/topology/thread_siblings_list)," \
  "of 182: $(cat /sys/devices/system/cpu/cpu182/topology/thread_siblings_list), plans $PA $PB"
bash $K/n3h.sh A "$A_CPUS" >> "$ST" 2>&1 && bash $K/n3h.sh B "$B_CPUS" >> "$ST" 2>&1 || finish "FAIL: containers" 1
ex A "$A_CPUS" "$A_SIBS" $R/x bash $K/mkstubh.sh > "$SAVE/mkstub.$J.out" 2>&1 & pa=$!
ex B "$B_CPUS" "$B_SIBS" $R/x bash $W/spike/laws_k3b.sh > "$SAVE/laws_k3b.$J.out" 2>&1 & pb=$!
wait $pa; ra=$?; wait $pb; rb=$?; cat "$SAVE/mkstub.$J.out" "$SAVE/laws_k3b.$J.out" >> "$ST"
[ $ra = 0 ] || finish "FAIL: model stub" 1; [ $rb = 0 ] || finish "FAIL: laws_k3b (bucket-stating re-key)" 1
st "smoke start"
ex A "$A_CPUS" "$A_SIBS" $R/smoke-$J env SMOKE_S=60 timeout 2400 bash $W/spike/timed.sh Kimi-K3 c8 smoke-c8 > "$SAVE/smoke-c8.$J.out" 2>&1 & pa=$!
ex B "$B_CPUS" "$B_SIBS" $R/smoke-$J env SMOKE_S=60 timeout 2400 bash $W/spike/timed.sh Kimi-K3 c1 smoke-c1 > "$SAVE/smoke-c1.$J.out" 2>&1 & pb=$!
wait $pa; wait $pb
ex A "$A_CPUS" "$A_SIBS" $R/smoke-$J python3 -I $K/smokechk.py $R/smoke-$J/smoke-c8 $R/smoke-$J/smoke-c1 2>&1 | tee -a "$ST"
[ "${PIPESTATUS[0]}" = 0 ] || finish "STOP: smoke failed or refused (see smoke-c*.$J.out); no timed runs" 2
st "queues start"
ex A "$A_CPUS" "$A_SIBS" $R/runs bash $W/spike/kq.sh "$PA" > "$SAVE/laneA.$J.out" 2>&1 & pa=$!
ex B "$B_CPUS" "$B_SIBS" $R/runs bash $W/spike/kq.sh "$PB" > "$SAVE/laneB.$J.out" 2>&1 & pb=$!
wait $pa; ra=$?; wait $pb; rb=$?
finish "DONE: lane A rc=$ra, lane B rc=$rb"
