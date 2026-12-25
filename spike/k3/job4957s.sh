#!/bin/bash
#SBATCH -J xj4957s
#SBATCH -A amd-aifw-dev
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -o /shared_nfs/xingjche/spk4957h/runs/job-%j.out
# job4957s.sh PLAN_A PLAN_B (W= the measured worktree): job4957h.sh as it is, with each lane's socket watched, for the
# reproduction the owner ruled on PR #5859 (option b). It refuses a node whose root disk has under 40 GiB free (the
# runs' directories stay on it; node 015 filled), starts spike/k3/sockmon.py on the host beside each lane (lane A: CPUs
# 64-94 even, siblings 65-95; lane B: 182-212 even, siblings 183-213) into P/runs/sockmon.JOB.{A,B}.jsonl, runs
# job4957h.sh, then stops them. spike/k3/sockwin.py sums a lane's samples over a run's aiperf window.
set -u
W=${W:?W, the measured worktree}; K=$W/spike/k3; P=/shared_nfs/xingjche/spk4957h; J=${SLURM_JOB_ID:-x}
mkdir -p "$P/runs"
command -v python3 > /dev/null || { echo "$(date -u +%FT%TZ) job $J on $(hostname): FAIL: no python3 on the host for sockmon.py" | tee -a "$P/runs/STATUS.$J"; exit 1; }
FREE=$(df --output=avail -BG /tmp | tail -1 | tr -dc 0-9)
[ "$FREE" -ge 40 ] || { echo "$(date -u +%FT%TZ) job $J on $(hostname): FAIL: /tmp has ${FREE}G free" | tee -a "$P/runs/STATUS.$J"; exit 1; }
python3 -I $K/sockmon.py "$P/runs/sockmon.$J.A.jsonl" "$(seq -s, 64 2 94)" "$(seq -s, 65 2 95)" & ma=$!
python3 -I $K/sockmon.py "$P/runs/sockmon.$J.B.jsonl" "$(seq -s, 182 2 212)" "$(seq -s, 183 2 213)" & mb=$!
trap 'kill $ma $mb 2> /dev/null' EXIT
bash $K/job4957h.sh "$@"
