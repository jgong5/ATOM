#!/bin/bash
# go_c128.sh: queue for one card on node 40 (CPU only), read the new-list c128 sim's P step lines and park
# stamps there (pside_parks.py, about 0.2 GB, ionice idle, nice 10, NUMA 1 memory), then release at once.
set -u
A=/share_nfs/xingjche/agent_team/setup/onaac.sh; H=/shared/amdgpu/home/xingjche_qle
G=/tmp/c5384a2/grant_40d.txt
$A agp acquire -g 1 --node 40 --strict -t 1h --wait --timeout 3h -p "jgong5/ATOM#5384 lever (a2): read the new-list c8 and c128 sims' P step lines and park stamps with their Store loads (about 0.25 GB, ionice idle), CPU only, released at once" > $G 2>&1
L=$(grep -oE 'GRANTED A[0-9a-f]+' $G | awk '{print $2}')
[ -n "$L" ] || { echo "not granted"; cat $G; exit 1; }
echo "lease $L at $(date -u +%TZ)"
CPUS=$(bash /share_nfs/xingjche/agent_team/scratch/5384/slurm_cpus.sh $G)
FREE=$(bash /share_nfs/xingjche/agent_team/scratch/5384/free_cpus.sh 40 "$CPUS" 2>/dev/null)
NODE=1; case $FREE in 0*|1[0-9]-*|[2-5][0-9]*) NODE=0;; esac
echo "cpus $CPUS free $FREE numa $NODE"
$A 40 bash -c "timeout 900 ionice -c3 taskset -c $FREE nice -n 10 numactl --membind=$NODE bash $H/agent_team/5384a2/work_parks/run_parks.sh; echo rc=\$?"
$A agp release $L --note "a2: new-list c128 P step lines and park stamps read" 2>&1 | tail -1
$A agp mine 2>&1 | grep -c "$L" || true
mkdir -p /tmp/c5384a2/p2 && $A get $H/agent_team/5384a2/c128p2 /tmp/c5384a2/p2/c128 && $A get $H/agent_team/5384a2/c8p2 /tmp/c5384a2/p2/c8 && ls -la /tmp/c5384a2/p2/*
