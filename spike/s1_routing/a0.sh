#!/bin/bash
# a0.sh: inside gocpu.sh's container, the side pair's entry with its params (pair.sh), arm A seed 0 alone
# (search.sh A:0), then its run against arm A's real run,
# PerryZhang01's brecAx2 copied to the AAC home, by one_real.py at task-5332's checkout, with each of its
# THIRDS / FIRST_TOKEN / WARMUP_HITS views. Out: S/a0_one_real.txt.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333-sim@fa94b8ff39/ATOM S=$H/agent_team/5333/search
bash "$K/pair.sh" || exit 1
bash "$K/search.sh" A:0 || exit 1
run=$(ls -d "$S"/points/A-s0/runs/*-s0 | head -1)
cd / && COMPASS_ONE_REAL_THIRDS=1 COMPASS_ONE_REAL_FIRST_TOKEN=1 COMPASS_ONE_REAL_WARMUP_HITS=1 PYTHONPATH=$T \
    python3 "$T/scripts/compass/one_real.py" "$H/agent_team/5333/real/brecAx2" "$run" > "$S/a0_one_real.txt" 2>&1
echo "a0: one_real rc=$? on $run"
