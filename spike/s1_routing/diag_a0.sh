#!/bin/bash
# diag_a0.sh: inside gocpu.sh's container, where arm A seed 0's first run's TTFT goes against brecAx2's
# (tools/split_compare.py at task-5332's checkout). Out: S/a0_diag/ (split.json, compare.json, compare.txt).
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333-sim@fa94b8ff39/ATOM S=$H/agent_team/5333/search
mkdir -p "$S/a0_diag" && cd / &&
    PYTHONPATH=$T python3 "$K/tools/split_compare.py" "$H/agent_team/5333/real/brecAx2" \
        "$S/points/A-s0/runs/A-c512-s0" "$S/a0_diag" > "$S/a0_diag/compare.txt" 2>&1
echo "diag_a0: rc=$?"
