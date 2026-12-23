#!/bin/bash
# diag_intake.sh: inside gocpu.sh's container, each side's API loop at c512 and c256 against its host law's intake
# (tools/intake_load.py). Out: S/a0_diag/intake.txt.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
O=$H/agent_team/5333/pair S=$H/agent_team/5333/search
{
    for r in c512 load; do
        python3 "$K/tools/intake_load.py" "$O/$r" decode 0.0018894573939208154 1.7467670298948846e-08
        python3 "$K/tools/intake_load.py" "$O/$r" prefill 0.0010784907769977397 7.620268160530029e-09
    done
} > "$S/a0_diag/intake.txt" 2>&1
echo "diag_intake: rc=$?"
