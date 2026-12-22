#!/bin/bash
# search_a.sh SEED...: inside gocpu.sh's container, arm A's points at those seeds (search.sh A:SEED...), then each
# one's run against arm A's real run, PerryZhang01's brecAx2 copied to the AAC home, by one_real.py at task-5332's
# checkout with its THIRDS / FIRST_TOKEN / WARMUP_HITS views, as a0.sh checks seed 0's first run. Out:
# S/points/A-s<SEED>.one_real.txt, S search.sh's. Exits 1 when the search or a check does.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333-sim@fa94b8ff39/ATOM S=$H/agent_team/5333/search
grep -qs COMPASS_HTTP_ADMIT "$H/agent_team/5333/store/pairs/pair.json" && S=${S}_admit
pts=() rc=0
for s in "$@"; do pts+=("A:$s"); done
bash "$K/search.sh" "${pts[@]}" || rc=1
cd /
for s in "$@"; do
    run=$(ls -d "$S"/points/A-s"$s"/runs/*-s"$s" | head -1)
    COMPASS_ONE_REAL_THIRDS=1 COMPASS_ONE_REAL_FIRST_TOKEN=1 COMPASS_ONE_REAL_WARMUP_HITS=1 PYTHONPATH=$T \
        python3 "$T/scripts/compass/one_real.py" "$H/agent_team/5333/real/brecAx2" "$run" > "$S/points/A-s$s.one_real.txt" 2>&1
    echo "search_a: one_real rc=$? on $run"
done
exit $rc
