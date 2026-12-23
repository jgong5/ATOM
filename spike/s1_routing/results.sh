#!/bin/bash
# results.sh [S]: inside gocpu.sh's container, S1's results over S, by default search_admit/ (the 44 points under the
# HTTP admit):
# tools/table.py's table; attr.py over brecAx2 and every point's run, 8 at once; tools/paired.py's arms against
# arm A by seed. Runs from a copy of the kit outside it while arms still run from the kit. Out: S/table.md,
# S/table.json, S/attr.jsonl (errors in S/attr.err), S/paired.md, S/paired.json.
set -u
P=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333-sim@fa94b8ff39/ATOM S=${1:-$H/agent_team/5333/search_admit}
cd / || exit 1
python3 "$P/tools/table.py" "$S" > "$S/table.md" 2>&1 || exit 1
ls -d "$H/agent_team/5333/real/brecAx2" "$S"/points/*-s*/runs/*-s*/ |
    PYTHONPATH=$T xargs -P 8 -I{} python3 "$P/tools/attr.py" {} > "$S/attr.jsonl" 2> "$S/attr.err"
python3 "$P/tools/paired.py" "$S" "$S/attr.jsonl" > "$S/paired.md" 2>&1
echo "results: rc=$?"
