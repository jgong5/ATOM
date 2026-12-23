#!/bin/bash
# results_all.sh: inside gocpu.sh's container, results.sh over search_admit/ (the 44 points) and over search/ (arm A
# seed 0's first run, without the HTTP admit), then diag_http.sh (arm A seed 0's first run against the HTTP c512
# record, by part). Exits 1 when one of them does.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
rc=0
bash "$K/results.sh" "$H/agent_team/5333/search_admit" || rc=1
bash "$K/results.sh" "$H/agent_team/5333/search" || rc=1
bash "$K/diag_http.sh" || rc=1
echo "results_all: rc=$rc"
exit $rc
