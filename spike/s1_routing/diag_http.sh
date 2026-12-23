#!/bin/bash
# diag_http.sh: inside gocpu.sh's container, arm A seed 0's first run's TTFT parts against the c512 record's, the
# side pair's real run over HTTP (1P1D) where brecAx2 ran over gRPC sessions: the record's request split, made in
# a view of it (its deployment's files and its point's client export, linked), then tools/split_compare.py.
# Out: S/a0_diag/http/ (compare.txt).
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333-sim@fa94b8ff39/ATOM S=$H/agent_team/5333/search R=$H/agent_team/5333/pair/c512
V=$S/a0_diag/c512view O=$S/a0_diag/http
mkdir -p "$V" "$O"
for f in "$R"/real/*; do ln -sfn "$f" "$V/"; done
ln -sfn "$R/c512_900/artifacts" "$V/artifacts"
cd / && PYTHONPATH=$T python3 -c 'import sys; from compass.engines.atom.report import split; d = split.write(sys.argv[1]); print(d.get("refused") or len(d["requests"]))' "$V" > "$O/split.log" 2>&1 &&
    PYTHONPATH=$T python3 "$K/tools/split_compare.py" "$V" "$S/points/A-s0/runs/A-c512-s0" "$O" > "$O/compare.txt" 2>&1
echo "diag_http: rc=$?"
