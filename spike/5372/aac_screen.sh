#!/bin/bash
# aac_screen.sh TAG CASE C: one point of the DeepSeek-V4.1 step-roofline layout screen (wuhuikx/LLM-Booster#899,
# /share_nfs/xingjche/dsv41roof/simR.sh) on an AAC node, under ROOF_SHA's tree. simR.sh's inner part runs unchanged
# (case_of CASE at concurrency C, DUR s, the step roofline alone, no host laws); only its container differs:
#   - rootless podman for docker; rootless podman has no cpuset, so this shell pins itself to CPUS first;
#   - /share_nfs is the mirror in AAC home ($IN: dsv41roof, c512opt's env and fits, the trace file);
#   - the model is AAC's copy of DeepSeek-V4.1-Flash (atom digest sha256:8be45ce0, the screen's readings' key).
# ROOF_SHA: 5b7242da8, the screen's tree (a stamped snapshot), or 53349630f, that tree with the data-parallel
# prefill fix (spike/5372/port_fix.py): a git checkout holding 5b7242da8, so the router built there (atom/mesh is
# unchanged) passes the tree's router check.
# env: ROOF_SHA, CPUS (OS CPUs), DUR (3600), CHECK_ONLY. Out: $OUT/TAG/ and $OUT/TAG.logs/ on the node's NVMe.
set -u
TAG=${1:?tag}; CASE=${2:?case}; C=${3:?concurrency}
ROOF_SHA=${ROOF_SHA:?5b7242da8 or 53349630f}; CPUS=${CPUS:?OS CPUs}; DUR=${DUR:-3600}
IN=$HOME/agent_team/5372/in
OUT=/media/NVME/var/tmp/$USER/5372/screen/$ROOF_SHA
IMAGE=docker.io/rocm/atom-dev@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37
M=/models/deepseek-ai/DeepSeek-V4.1-Flash-1017
mkdir -p "$OUT"
{ [ -e "$OUT/$TAG" ] || [ -e "$OUT/$TAG.logs" ]; } && { echo "screen: $ROOF_SHA/$TAG exists"; exit 1; }
mkdir -p "$OUT/$TAG.logs"
printf 'CASE=%s C=%s DUR=%s ROOF_SHA=%s CPUS=%s HOST=%s CHECK_ONLY=%s\n' "$CASE" "$C" "$DUR" "$ROOF_SHA" "$CPUS" \
  "$(hostname -s)" "${CHECK_ONLY:-0}" > "$OUT/$TAG.logs/sim.env"
taskset -cp "$CPUS" $$ > /dev/null
exec podman run -d --rm --name "xingjche_5372_${ROOF_SHA}_$TAG" --shm-size 64g --ulimit nofile=1048576:1048576 \
  -e ROOF_SHA="$ROOF_SHA" -e DUR="$DUR" -e CHECK_ONLY="${CHECK_ONLY:-0}" -e SOUT=/simsR -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$IN/share_nfs:/share_nfs" -v "$HOME/models/DeepSeek-V4.1-Flash:$M:ro" -v "$OUT:/simsR" \
  --entrypoint bash "$IMAGE" -c "git config --global --add safe.directory '*'; nice -n 19 bash \
  /share_nfs/xingjche/dsv41roof/simR.sh $TAG $CASE $C inner > /simsR/$TAG.logs/sim.out 2>&1"
