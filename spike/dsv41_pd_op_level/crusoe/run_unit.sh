#!/bin/bash
# run_unit.sh UNIT_TAR GPU_UUID: on an MI355X node, one of #5384's P measure-ops units on the one card GPU_UUID
# (GPU-<16 hex>, as `rocm-smi --showuniqueid` prints it, zero-padded): the tree snapshot (TREE_TAR) unpacked once
# into WORK/tree, the unit into WORK/<unit>, then unit_in.sh in a container of the pinned image with the card
# selected by ROCR_VISIBLE_DEVICES (never HIP_VISIBLE_DEVICES) and the weights at /models/dsv41. Out:
# WORK/<unit>.points.tar, the file to bring back. RUNTIME: docker (default) or podman.
set -u
TAR=$1 UUID=$2
: "${WEIGHTS:?WEIGHTS: the DeepSeek-V4.1-Flash directory}" "${WORK:?WORK: a node-local work directory}"
: "${TREE_TAR:?TREE_TAR: the tree snapshot, compass-*.tar}"
IMG=docker.io/rocm/atom-dev@sha256:b1dba76e168983ee538bb6aecd7275efdc020dc33638750b3f577c64321bd788
RUNTIME=${RUNTIME:-docker}
name=$(basename "$TAR" .tar)
mkdir -p "$WORK/tree"
[ -d "$WORK/tree/ATOM" ] || tar -C "$WORK/tree" -xf "$TREE_TAR"
rm -rf "${WORK:?}/$name" && tar -C "$WORK" -xf "$TAR"
$RUNTIME run --rm --name "p5384_$name" --network host --ipc host --device /dev/kfd --device /dev/dri \
    --group-add video --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
    -e ROCR_VISIBLE_DEVICES="$UUID" -v "$WORK:/work" -v "$WEIGHTS:/models/dsv41:ro" \
    --entrypoint bash "$IMG" /work/tree/ATOM/spike/dsv41_pd_op_level/crusoe/unit_in.sh "/work/$name"
