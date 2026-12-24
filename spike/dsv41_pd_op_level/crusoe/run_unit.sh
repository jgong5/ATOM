#!/bin/bash
# run_unit.sh UNIT_TAR GPU_UUID: on an MI355X node, one of #5384's P measure-ops units on the one card GPU_UUID
# (GPU-<16 hex>): the tree snapshot (TREE_TAR) unpacked once into WORK/tree, the unit into WORK/<unit>, then
# P5384/unit_in.sh in a container of the pinned image, the card selected by ROCR_VISIBLE_DEVICES (never
# HIP_VISIBLE_DEVICES), the weights at /models/dsv41, and WORK's shared FlyDSL, Triton and root caches (run_job.sh
# seeds them) mounted so a unit meets the kernels an earlier one built. Out: WORK/<unit>.points.tar; the unit's
# own directory is removed once packed, so /tmp holds about one unit a card at a time.
# RUNTIME: docker (default) or podman.
set -u
TAR=$1 UUID=$2
: "${P5384:?P5384: this folder}" "${WEIGHTS:?WEIGHTS: the DeepSeek-V4.1-Flash directory}"
: "${WORK:?WORK: a node-local work directory}" "${TREE_TAR:?TREE_TAR: the tree snapshot, compass-*.tar}"
IMG=docker.io/rocm/atom-dev@sha256:b1dba76e168983ee538bb6aecd7275efdc020dc33638750b3f577c64321bd788
RUNTIME=${RUNTIME:-docker}
name=$(basename "$TAR" .tar)
mkdir -p "$WORK/tree" "$WORK/cache/flydsl" "$WORK/cache/triton" "$WORK/cache/root"
(
    flock 9
    [ -d "$WORK/tree/ATOM" ] || tar -C "$WORK/tree" -xf "$TREE_TAR"
) 9> "$WORK/tree.lock"
rm -rf "${WORK:?}/$name" "$WORK/$name.points.tar" && tar -C "$WORK" -xf "$TAR"
CACHE=()
[ -e "$WORK/cache/flydsl/.seeded" ] && CACHE+=(-v "$WORK/cache/flydsl:/app/aiter-test/aiter/jit/flydsl_cache")
$RUNTIME run --rm --name "p5384_$name" --network host --ipc host --device /dev/kfd --device /dev/dri \
    --group-add video --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
    -e ROCR_VISIBLE_DEVICES="$UUID" -v "$WORK:/work" -v "$WEIGHTS:/models/dsv41:ro" "${CACHE[@]}" \
    -v "$WORK/cache/triton:/root/.triton" -v "$WORK/cache/root:/root/.cache" -v "$P5384/unit_in.sh:/unit_in.sh:ro" \
    --entrypoint bash "$IMG" /unit_in.sh "/work/$name"
rc=$?
[ -e "$WORK/$name.points.tar" ] && rm -rf "${WORK:?}/$name"
exit $rc
