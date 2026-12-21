#!/bin/bash
# ctr.sh NAME CPUS [ROCR]: on an AAC pool node, start this spike's rootless podman container NAME
# from the pinned image, its launching shell pinned to CPUS (the socket of the lease's GPUs).
# ROCR, the lease's ROCR_VISIBLE_DEVICES, passes the GPUs; without it the container sees no GPU
# (an empty /sys/class/kfd). Mounts: the node's NVMe work dir N at its own path, the AAC home's
# agent_team (trees, inputs) at its own path, the weights' NVMe copy at /models/dsv41, and N's
# caches as /root/.cache and /root/.triton, so a later container on the node finds the JIT and
# Inductor caches an earlier one built (FlyDSL's too under FLYDSL_NODE_CACHE=1, below). PID 1 is ~/aacspk/reaper.py (no catatonit on AAC).
set -eu
NAME=$1 CPUS=$2 ROCR=${3-}
IMG=docker.io/rocm/atom-dev@sha256:b1dba76e168983ee538bb6aecd7275efdc020dc33638750b3f577c64321bd788
N=/media/NVME/var/tmp/$USER/5075 H=/shared/amdgpu/home/$USER
mkdir -p "$N/cache/root" "$N/cache/triton" "$N/empty_kfd"
taskset -cp "$CPUS" $$ > /dev/null
podman image exists "$IMG" || podman pull -q docker.io/rocm/atom-dev:nightly_202612101503 > /dev/null
if [ -n "$ROCR" ]; then
    DEV=(--device /dev/kfd --device /dev/dri --group-add keep-groups -e ROCR_VISIBLE_DEVICES="$ROCR")
else
    DEV=(-v "$N/empty_kfd:/sys/class/kfd:ro")
fi
# FLYDSL_NODE_CACHE=1 (lease.sh's serving steps): aiter's FlyDSL cache is the node's copy, kept
# across containers as the Triton and Inductor caches are, so a real meets the FlyDSL builds an
# earlier server on the node made, not a build while it serves. Traces and measure-ops units read
# the image's own cache: an op graph states no FlyDSL cache file.
if [ "${FLYDSL_NODE_CACHE:-0}" = 1 ]; then
    F=$N/aiter_flydsl_cache
    if [ ! -d "$F" ]; then
        podman run --rm --entrypoint tar "$IMG" -C /app/aiter-test/aiter/jit -cf - flydsl_cache | tar -C "$N" -xf - &&
            mv "$N/flydsl_cache" "$F"
    fi
    DEV+=(-v "$F:/app/aiter-test/aiter/jit/flydsl_cache")
fi
podman rm -f "$NAME" > /dev/null 2>&1 || true
podman run -d --name "$NAME" --network host --ulimit nofile=1048576:1048576 --ulimit memlock=-1:-1 \
    --shm-size 256g "${DEV[@]}" -v "$N:$N" -v "$H/agent_team:$H/agent_team" -v "$H/models:$H/models:ro" \
    -v "$N/models/DeepSeek-V4.1-Flash:/models/dsv41:ro" -v "$N/cache/root:/root/.cache" \
    -v "$N/cache/triton:/root/.triton" -v "$H/aacspk/reaper.py:/reaper.py:ro" \
    --entrypoint python3 "$IMG" -u /reaper.py > /dev/null
podman exec "$NAME" bash -c 'git config --global --add safe.directory "*"; rocm-smi --showuniqueid 2>/dev/null | grep -i "unique id" || true'
