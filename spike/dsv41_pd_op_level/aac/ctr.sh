#!/bin/bash
# ctr.sh NAME CPUS [ROCR]: on an AAC pool node, inside an agp lease of ours, start #5384's rootless
# podman container NAME from the pinned image, its launching shell pinned to CPUS (`auto`: every CPU
# for all eight cards, else the NUMA node of ROCR's first card). ROCR, the lease's
# ROCR_VISIBLE_DEVICES, passes the GPUs; without it the container sees no GPU (an empty
# /sys/class/kfd). Every container gets the node's RDMA devices with the host's ionic verbs provider
# in place of the image's (#5333's run record 7937137731: the image's does not speak the host
# driver's ABI), host network and IPC, the node's NVMe work dir N at its own path, the AAC home's
# agent_team and ~/.ssh (deploy.sh reaches D's node by ssh) at their own paths, the weights at
# /models/dsv41 (WEIGHTS, else N's NVMe copy, else the home copy), and N's caches as /root/.cache
# and /root/.triton, N/aiter_flydsl_cache (when it exists) as a GPU container's FlyDSL cache;
# each path RO names (space-separated) read-only at its own path. PID 1 is
# ~/aacspk/reaper.py (no catatonit on AAC). From #5075's and #5333's ctr.sh.
set -eu
NAME=$1 CPUS=$2 ROCR=${3-}
IMG=docker.io/rocm/atom-dev@sha256:b1dba76e168983ee538bb6aecd7275efdc020dc33638750b3f577c64321bd788
N=/media/NVME/var/tmp/$USER/5384 H=/shared/amdgpu/home/$USER
W=${WEIGHTS:-$N/models/DeepSeek-V4.1-Flash}
[ -d "$W" ] || W=$H/models/DeepSeek-V4.1-Flash
mkdir -p "$N/cache/root" "$N/cache/triton" "$N/empty_kfd"
if [ "$CPUS" = auto ]; then
    u=${ROCR#GPU-} u=${u%%,*}
    numa=$(cat "$(dirname "$(grep -l "$u" /sys/class/drm/card*/device/unique_id | head -1)")/numa_node")
    CPUS=$([ "$(tr ',' '\n' <<< "$ROCR" | wc -l)" = 8 ] && echo 0-255 || cat "/sys/devices/system/node/node$numa/cpulist")
fi
taskset -cp "$CPUS" $$ > /dev/null
podman image exists "$IMG" || podman pull -q docker.io/rocm/atom-dev:nightly_202612101503 > /dev/null
DEV=(--device /dev/infiniband/rdma_cm)
for u in /dev/infiniband/uverbs*; do DEV+=(--device "$u"); done
L=/usr/lib/x86_64-linux-gnu
lib=$(podman run --rm --entrypoint bash "$IMG" -c "ls $L/libionic.so.1.* 2> /dev/null | head -1")
[ -z "$lib" ] || DEV+=(-v "$(readlink -f $L/libibverbs/libionic-rdmav34.so):$lib:ro")
if [ -n "$ROCR" ]; then
    DEV+=(--device /dev/kfd --device /dev/dri --group-add keep-groups -e ROCR_VISIBLE_DEVICES="$ROCR")
    # aiter's FlyDSL builds as an earlier container on this node left them (flydsl_keep.sh), so a
    # server meets them built rather than building them while it serves (#5075's FLYDSL_NODE_CACHE)
    F=$N/aiter_flydsl_cache
    [ ! -d "$F" ] || DEV+=(-v "$F:/app/aiter-test/aiter/jit/flydsl_cache")
else
    DEV+=(-v "$N/empty_kfd:/sys/class/kfd:ro")
fi
for r in ${RO:-}; do DEV+=(-v "$r:$r:ro"); done
podman rm -f "$NAME" > /dev/null 2>&1 || true
podman run -d --name "$NAME" --network host --ipc host --ulimit nofile=1048576:1048576 --ulimit memlock=-1:-1 \
    --cap-add IPC_LOCK --cap-add SYS_NICE "${DEV[@]}" -v "$N:$N" -v "$H/agent_team:$H/agent_team" \
    -v "$H/.ssh:/root/.ssh:ro" -v "$W:/models/dsv41:ro" -v "$N/cache/root:/root/.cache" \
    -v "$N/cache/triton:/root/.triton" -v "$H/aacspk/reaper.py:/reaper.py:ro" \
    --entrypoint python3 "$IMG" -u /reaper.py > /dev/null
podman exec "$NAME" bash -c 'git config --global --add safe.directory "*"; rocm-smi --showuniqueid 2>/dev/null | grep -i "unique id" || true'
