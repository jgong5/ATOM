#!/bin/bash
# ctr.sh NAME CPUS [ROCR]: on an AAC pool node, start this spike's rootless podman container NAME from the
# head's image, the launching shell pinned to CPUS (`auto`: every CPU for all eight cards, else the NUMA
# node of ROCR's first card). ROCR, the lease's ROCR_VISIBLE_DEVICES, passes those
# GPUs; without it the container sees none (an empty /sys/class/kfd). Every container gets the node's
# eight RDMA devices (Mooncake's KV writes and the Store) with the host's ionic provider, host network and IPC, the node's NVMe work dir
# N, the AAC home's agent_team and ~/.ssh (deploy.sh reaches D's node by ssh) at their own paths, the
# weights at /models/dsv41, and N's caches. PID 1 is ~/aacspk/reaper.py (AAC has no catatonit).
set -eu
NAME=$1 CPUS=$2 ROCR=${3-}
IMG=${IMG:-docker.io/rocm/atom-dev:nightly_202612151512}
N=/media/NVME/var/tmp/$USER/5333 H=/shared/amdgpu/home/$USER
W=${WEIGHTS:-/media/NVME/var/tmp/$USER/5075/models/DeepSeek-V4.1-Flash}
mkdir -p "$N/cache/root" "$N/cache/triton" "$N/empty_kfd"
if [ "$CPUS" = auto ]; then
    u=${ROCR#GPU-} u=${u%%,*}
    numa=$(cat "$(dirname "$(grep -l "$u" /sys/class/drm/card*/device/unique_id | head -1)")/numa_node")
    CPUS=$([ "$(tr ',' '\n' <<< "$ROCR" | wc -l)" = 8 ] && echo 0-255 || cat "/sys/devices/system/node/node$numa/cpulist")
fi
taskset -cp "$CPUS" $$ > /dev/null
podman image exists "$IMG" || podman pull -q "$IMG" > /dev/null
DEV=(--device /dev/infiniband/rdma_cm)
for u in /dev/infiniband/uverbs*; do DEV+=(--device "$u"); done
# The image's ionic verbs provider does not speak the host driver's ABI: the host's provider replaces it.
L=/usr/lib/x86_64-linux-gnu
DEV+=(-v "$(readlink -f $L/libibverbs/libionic-rdmav34.so):$L/libionic.so.1.0.54.0-149.g3304be71:ro")
if [ -n "$ROCR" ]; then
    DEV+=(--device /dev/kfd --device /dev/dri --group-add keep-groups -e ROCR_VISIBLE_DEVICES="$ROCR")
    # FlyDSL's AOT builds outlive the container, so a point's first traffic compiles nothing: a point whose
    # servers compile is left out of every fit (pair/record.sh's JIT gate).
    # ATOM's and torch's compile caches too, in place of the node's.
    DEV+=(-v "$H/agent_team/5333/flydsl_cache:/app/aiter-test/aiter/jit/flydsl_cache")
    CACHE=$H/agent_team/5333/cache_root
else
    DEV+=(-v "$N/empty_kfd:/sys/class/kfd:ro")
fi
podman rm -f "$NAME" > /dev/null 2>&1 || true
podman run -d --name "$NAME" --network host --ipc host --ulimit nofile=1048576:1048576 --ulimit memlock=-1:-1 \
    --cap-add IPC_LOCK --cap-add SYS_NICE --cap-add SYS_PTRACE "${DEV[@]}" -v "$N:$N" -v "$H/agent_team:$H/agent_team" \
    -v "$H/.ssh:/root/.ssh:ro" -v "$W:/models/dsv41:ro" -v "${CACHE:-$N/cache/root}:/root/.cache" \
    -v "$N/cache/triton:/root/.triton" -v "$H/aacspk/reaper.py:/reaper.py:ro" \
    --entrypoint python3 "$IMG" -u /reaper.py > /dev/null
podman exec "$NAME" bash -c 'git config --global --add safe.directory "*"; ibv_devinfo -l 2>&1 | head -1'
