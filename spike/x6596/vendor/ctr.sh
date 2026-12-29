#!/bin/bash
# ctr.sh NAME KIND: start (if not running) a spike container on this node, as node2's xingjche_*_node2 ones were:
# own netns, nofile 1048576, shm 64g, tmpfs /root/.cache /tmp /var/tmp,
# /sys/class/kfd masked by an empty dir (no GPU), and KIND's mounts (4921 | 4923 | 4922) at node2's paths.
# jgong5/ATOM#6596: the image defaults to the 12-20 nightly (the integration tip's timed runs, #5153, the batch S vs
# T0); reaper.py is the one beside this script; kind 4922 also mounts the node's aiperf 0.16 venv (spk/4921/in16, the batch's) read only; CTR_MEM, when set, is
# the container's memory limit (and its swap), and a start that cannot set it refuses.
set -eu
NAME=$1 KIND=$2 IMG=${IMG:-docker.io/rocm/atom-dev:nightly_202612201550} S=/media/NVME/var/tmp/$USER/spk
mkdir -p $S/empty_kfd $S/pins
podman container exists "$NAME" && [ "$(podman inspect -f '{{.State.Running}}' "$NAME")" = true ] && exit 0
podman rm -f "$NAME" >/dev/null 2>&1 || true
M=(-v $S/empty_kfd:/sys/class/kfd:ro -v "$(cd "$(dirname "$0")" && pwd)/reaper.py:/reaper.py:ro")
case $KIND in
4921|4923) M+=(-v $S/$KIND:/tmp/xingjche_spk/$KIND) ;;
4922) X=$S/4922; mkdir -p $S/cpuset/$NAME; [ -s $S/cpuset/$NAME/cpuset.cpus ] || cat $S/pins/$NAME > $S/cpuset/$NAME/cpuset.cpus 2>/dev/null; M+=(-v $S/cpuset/$NAME:/sys/fs/cgroup/cpuset:ro -v $X:/data/xingjche/spk/4922 -v $X:/tmp/xingjche_spk/4922
        -v $X/models/x/dsv41:/share_nfs/xingjche/x8p16d/models/dsv41:ro -v $X/models/p/dsv41:/models/dsv41:ro
        -v $X/models/q:/share_nfs/models/Qwen:ro
        -v $X/in/traces.jsonl:/share_nfs/xingjche/x8p16d/inputs/cc/traces.jsonl:ro
        -v $X/in/traces.jsonl:/share_nfs/xingjche/agent_team/4248/inputs/cc/traces.jsonl:ro
        -v $S/4921/in16:/tmp/xingjche_spk/4921/in16:ro) ;;
*) echo "ctr: unknown kind $KIND" >&2; exit 2 ;;
esac
MEM=(); [ -z "${CTR_MEM:-}" ] || MEM=(--memory "$CTR_MEM" --memory-swap "$CTR_MEM")
podman run -d --name "$NAME" ${MEM[@]+"${MEM[@]}"} --ulimit nofile=1048576:1048576 --shm-size 64g \
  --tmpfs /root/.cache:exec,size=50g --tmpfs /tmp:exec,size=300g --tmpfs /var/tmp:exec,size=20g \
  "${M[@]}" --entrypoint python3 "$IMG" -u /reaper.py > /dev/null
podman exec "$NAME" bash -c 'git config --global --add safe.directory "*"; python3 -c "import torch, aiter; print(\"ctr ok\", torch.__version__)" 2>&1 | tail -1'
