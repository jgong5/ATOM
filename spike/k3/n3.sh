# n3.sh LANE CPUS: on the timing node, start lane LANE's timing container pinned to CPUS (docker --cpuset-cpus), with
# the measured tree, IN and RUNS at the same paths inside, Perry's kimi directory read-only, the weights read-only.
set -eu
LANE=$1 CPUS=$2
IMG=rocm/atom-dev:nightly_202612080903   # HEAD needs aiter.spec_verify_pick (227df9bfa); the tree's README image
mkdir -p /tmp/xingjche_spk/4957/models/Kimi-K3
docker rm -f xingjche_4957_$LANE > /dev/null 2>&1 || true
docker run -d --init --name xingjche_4957_$LANE --network host --ipc host --cpuset-cpus "$CPUS" \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ulimit nofile=1048576:1048576 \
  --tmpfs /root/.cache:exec \
  -v /tmp/xingjche_spk:/tmp/xingjche_spk \
  -v /shared_nfs/xingjche:/shared_nfs/xingjche \
  -v /shared_nfs/perzhang/kimi:/shared_nfs/perzhang/kimi:ro \
  -v /tmp/xingjche_spk/4957/models/Kimi-K3:/models/Kimi-K3:ro -v /shared_nfs/huggingface_models/moonshotai/Kimi-K3:/src/Kimi-K3:ro \
  -v /shared_nfs/huggingface_models/Inferact/Kimi-K3-DSpark:/models/Kimi-K3-DSpark:ro \
  -v /shared_nfs/hf-hub-cache:/shared_nfs/hf-hub-cache:ro \
  "$IMG" sleep infinity > /dev/null
docker exec xingjche_4957_$LANE bash -lc 'git config --global --add safe.directory "*"; taskset -cp $$; python3 -c "import torch, aiter; print(torch.__version__)" 2>&1 | tail -1'
docker image inspect -f '{{json .RepoDigests}}' "$IMG"
