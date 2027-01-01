#!/bin/sh
# Serve Qwen4-35B-A3B on one GPU from an image of docker/qwen4_fixes.dockerfile.
#   IMAGE=atom-qwen4-fixes:<sha> MODEL=<repo dir of the HF cache> SNAPSHOT=<revision> \
#   GPU=<n> PORT=<http port> NAME=<container> scripts/serve_qwen4_fixes.sh
# Set ENGINE_PORT too when another server runs on the host.
# Extra arguments go to docker run, for example -d or --rm.
# GPU_PINNED_MIN_XFER_SIZE (MiB) keeps HIP from pinning the mapped weight files. A
# driver without "drm/amdkfd: wait for the queue quiesce in concurrent SVM
# evictions" can copy a stale page from them, without an error.
set -eu
: "${IMAGE:?}" "${MODEL:?}" "${SNAPSHOT:?}" "${GPU:?}" "${PORT:?}" "${NAME:?}"
# Snapshots link into ../../blobs, so the whole repo directory is mounted.
exec docker run "$@" --name "$NAME" --network host --ipc host \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(getent group video | cut -d: -f3)" \
  --security-opt label=disable \
  --mount "type=bind,src=$MODEL,dst=/data/models/qwen4repo,readonly" \
  -e HIP_VISIBLE_DEVICES="$GPU" -e HF_HUB_OFFLINE=1 \
  -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e GPU_PINNED_MIN_XFER_SIZE=1048576 \
  "$IMAGE" python -m atom.entrypoints.openai_server \
  --model "/data/models/qwen4repo/snapshots/$SNAPSHOT" \
  --served-model-name Qwen/Qwen4-35B-A3B --trust-remote-code \
  --tensor-parallel-size 1 --host 127.0.0.1 --server-port "$PORT" --port "${ENGINE_PORT:-18421}" \
  --max-num-batched-tokens 65536 --method mtp --num-speculative-tokens 2
