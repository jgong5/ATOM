#!/bin/bash
# img6597.sh CPUS JOB: on an AAC node, the image IMG (default localhost/xingjche_6597:aiter_c2f06e016) ensured and checked,
# under the node's lock U/.img6597.lock (one build a node). An image already there is checked only. A missing one is
# built as ctrix built it on gpu-44 (12-29 11:28 Beijing, ID bc18206e899c there): the 12-20 nightly
# docker.io/rocm/atom-dev:nightly_202612201550 with only /app/aiter-test checked out at c2f06e016 and its submodule
# 3rdparty/composable_kernel at f93c029e09, committed as IMG. A build on another node gets another image ID; the
# check is what the image holds:
#   aiter's source at c2f06e016 (`git describe --dirty` v0.1.30-101-gc2f06e016), composable_kernel at f93c029e09,
#   `import aiter` from /app/aiter-test (aiter.__file__), torch 2.10.0, and threadpoolctl (#5357's port reads it).
# Prints "image IMG id <12> ok" and exits 0, or "image: <why>" and exits 1. Pinned to CPUS by the caller.
set -u
CPUS=${1:?cpus} JOB=${2:?job}
U=/media/NVME/var/tmp/$USER IMG=${IMG:-localhost/xingjche_6597:aiter_c2f06e016}
BASE=docker.io/rocm/atom-dev:nightly_202612201550 BUILD=xingjche_6597_imgbuild_$JOB
log() { echo "$(date -u +%FT%TZ) image: $*"; }
mkdir -p "$U"
exec 7> "$U/.img6597.lock"
flock -w 3600 7 || { log "another build held the node's image lock for 60 min"; exit 1; }
CHECK='set -e
cd /app/aiter-test
d=$(git describe --dirty --always); c=$(git -C 3rdparty/composable_kernel rev-parse HEAD)
f=$(python3 -c "import os, aiter; print(os.path.realpath(aiter.__file__))" 2>/dev/null | tail -1)
t=$(python3 -c "import torch; print(torch.__version__)" 2>/dev/null | tail -1)
p=$(python3 -c "import threadpoolctl; print(threadpoolctl.__version__)" 2>/dev/null | tail -1)
echo "describe=$d ck=$c aiter_file=$f torch=$t threadpoolctl=${p:-none}"
[ "$d" = v0.1.30-101-gc2f06e016 ] && [ "${c:0:10}" = f93c029e09 ] && [[ $f == /app/aiter-test/* ]] && [[ $t == 2.10.0* ]]'
if ! podman image exists "$IMG"; then
  log "$IMG absent: building it from $BASE"
  podman image exists "$BASE" || taskset -c "$CPUS" podman pull -q "$BASE" > /dev/null || { log "pull of $BASE failed"; exit 1; }
  podman rm -f "$BUILD" > /dev/null 2>&1
  taskset -c "$CPUS" podman run --name "$BUILD" --entrypoint bash "$BASE" -c 'set -e
cd /app/aiter-test
git config --global --add safe.directory "*"
git cat-file -e c2f06e016^{commit} 2> /dev/null || git fetch -q origin
git checkout -q c2f06e016
git submodule update --init -q 3rdparty/composable_kernel || true
cd 3rdparty/composable_kernel
git cat-file -e f93c029e09^{commit} 2> /dev/null || git fetch -q origin
git checkout -q f93c029e09
cd /app/aiter-test
git status --porcelain --ignore-submodules=none | head -5' || { log "checkout in $BUILD failed"; podman rm -f "$BUILD" > /dev/null 2>&1; exit 1; }
  podman commit -q "$BUILD" "$IMG" > /dev/null || { log "commit of $BUILD failed"; podman rm -f "$BUILD" > /dev/null 2>&1; exit 1; }
  podman rm -f "$BUILD" > /dev/null 2>&1
  log "built $IMG"
fi
id=$(podman image inspect -f '{{.Id}}' "$IMG" | cut -c1-12)
out=$(taskset -c "$CPUS" podman run --rm --entrypoint bash "$IMG" -c "git config --global --add safe.directory '*'; $CHECK" 2>&1); rc=$?
log "$IMG id $id: $(echo "$out" | tail -1)"
[ $rc = 0 ] || { log "$IMG id $id is not aiter c2f06e016 / composable_kernel f93c029e09 / torch 2.10.0"; exit 1; }
echo "$out" | tail -1 | grep -q "threadpoolctl=none" && log "threadpoolctl absent: #5357's commit cannot be used"
echo "image $IMG id $id ok"
