#!/bin/bash
# img6597.sh CPUS JOB [check]: on an AAC node, the image IMG (default localhost/xingjche_6597:aiter_c2f06e016), accepted
# by what it holds, not by its id (ctrix, 12-30 00:42: each node builds its own, so ids differ):
#   - its base is docker.io/rocm/atom-dev:nightly_202612201550 of digest BASE_DIGEST (the tag gpu-44 used, pinned
#     whole below): the base is on the node with that digest, and
#     IMG's layers are the base's plus one (the commit of the checkout: nothing else added);
#   - /app/aiter-test: `git describe --tags --always --dirty` is v0.1.30-101-gc2f06e016 (clean),
#     3rdparty/composable_kernel is at f93c029e09, and `import aiter` loads it (aiter.__file__ under /app/aiter-test);
#   reported beside: torch (2.10.0), threadpoolctl (#5357's port reads it). Every container here has --memory 32g.
# Without "check", an absent IMG is first built as ctrix's mkimg6597.sh (md5 584e8eb18e8f) builds it: the base with
# /app/aiter-test checked out at c2f06e016 and the submodule at the commit c2f06e016 records (offline, else a
# depth-1 fetch), committed as IMG with the base's ENTRYPOINT and CMD; one build a node (the lock U/.img6597.lock),
# its container xingjche_6597_imgbuild_JOB; the check's container is xingjche_6597_imgchk_JOB (--rm; named, so one
# that a timeout leaves is seen). Prints "image IMG id <12> ok: ..." and exits 0, or "image: <why>", 1.
set -u
CPUS=${1:?cpus} JOB=${2:?job} MODE=${3:-ensure}
U=/media/NVME/var/tmp/$USER IMG=${IMG:-localhost/xingjche_6597:aiter_c2f06e016}
BASE=docker.io/rocm/atom-dev:nightly_202612201550 BUILD=xingjche_6597_imgbuild_$JOB CHK=xingjche_6597_imgchk_$JOB
# the base's whole digest, as `podman image inspect -f '{{.Digest}}'` printed it on gpu-43 (ctrix, 12-30 00:38)
BASE_DIGEST=sha256:e10b02308d1c108d33e9a5c701bc7ec73182469d8deab08c4e2c25f877ac0f44
log() { echo "$(date -u +%FT%TZ) image: $*"; }
exists() {  # IMAGE: 0 present, 1 absent; no answer in 60 s (or another podman error) stops here, nothing built
  timeout 60 podman image exists "$1"; local r=$?
  [ $r -le 1 ] && return $r
  log "podman image exists $1 gave no answer (rc $r): stopped, nothing built"; exit 1
}
mkdir -p "$U"
if [ "$MODE" != check ] && ! exists "$IMG"; then
  exec 7> "$U/.img6597.lock"
  flock -w 3600 7 || { log "another build held the node's image lock for 60 min"; exit 1; }
  if ! exists "$IMG"; then
    exists "$BASE" || { log "$IMG and its base $BASE are both absent"; exit 1; }
    log "$IMG absent: building it from $BASE as mkimg6597.sh does"
    podman rm -f "$BUILD" > /dev/null 2>&1
    taskset -c "$CPUS" timeout 600 podman run --name "$BUILD" --memory 32g --entrypoint bash "$BASE" -c 'cd /app/aiter-test
G="git -c safe.directory=*"
$G checkout -q c2f06e016 || exit 1
S=3rdparty/composable_kernel; want=$($G ls-tree HEAD $S | awk "{print \$3}")
if $G -C $S cat-file -e $want 2> /dev/null; then $G -C $S checkout -q $want
else timeout 40 $G -C $S fetch -q --depth 1 origin $want; $G -C $S checkout -q $want; fi
echo "describe $($G describe --tags --always --dirty), submodule $($G -C $S rev-parse HEAD)"' || {
      log "checkout in $BUILD failed"; podman rm -f "$BUILD" > /dev/null 2>&1; exit 1; }
    EP=$(timeout 60 podman inspect --format '{{json .Config.Entrypoint}}' "$BASE") &&
      CM=$(timeout 60 podman inspect --format '{{json .Config.Cmd}}' "$BASE") ||
      { log "$BASE's ENTRYPOINT and CMD not read: nothing committed"; podman rm -f "$BUILD" > /dev/null 2>&1; exit 1; }
    args=(); if [ "$EP" != null ]; then args+=(--change "ENTRYPOINT $EP"); else args+=(--change 'ENTRYPOINT []'); fi
    [ "$CM" != null ] && args+=(--change "CMD $CM")
    timeout 600 podman commit -q "${args[@]}" "$BUILD" "$IMG" > /dev/null || { log "commit of $BUILD failed"; podman rm -f "$BUILD" > /dev/null 2>&1; exit 1; }
    podman rm -f "$BUILD" > /dev/null 2>&1
    log "built $IMG"
  fi
  flock -u 7
fi
exists "$IMG" || { log "$IMG absent"; exit 1; }
id=$(timeout 60 podman image inspect -f '{{.Id}}' "$IMG" | cut -c1-12)
[ -n "$id" ] || { log "$IMG: its id not read"; exit 1; }
bd=$(timeout 60 podman image inspect -f '{{.Digest}}' "$BASE" 2> /dev/null)
[ "$bd" = "$BASE_DIGEST" ] || { log "$IMG id $id: base $BASE has digest '${bd:-absent}', not $BASE_DIGEST"; exit 1; }
python3 -B -I -c 'import json, sys
a, b = (json.loads(x)["Layers"] for x in sys.argv[1:3])
sys.exit(not (b and len(a) == len(b) + 1 and a[:len(b)] == b))' "$(timeout 60 podman image inspect -f '{{json .RootFS}}' "$IMG")" "$(timeout 60 podman image inspect -f '{{json .RootFS}}' "$BASE")" ||
  { log "$IMG id $id: its layers are not $BASE's plus one"; exit 1; }
podman rm -f "$CHK" > /dev/null 2>&1
out=$(taskset -c "$CPUS" timeout 300 podman run --rm --name "$CHK" --memory 32g --entrypoint bash "$IMG" -c 'cd /app/aiter-test
G="git -c safe.directory=*"
d=$($G describe --tags --always --dirty); c=$($G -C 3rdparty/composable_kernel rev-parse HEAD)
f=$(python3 -c "import os, aiter; print(os.path.realpath(aiter.__file__))" 2> /dev/null | tail -1)
t=$(python3 -c "import torch; print(torch.__version__)" 2> /dev/null | tail -1)
p=$(python3 -c "import threadpoolctl; print(threadpoolctl.__version__)" 2> /dev/null | tail -1)
echo "describe=$d composable_kernel=${c:0:12} aiter_file=$f torch=$t threadpoolctl=${p:-none}"
[ "$d" = v0.1.30-101-gc2f06e016 ] && [ "${c:0:10}" = f93c029e09 ] && [[ $f == /app/aiter-test/* ]]' 2>&1); rc=$?
line=$(echo "$out" | tail -1)
[ $rc = 0 ] || { log "$IMG id $id is not aiter c2f06e016 (clean, loaded from /app/aiter-test) / composable_kernel f93c029e09: $line"; exit 1; }
echo "image $IMG id $id ok: base $BASE ${bd:0:19}, $line"
