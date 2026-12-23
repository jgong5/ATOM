#!/bin/bash
# setup.sh STAGE: on an AAC node under our lease, pinned to its CPUs, what lane.sh runs, under #4921's layout on the
# node's NVMe (B=/tmp/xingjche_spk/4921, a link to it): stage.sh's STAGE/tree.tar as B/tree/s5463 (the measured commit
# with #4921's spike/ and this spike's laid over it, untracked); B/in_s5463, links to #4921's B/in but laws/, plus
# STAGE/m31pd; in the untimed container xingjche_5463_setup, the law sets re-keyed (spike/send_floor/laws.sh) and the
# router built from the tree as B/build/atomesh_s5463. Each step skips what exists. Log B/setup5463.log.
set -u
STAGE=${1:?stage dir}
B=/media/NVME/var/tmp/$USER/spk/4921 S=/tmp/xingjche_spk N=s5463 CTR=xingjche_5463_setup
IMG=${IMG:-docker.io/rocm/atom-dev:nightly_202612201550}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $B/setup5463.log; }
[ -e $S ] || ln -s /media/NVME/var/tmp/$USER/spk $S
podman image exists $IMG || podman pull -q $IMG > /dev/null || { log "no image $IMG"; exit 1; }
if [ ! -d $B/tree/$N ]; then
  rm -rf $B/tree/$N.part && mkdir -p $B/tree/$N.part && tar -C $B/tree/$N.part -xf $STAGE/tree.tar && mv $B/tree/$N.part $B/tree/$N
  log "tree $N: $(git -C $B/tree/$N/ATOM rev-parse HEAD), status: $(git -C $B/tree/$N/ATOM status --porcelain | tr '\n' ' ')"
fi
if [ ! -d $B/in_$N ]; then
  mkdir -p $B/in_$N/laws
  for x in $B/in/*; do [ "$(basename $x)" = laws ] || ln -s $S/4921/in/$(basename $x) $B/in_$N/; done
  cp -a $STAGE/m31pd $B/in_$N/m31pd && log "in_$N linked, m31pd copied"
fi
IMG=$IMG bash $HOME/aacspk/ctr.sh $CTR 4921 >> $B/setup5463.log 2>&1 || { log "container failed"; exit 1; }
T=$S/4921/tree/$N/ATOM
if [ ! -s $B/in_$N/laws/M31PD.env ]; then
  podman exec -w / -e IN=$S/4921/in_$N $CTR bash $T/spike/send_floor/laws.sh > $B/in_$N/laws/laws.out 2>&1
  log "laws rc=$?: $(grep -h -E '^(STORE|tree)' $B/in_$N/laws/laws.out | tr '\n' ' ' | cut -c1-900)"
fi
build() {  # the router from a copy of the tree (the clone stays clean), offline first, as #4921's build_mesh_node.sh
  podman exec -w / -e T=$T -e O=$S/4921/build -e N=$N -e NET="$1" $CTR bash -c 'set -euo pipefail
    rm -rf /tmp/src_$N; cp -a $T /tmp/src_$N; cd /tmp/src_$N/atom/mesh; [ -f Cargo.lock ] || cp /app/ATOM/atom/mesh/Cargo.lock .
    CARGO_TARGET_DIR=/tmp/mesh_target nice -n 19 /root/.cargo/bin/cargo build --release $NET -j 16 --bin atomesh 2>&1 | tail -15
    cp /tmp/mesh_target/release/atomesh $O/atomesh_$N.tmp && mv $O/atomesh_$N.tmp $O/atomesh_$N
    $O/atomesh_$N --version-verbose | tee $O/atomesh_${N}_version.txt'
}
if [ ! -x $B/build/atomesh_$N ]; then
  mkdir -p $B/build
  build --offline > $B/build/atomesh_$N.build.log 2>&1 || build "" > $B/build/atomesh_$N.build2.log 2>&1
  log "atomesh $N rc=$?: $(tr '\n' ' ' < $B/build/atomesh_${N}_version.txt 2>&1 | cut -c1-300)"
fi
podman stop -t 10 $CTR > /dev/null 2>&1; podman rm -f $CTR > /dev/null 2>&1
log "setup done"
