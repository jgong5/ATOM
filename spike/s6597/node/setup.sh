#!/bin/bash
# setup.sh "N..." CPUS: on an AAC node under the step's lease, pinned to CPUS, the node trees N of jgong5/ATOM#6597
# under #4921's node layout B (= /tmp/xingjche_spk/4921 in the containers, a link to the node's NVMe), each step
# skipping what exists; after the batch S vs T0's bst_setup.sh, cut to one cell. Runs from the node-local copy of the
# scripts under B (drive.sh's), so the setup container sees laws.sh.
#   - #4921's inputs B/in (else ~/spk_xfer/4921.tar.zst, under the node's setup lock that bst_setup.sh takes too);
#     its venv-sim must hold aiperf AIPERF (rules.py), the client every #6597 run uses;
#   - the token-ids store B/STORE (default tok6597), when any tree has one (tree.env HAS_TOKSTORE): extracted from
#     STORE_TAR into its own dir (never over tok5758 or tok55), checked by STORE_N files and STORE_DIGEST (the sha256
#     of the sorted "<path>\t<size>\n" lines, as the batch S vs T0 checks tok55);
#   - the image IMG (default the 12-20 nightly, #5824's and the batch's);
#   - B/tree/N from ~/agent_team/s6597/stage/st_N (tree.tar, tree.env, commit, spike_head); a tree of another commit,
#     or whose in-container files differ from these scripts' (node/treekey.sh), is set aside; one staged at another
#     spike head with the same in-container files is kept;
#   - B/in_N: links to B/in's entries but laws/ and the K2 package, and the second landing's package
#     ~/agent_team/s6597/hppkg copied as hppkg (checked by its MANIFEST.sha256 when it has one);
#   - the laws: laws.sh in an untimed container xingjche_6597_setup_N a tree, or ~/agent_team/s6597/prep/N.tgz when it
#     names the same commit and package (hppkg.env's HP_MANIFEST_SHA256); an in_N holding another
#     package's copy and laws has them set aside first;
#   - the router: one a mesh (tree.env MESH), from ~/agent_team/s6597/prep or ~/agent_team/bst/prep, else built
#     (cargo, offline first) and saved to ~/agent_team/s6597/prep; copied to every tree with that mesh.
# Prints a line a step; exit 0 only when every tree has its router and, once the package is there, its laws and digest.
# Without the package (~/agent_team/s6597/hppkg) the trees and routers are laid out and the laws wait.
set -u
TREES=$1 CPUS=$2
U=/media/NVME/var/tmp/$USER/spk B=/media/NVME/var/tmp/$USER/spk/4921 S=/tmp/xingjche_spk
H=$HOME/agent_team/s6597 ST=$HOME/agent_team/s6597/stage PREP=$HOME/agent_team/s6597/prep
V=$(cd "$(dirname "$0")" && pwd)
case $V in "$B"/*) VC=$S/4921/${V#"$B"/} ;; *) echo "setup.sh runs from a copy under $B"; exit 1 ;; esac
. "$V/treekey.sh"
IMG=${IMG:-localhost/xingjche_6597:aiter_c2f06e016} AIPERF=$(python3 -B -I -c 'import sys; sys.path.insert(0, sys.argv[1]); import rules; print(rules.AIPERF)' "$V/..")
log() { echo "$(date -u +%FT%TZ) setup: $*"; }
pin() { taskset -c "$CPUS" "$@"; }
mkdir -p "$U" "$PREP"
exec 8> "$U/.bst_setup.lock"
flock -w 4800 8 || { log "another setup held the node's lock for 80 min"; exit 1; }
[ -z "${SETUP_MARK:-}" ] || touch "$SETUP_MARK"  # ident.sh's setup.running: written once this call holds the node's lock
[ -e $S ] || ln -s "$U" $S
if [ ! -d $B/in ]; then
  [ -e $B ] && { log "$B exists without in/: not unpacking over it"; exit 1; }
  ( flock 9; [ -d $B ] || { rm -rf "$U/.4921.part"; mkdir -p "$U/.4921.part" &&
      pin zstd -dq < ~/spk_xfer/4921.tar.zst | pin tar -S -C "$U/.4921.part" -xf - && mv "$U/.4921.part" $B; } ) 9> "$U/.setup.lock"
  [ -d $B/in ] || { log "no #4921 inputs after unpacking ~/spk_xfer/4921.tar.zst"; exit 1; }
  log "#4921's inputs unpacked from ~/spk_xfer/4921.tar.zst"
fi
v=$(ls -d $B/in/venv-sim/lib/python3*/site-packages/aiperf-*.dist-info 2> /dev/null | sed -n 's/.*\/aiperf-\(.*\)\.dist-info$/\1/p' | head -1)
[ "$v" = "$AIPERF" ] || { log "B/in/venv-sim holds aiperf '${v:-none}', not $AIPERF: refused"; exit 1; }
log "client venv B/in/venv-sim: aiperf $v"
for N in $TREES; do
  [ -s "$ST/st_$N/tree.tar" ] && [ -s "$ST/st_$N/tree.env" ] || { log "no stage $ST/st_$N"; exit 1; }
done
need_store=0; for N in $TREES; do grep -qx 'HAS_TOKSTORE=1' "$ST/st_$N/tree.env" && need_store=1; done
ST0=${STORE:-tok6597}
if [ $need_store = 1 ]; then
  case $ST0 in tok5758|tok55) log "STORE=$ST0: refused (never extract over tok5758 or tok55)"; exit 1 ;; esac
  if [ ! -d $B/$ST0/cc.token_ids ]; then
    if [ -n "${STORE_TAR_MD5:-}" ]; then  # a pack's TAR_MD5 (store_pack.sh's NAME.txt): the tar checked before it is opened
      m=$(pin md5sum < "${STORE_TAR:?STORE_TAR}" | cut -c1-32)
      [ "$m" = "$STORE_TAR_MD5" ] || { log "store $ST0: $STORE_TAR has md5 $m, not $STORE_TAR_MD5: refused"; exit 1; }
    fi
    rm -rf $B/$ST0.part && mkdir -p $B/$ST0.part && pin tar -x -C $B/$ST0.part -f "${STORE_TAR:?STORE_TAR}" && mv $B/$ST0.part $B/$ST0 ||
      { log "store $ST0: extracting $STORE_TAR failed"; exit 1; }
    log "store $ST0 extracted from $STORE_TAR"
  fi
  read -r SN SD < <(pin python3 -B -I - $B/$ST0/cc.token_ids <<'PY'
import hashlib, os, sys
root, rows = sys.argv[1], []
for d, _, fs in os.walk(root):
    for f in fs:
        p = os.path.join(d, f)
        if os.path.isfile(p) and not os.path.islink(p):
            rows.append(f"{os.path.relpath(p, root)}\t{os.path.getsize(p)}\n")
rows.sort()
print(len(rows), hashlib.sha256("".join(rows).encode()).hexdigest())
PY
)
  log "store $ST0: $SN files, path+size digest $SD"
  [ -z "${STORE_N:-}" ] || [ "$SN" = "$STORE_N" ] || { log "store $ST0: $SN files, expected $STORE_N: refused"; exit 1; }
  [ -z "${STORE_DIGEST:-}" ] || [ "$SD" = "$STORE_DIGEST" ] || { log "store $ST0: digest $SD, expected $STORE_DIGEST: refused"; exit 1; }
fi
timeout 60 podman image exists "$IMG"; r=$?  # 0 present, 1 absent; anything else (124: no answer in 60 s) stops here
[ $r -le 1 ] || { log "podman image exists $IMG gave no answer (rc $r): nothing pulled"; exit 1; }
[ $r = 0 ] || pin podman pull -q "$IMG" > /dev/null || { log "no image $IMG"; exit 1; }
log "image $IMG, id $(timeout 60 podman image inspect -f '{{.Id}}' "$IMG" 2> /dev/null | cut -c1-12)"
HPPKG=0 HM=none; [ -d "$H/hppkg/cmds" ] && HPPKG=1 HM=$( (HP_MANIFEST_SHA256=unknown; . "$H/hppkg.env" 2> /dev/null; echo "$HP_MANIFEST_SHA256") )
[ $HPPKG = 1 ] || log "no second-landing package $H/hppkg yet (the PR's input list): trees and routers only, no laws"
if [ $HPPKG = 1 ] && [ -s "$H/hppkg/MANIFEST.sha256" ]; then
  (cd "$H/hppkg" && pin sha256sum --quiet -c MANIFEST.sha256) || { log "$H/hppkg fails its MANIFEST.sha256"; exit 1; }
fi
for N in $TREES; do
  if [ -d $B/tree/$N ] && ! { cmp -s $B/tree/$N/commit "$ST/st_$N/commit" && [ -z "$(tree_diff $B/tree/$N "$V/..")" ]; }; then
    x=$(date -u +%Y%m%dT%H%M%S); mv $B/tree/$N $B/tree/$N.old$x; [ -e $B/in_$N ] && mv $B/in_$N $B/in_$N.old$x
    log "tree $N was of another commit or spike head: set aside as $N.old$x"
  fi
  if [ ! -d $B/tree/$N ]; then
    rm -rf $B/tree/$N.part && mkdir -p $B/tree/$N.part && pin tar -C $B/tree/$N.part -xf "$ST/st_$N/tree.tar" &&
      cp "$ST/st_$N/"{spike_head,commit,tree.env} $B/tree/$N.part/ && mv $B/tree/$N.part $B/tree/$N || { log "tree $N: unpack failed"; exit 1; }
  fi
  [ "$(git -C $B/tree/$N/ATOM rev-parse HEAD)" = "$(cat "$ST/st_$N/commit")" ] || { log "tree $N: HEAD is not the stage's commit"; exit 1; }
  if [ ! -d $B/in_$N ]; then
    mkdir -p $B/in_$N.part/laws
    for x in $B/in/*; do case ${x##*/} in laws|k2pkg|hppkg) ;; *) ln -s $S/4921/in/${x##*/} $B/in_$N.part/ ;; esac; done
    mv $B/in_$N.part $B/in_$N || { log "in_$N: layout failed"; exit 1; }
  fi
  have=$( (HP_MANIFEST_SHA256=none; [ ! -s $B/in_$N/hppkg.env ] || . $B/in_$N/hppkg.env; echo "$HP_MANIFEST_SHA256") )
  if [ $HPPKG = 1 ] && [ -d $B/in_$N/hppkg ] && [ "$have" != "$HM" ]; then  # another package's copy and laws: set aside
    x=$(date -u +%Y%m%dT%H%M%S)
    for y in hppkg hppkg.env laws; do [ -e $B/in_$N/$y ] && mv $B/in_$N/$y $B/in_$N/$y.old$x; done; mkdir -p $B/in_$N/laws
    log "in_$N held package $have, not $HM: its copy and laws set aside (.old$x)"
  fi
  if [ $HPPKG = 1 ] && [ ! -d $B/in_$N/hppkg ]; then
    cp -a "$H/hppkg" $B/in_$N/hppkg.part && mv $B/in_$N/hppkg.part $B/in_$N/hppkg || { log "in_$N: hppkg copy failed"; exit 1; }
    [ ! -s "$H/hppkg.env" ] || cp "$H/hppkg.env" $B/in_$N/hppkg.env
    (HP_MANIFEST=MANIFEST.sha256; [ ! -s $B/in_$N/hppkg.env ] || . $B/in_$N/hppkg.env; cd $B/in_$N/hppkg && sha256sum --quiet -c "$HP_MANIFEST") ||
      { log "in_$N/hppkg fails its manifest"; exit 1; }
  fi
  p=$PREP/$N.tgz
  if [ ! -e $B/in_$N/laws/HP.done ] && [ -s "$p" ] && [ "$(tar -xOzf "$p" ./prep.txt 2> /dev/null)" = "$(cat "$ST/st_$N/commit"; echo "$HM")" ]; then
    tar -C $B/in_$N -xzf "$p" && log "laws of $N from $p"
  fi
done
pids=()
for N in $TREES; do
  [ $HPPKG = 1 ] || break
  [ -e $B/in_$N/laws/HP.done ] && continue
  ( c=xingjche_6597_setup_${SETUP_TAG:+${SETUP_TAG}_}$N  # SETUP_TAG (ident.sh's I<job>, drive.sh's T<job>): the caller's own
    IMG=$IMG pin bash "$V/ctr.sh" $c 4921 8>&- > /dev/null 2>&1 || { log "laws $N: container failed"; exit 1; }
    pin podman exec -w / -e T=$S/4921/tree/$N/ATOM -e IN=$S/4921/in_$N $c bash $VC/laws.sh > $B/in_$N/laws.out 2>&1; rc=$?
    podman rm -f -t 10 $c > /dev/null 2>&1
    [ $rc = 0 ] && touch $B/in_$N/laws/HP.done
    log "laws $N rc=$rc: $(tail -1 $B/in_$N/laws.out)"; exit $rc ) &
  pids+=($!)
done
for N in $TREES; do
  M=$(sed -n 's/^MESH=//p' $B/tree/$N/tree.env); R=$B/build/atomesh_mesh$M
  if [ ! -x $R ]; then
    mkdir -p $B/build
    if [ -x "$PREP/atomesh_mesh$M" ] || [ -x "$HOME/agent_team/bst/prep/atomesh_mesh$M" ]; then
      f=$PREP/atomesh_mesh$M; [ -x "$f" ] || f=$HOME/agent_team/bst/prep/atomesh_mesh$M
      cp "$f" $R.tmp && mv $R.tmp $R && log "router from $f"
    else
      ( c=xingjche_6597_setup_${SETUP_TAG:+${SETUP_TAG}_}mesh
        IMG=$IMG pin bash "$V/ctr.sh" $c 4921 8>&- > /dev/null 2>&1 || exit 1
        for net in --offline ""; do
          pin podman exec -w / -e T=$S/4921/tree/$N/ATOM -e O=$S/4921/build -e R=atomesh_mesh$M -e NET="$net" $c bash -c 'set -euo pipefail
            rm -rf /tmp/src_hp; cp -a $T /tmp/src_hp; cd /tmp/src_hp/atom/mesh; [ -f Cargo.lock ] || cp /app/ATOM/atom/mesh/Cargo.lock .
            CARGO_TARGET_DIR=/tmp/mesh_target nice -n 19 /root/.cargo/bin/cargo build --release $NET -j 16 --bin atomesh 2>&1 | tail -15
            cp /tmp/mesh_target/release/atomesh $O/$R.tmp && mv $O/$R.tmp $O/$R' > $R.build.log 2>&1 && break
        done
        podman rm -f -t 10 $c > /dev/null 2>&1
        [ -x $R ] ) || { log "router build failed: $R.build.log"; exit 1; }
      cp $R "$PREP/atomesh_mesh$M.tmp" && mv "$PREP/atomesh_mesh$M.tmp" "$PREP/atomesh_mesh$M"
      log "router built from $N's atom/mesh (git tree $M), saved as $PREP/atomesh_mesh$M"
    fi
  fi
  [ "$(git -C $B/tree/$N/ATOM rev-parse HEAD:atom/mesh | cut -c1-12)" = "$M" ] || { log "tree $N's atom/mesh is not $M"; exit 1; }
  cp $R $B/build/atomesh_$N
done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
for N in $TREES; do
  ok=1; [ $HPPKG = 0 ] || [ -e $B/in_$N/laws/HP.done ] || ok=0; { [ $HPPKG = 0 ] || [ -s $B/in_$N/atom_digest.txt ]; } || ok=0; [ -x $B/build/atomesh_$N ] || ok=0
  [ $ok = 1 ] || fail=1
  log "tree $N: $(git -C $B/tree/$N/ATOM rev-parse --short=10 HEAD), digest $(cut -c1-12 $B/in_$N/atom_digest.txt 2> /dev/null), HP tokens $(cat $B/in_$N/laws/HP.tokens 2> /dev/null), ok=$ok"
  if [ $ok = 1 ] && [ $B/in_$N/laws.out -nt "$PREP/$N.tgz" ]; then
    { cat "$ST/st_$N/commit"; echo "$HM"; } > $B/in_$N/prep.txt
    tar -C $B/in_$N -czf "$PREP/$N.tgz.tmp" ./prep.txt ./laws ./atom_digest.txt && mv "$PREP/$N.tgz.tmp" "$PREP/$N.tgz" && log "laws of $N saved as $PREP/$N.tgz"
  fi
done
exit $fail
