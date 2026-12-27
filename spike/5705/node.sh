#!/bin/bash
# node.sh STEP RUN [ARG...]: #5705's steps on its leased AAC node, run from the H tree trees.sh put there
# (onaac.sh NN bash ~/agent_team/trees/5705@<head>/H/ATOM/spike/5705/node.sh STEP RUN ...), each from a shell pinned
# to the lease's OS CPUs (R/cpus, written by stage). The arms: H, this head (the tip plus spike/5705/), and B, H with
# #5703's 9527c3c3b reverted. Run RUN has its own directory R=$NV/r5705/<head>.RUN and container xingjche_5705_RUN, so
# a second run never touches a first one's outputs. #5809's inputs on this node's NVMe are read, never written: in/
# (the record's data, the traces), hvenv/ (the client's Python), out/warm (the token store #5809's fill filled, out/
# holding the run whose laws_tip.env names the laws); its build/target is the router build's cache. A step exits non-zero when any part of it fails. Steps, in order:
#   stage CPUS     R made: both trees, the laws store #5809's laws_tip.env names (copied, its four tokens checked),
#                  CT started, each tree's `import atom` printed
#   router         atomesh built in H's atom/mesh, to R/atomesh (B differs from H in compass/ and tests/ only)
#   check          compass run --check at each arm (cell.sh with CHECK_ONLY)
#   pair RD A B    cells RD_H on CPUs A and RD_B on CPUs B at once, each on its own copy of the token store; mon.py
#                  logs the load per CCD; the comparison in R/RD.summary
#   clean          CT removed; R less the trees, laws and token stores copied to ~/agent_team/k768/out/5705/<head>.RUN
set -u
STEP=${1:?step} RUN=${2:?run}
SRC=$(cd "$(dirname "$0")/../.." && pwd) && HEAD=$(git -C "$SRC" rev-parse --short=10 HEAD) || exit 1
NV=/media/NVME/var/tmp/$USER/k768 CT=xingjche_5705_$RUN IMG=docker.io/rocm/atom-dev:nightly_202612151512
R=$NV/r5705/$HEAD.$RUN RC=/k768/r5705/$HEAD.$RUN WARM=$NV/out/warm LAWS=$HOME/agent_team/k768/out/c9c8c9dbf3
TOKENS="STEP_P=419b56cb0307 HOST_P=e3a2d2ef2948 STEP_D=145f62603aff HOST_D=f3cf1e4ce51f"
TRACES=/share_nfs/models/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl
D=/share_nfs/xingjche/c512opt B=/share_nfs/xingjche/x8p16d/b5/dsv41speed/bin M=/models/deepseek-ai/DeepSeek-V4.1-Flash-1017
X() { podman exec -w / -e GIT_OPTIONAL_LOCKS=0 "$CT" "$@"; }
cell() {  # TAG ARM CPUS TOKEN_IDS: one cell.sh in CT at ARM's tree, pinned to CPUS
  X env PYTHONPATH=$RC/$2/ATOM TREE=$RC/$2/ATOM MESH=$RC/atomesh LAWSF=$RC/laws_tip.env SOUT=$RC/cells TOKEN_IDS="$4" \
    HARNESS_PY=/k768/hvenv/bin/python CHECK_ONLY=${CHECK_ONLY:-0} bash -c \
    "mkdir -p $RC/cells/$1.logs && echo $3 > $RC/cells/$1.logs/slot && taskset -c $3 bash $RC/H/ATOM/spike/5705/cell.sh $1"
}
[ "$STEP" = stage ] || taskset -cp "$(cat $R/cpus)" $$ > /dev/null || exit 1
case $STEP in
stage)
  taskset -cp "${3:?cpus}" $$ > /dev/null || exit 1
  [ -e $R ] && { echo "stage: $R exists"; exit 1; }
  grep -qx "$TOKENS" $NV/out/laws_tip.env && [ -d $WARM ] && [ -d $NV/in/c512opt ] && [ -s $NV/in/traces.jsonl ] && [ -x $NV/hvenv/bin/python ] \
    || { echo "stage: #5809's inputs are not on this node"; exit 1; }
  mkdir -p $R/cells $NV/empty_kfd && echo "$3" > $R/cpus || exit 1
  for a in H B; do
    mkdir -p $R/$a && cp -a "$(dirname "$(dirname "$SRC")")/$a/ATOM" $R/$a/ATOM && git -C $R/$a/ATOM log --oneline -1 \
      && [ -z "$(git -C $R/$a/ATOM status --porcelain)" ] || { echo "stage: tree $a"; exit 1; }
  done
  [ "$(git -C $R/B/ATOM rev-parse HEAD~1)" = "$(git -C $R/H/ATOM rev-parse HEAD)" ] || { echo "stage: B is not H's child"; exit 1; }
  git -C $R/B/ATOM show --stat --format='B: %h %s' HEAD
  cp -a $LAWS/laws $R/laws && sed "s#^LAWS=.*#LAWS=$RC/laws#" $LAWS/laws_tip.env > $R/laws_tip.env \
    && grep -qx "$TOKENS" $R/laws_tip.env || { echo "stage: laws_tip.env names other laws"; exit 1; }
  podman image exists $IMG || nice -n 19 podman pull -q $IMG || exit 1
  podman run -d --name $CT --pids-limit -1 --ulimit nofile=1048576:1048576 --shm-size 64g \
    --tmpfs /root/.cache:exec,size=50g --tmpfs /tmp:exec,size=100g -v $NV/empty_kfd:/sys/class/kfd:ro \
    -v $HOME/aacspk/reaper.py:/reaper.py:ro -v $NV:/k768 -v $NV/in/c512opt:$D:ro -v $NV/in/traces.jsonl:$TRACES:ro \
    -v $HOME/models/DeepSeek-V4.1-Flash:$M:ro -v $HOME/agent_team/k768/dsv41speed/bin:$B:ro \
    --entrypoint python3 $IMG -u /reaper.py > /dev/null || exit 1
  X bash -c "git config --global --add safe.directory '*' && nproc && cd / && for a in H B; do
    PYTHONPATH=$RC/\$a/ATOM python3 -c 'import atom; print(atom.__file__)' || exit 1; done" ;;
router)
  X bash -c "set -o pipefail; cd $RC/H/ATOM/atom/mesh && { [ -f Cargo.lock ] || cp /app/ATOM/atom/mesh/Cargo.lock .; } || exit 1
    b() { CARGO_TARGET_DIR=/k768/build/target nice -n 19 /root/.cargo/bin/cargo build --release \$1 -j 32 --bin atomesh 2>&1 | tail -3; }
    b --offline || b '' || exit 1
    cp /k768/build/target/release/atomesh $RC/atomesh && $RC/atomesh --version-verbose | grep -i git" ;;
check)
  for a in H B; do CHECK_ONLY=1 cell check_$a $a "$(cat $R/cpus)" "" || exit 1; done ;;
pair)
  RD=${3:?round} A=${4:?cpus} BB=${5:?cpus}
  for a in H B; do [ ! -e $R/warm_${RD}_$a ] && cp -a $WARM $R/warm_${RD}_$a || exit 1; done
  nohup nice -n 19 python3 $SRC/spike/5705/mon.py $R/mon_$RD.jsonl 10 "$A=$A" "$BB=$BB" > /dev/null 2>&1 &
  MP=$!
  cell ${RD}_H H "$A" $RC/warm_${RD}_H > $R/${RD}_H.out 2>&1 & XH=$!
  cell ${RD}_B B "$BB" $RC/warm_${RD}_B > $R/${RD}_B.out 2>&1 & XB=$!
  wait $XH; rh=$?; wait $XB; rb=$?; kill $MP
  X bash -c "cd $RC/cells && for c in ${RD}_H ${RD}_B; do python3 $B/sumD.py $RC/mon_$RD.jsonl \$c; echo '-- clock errors / tracebacks'
      grep -lE 'BackdatedEvent|Straggler|ClockAbort|ServeError|UnansweredRequests|malformed compass|Traceback' \$c/*.log \$c/*/server.log \$c.logs/*.log 2>/dev/null || echo none; done
    echo '== client records'; python3 $B/cmp_dl.py ${RD}_H ${RD}_B; python3 $B/recdiff.py ${RD}_H ${RD}_B | head -20
    echo '== grants'; python3 $B/grants.py ${RD}_H ${RD}_B
    echo '== step tables'; sha256sum ${RD}_H/step_table.txt ${RD}_B/step_table.txt; cmp ${RD}_H/step_table.txt ${RD}_B/step_table.txt
    echo '== LP files'; python3 $RC/H/ATOM/spike/5705/lpcmp.py ${RD}_H ${RD}_B" > $R/$RD.summary 2>&1
  echo "${RD}_H rc=$rh"; echo "${RD}_B rc=$rb"; cat $R/$RD.summary
  [ $rh = 0 ] && [ $rb = 0 ] ;;
clean)
  K=$HOME/agent_team/k768/out/5705/$HEAD.$RUN
  [ -e $K ] && { echo "clean: $K exists"; exit 1; }
  podman rm -f $CT > /dev/null; mkdir -p $K || exit 1
  tar -C $R --exclude='./warm*' --exclude='./cells/*/token_ids' --exclude=./H --exclude=./B --exclude=./laws -cf - . \
    | tar -C $K -xf - && du -sh $K ;;
*) echo "node.sh: no step $STEP"; exit 2 ;;
esac
