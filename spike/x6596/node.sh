#!/bin/bash
# SPDX-License-Identifier: MIT
# node.sh setup STAGE CPUS
# node.sh round PLAN CPUS SIBS OURS NUMA STOPAT [PREV]
#   jgong5/ATOM#6596 on an AAC node under its lease, from a node-local copy of spike/x6596 (launch.sh puts one there;
#   never run it from a file that may change while it runs). Log W/node.log; state files in W/ctl. launch.sh forwards
#   no environment, so IMG, CTR_MEM, MINMEM_GB, RUN_MIN and WATCH keep their defaults there. On any exit, a signal
#   included, this mode's own containers are removed by name and its sockmon is killed.
#
# setup, pinned to CPUS (one socket and its NUMA node, refused otherwise), each step skipped when done:
#   - podman starts and removes one small container; the image IMG is pulled when missing;
#   - shared inputs, each only when missing, under the node's setup lock: #4921's inputs B/in (B/in/venv-sim is
#     aiperf 0.12.0 and never touched), the aiperf 0.16 venv B/in16 (the batch S vs T0's), #6597's token store
#     B/tok6597 (its file count and path+size digest checked), #4922's kit K (~/spk_xfer/4922.tar.zst);
#   - the tree W/tree from STAGE (stage.sh: the pinned integration tip, this branch's spike/ laid over it untracked);
#     a tree of another commit or spike head refuses;
#   - IN = W/in: #4922's 8P16D sources (a link) and a copy of its token store; in an untimed container,
#     `prep.sh x` re-keys its laws to the tree's ATOM digest and `prep.sh mesh` builds atomesh at the tree;
#   - keys: each of the four settings started until its run file is written, then stopped (W/keys/<setting>);
#     judge.py keys checks them;
#   - smoke: the default with DURATION=120 (W/smoke/x_def_s0), measured and checked like a timed run; not data.
# round, PLAN's lines "SETTING NAME" in order on CPUS (16 primaries of one socket; SIBS, their siblings, idle; OURS,
#   cores of the same socket for the samplers), memory bound to NUMA, after these checks: not gpu-43; CPUS, SIBS and
#   OURS on one socket and NUMA; MemAvailable at least MINMEM_GB; setup done at this tree, its ATOM commit the one
#   these scripts were staged with (V/commit); a tree staged at another spike head only when each in-tree file of
#   the spike overlay has the md5 these scripts' stage recorded (V/intree.md5, stage.sh); PREV, when given, a default
#   run that counts; vendor/stallcheck.py
#   (20 s, every CPU stalled together refuses); vendor/preflight.sh (other users' running container processes, and
#   over 2 busy cores outside this socket's lane and OURS, refuse; this uid's containers are logged: #6597's run on
#   the other socket). Then, per run:
#   - a run that counts already (judge.py counts) is skipped; any other files of an earlier attempt are moved aside
#     as NAME.fail<k> first;
#   - unless WATCH=0, it waits at the run's start for watch.sh's word (W/ctl/go naming it, or W/ctl/stop: the lane
#     ends, rc 10); none in 15 min ends it too (rc 11);
#   - a run is started only when RUN_MIN (85) minutes fit before STOPAT (epoch s), else the lane ends (rc 12); run.sh
#     is killed at STOPAT less 10 min, 150 min at most, so its container is gone before the lease ends;
#   - a fresh container xingjche_6596_run (memory limit CTR_MEM), vendor/sockmon.py beside it on OURS, run.sh in it
#     pinned to CPUS, then measure.py result (window, loads, hashes, keys, the socket's foreign load and clock);
#     result.json gains the host, the spike head, and the tree's commit and spike head;
#   - rc not 0 (not measured then), or run-file keys not the setting's (judge.py check): moved to NAME.fail<k>, the
#     lane stops (rc 20);
#   - void (judge.py void: VOID_CORES on the set, or on the socket less OURS, or no socket reading over the window):
#     moved to NAME.void<k>, run again, at most twice;
#   - checks.json: vendor/causality.py over the run's own records, vendor/steptable.py against the round's
#     default (the default's against PREV, round 1's default: a run name under W/runs, or a path); causality
#     failing: moved to NAME.fail<k>, the lane stops (rc 21);
#   - its small files to ~/agent_team/x6596/results/NAME on AAC home (a void or failed run's under its new name).
set -u
MODE=${1:?setup or round}
shift
V=$(cd "$(dirname "$0")" && pwd)
N=/media/NVME/var/tmp/$USER/spk S=/tmp/xingjche_spk
[ -e $S ] || ln -s $N $S
K=$S/4922 B=$S/4921 W=$S/4922/x6596
T=$W/tree/ATOM IN=$W/in RUNS=$W/runs C=$W/ctl RES=$HOME/agent_team/x6596/results
IMG=${IMG:-docker.io/rocm/atom-dev:nightly_202612201550} CTR_MEM=${CTR_MEM:-300g} MINMEM_GB=${MINMEM_GB:-400}
HP=$B/in16/venv-sim/bin/python
mkdir -p $W $C $RUNS $RES $N/pins $N/cpuset
rm -f $C/$MODE.end $C/stop $C/go $C/boundary
echo $$ > $C/$MODE.pid
log() { echo "$(date -u +%FT%TZ) $MODE: $*" | tee -a $W/node.log >&2; }  # never on stdout: preflight's look reads it
CTRS= MON=  # this mode's own container names; its sockmon's pid
cleanup() {
  [ -n "$MON" ] && kill $MON 2> /dev/null
  MON=
  local c
  for c in $CTRS; do podman rm -f -t 10 $c > /dev/null 2>&1; done
}
stop() { cleanup; log "STOP rc $1: $2"; echo "rc=$1 $2" > $C/$MODE.end; exit "$1"; }
trap cleanup EXIT
trap 'stop 143 "signal"' TERM INT HUP
expand() {
  python3 -I -c 'import sys
o = []
for p in sys.argv[1].split(","):
    a, _, b = p.partition("-")
    o += range(int(a), int(b or a) + 1)
print(" ".join(map(str, o)))' "$1"
}
where() {  # CPUS...: "socket numa" when they share one socket and one NUMA node, else nothing
  local c s n out=
  for c in $(expand "$1"); do
    s=$(cat /sys/devices/system/cpu/cpu$c/topology/physical_package_id)
    n=$(ls -d /sys/devices/system/cpu/cpu$c/node* | sed 's/.*node//')
    [ -z "$out" ] && out="$s $n"
    [ "$out" = "$s $n" ] || return
  done
  echo "$out"
}
mem() { awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo; }
ctr() {  # NAME CPUS: a fresh container; measure.py's sampler reads CPUS as its cpuset
  podman rm -f "$1" > /dev/null 2>&1
  echo "$2" > $N/pins/$1
  mkdir -p $N/cpuset/$1 && echo "$2" > $N/cpuset/$1/cpuset.cpus
  IMG=$IMG CTR_MEM=$CTR_MEM taskset -c "$2" bash $V/vendor/ctr.sh "$1" 4922
}
gone() {
  podman rm -f -t 10 "$1" > /dev/null 2>&1
  ! podman container exists "$1"
}
checks() {  # RUN [DEFAULT]: RUN/checks.json: causality.py over RUN's records and logs, steptable.py against DEFAULT
  local r=$1 d=${2:-} k=$1.chk
  rm -rf "$k" && mkdir -p "$k" && ln -s "$r" "$k/sim" && ln -s "$r.logs" "$k/logs"
  python3 -I $V/vendor/causality.py "$k" > "$r.causality.txt" 2>&1
  local crc=$? st=null
  [ -n "$d" ] && [ "$d" != "$r" ] && st=$(python3 -I $V/vendor/steptable.py judge "$r/step_table.txt" "$d/step_table.txt")
  python3 -I -c 'import json, sys
c = json.load(open(sys.argv[1] + "/causality.json"))
json.dump({"causality": "OK" if sys.argv[2] == "0" else "FAIL", "causality_detail": c,
           "steptable_vs_default": json.loads(sys.argv[3] or "null")}, open(sys.argv[4] + "/checks.json", "w"), indent=1)' \
    "$k" "$crc" "$st" "$r"
  return $crc
}
small() {  # NAME: its small files to AAC home
  local r=$RUNS/$1 d=$RES/$1 last
  mkdir -p "$d"
  cp "$r"/{result.json,timing.json,checks.json,run_file.json} "$r.out" "$r.sockmon.jsonl" "$r.causality.txt" "$d"/ 2> /dev/null
  cp "$r.logs/load.json" "$r.logs/rc" "$d"/ 2> /dev/null
  cp "$r/artifacts/profile_export_aiperf.csv" "$d"/ 2> /dev/null
  last=$(ls -d "$r"/client-* 2> /dev/null | sort -t- -k2 -n | tail -1)
  [ -n "$last" ] && cp "$last/summary.json" "$d/client_summary.json"
  find "$r" -maxdepth 4 -name aiperf.log -exec cp {} "$d"/ \; -quit
}
aside() {  # NAME KIND: NAME's files moved to NAME.KIND<k> (k the first free), named in A; its small files copied
  local n=${1:?name} k=1 x
  while [ -e "$RUNS/$n.$2$k" ] || [ -e "$RUNS/$n.$2$k.out" ]; do k=$((k + 1)); done
  A=$n.$2$k
  for x in "" .logs .out .sockmon.jsonl .causality.txt; do [ -e "$RUNS/$n$x" ] && mv "$RUNS/$n$x" "$RUNS/$A$x"; done
  rm -rf "${RUNS:?}/$n.tok" "${RUNS:?}/$n.chk" "${RES:?}/$n"
  small "$A"
}

setup() {
  local STAGE=$1 CPUS=$2 sock numa s i ok
  taskset -cp "$CPUS" $$ > /dev/null || stop 2 "cannot pin to $CPUS"
  read -r sock numa < <(where "$CPUS")
  [ -n "${sock:-}" ] || stop 2 "CPUs $CPUS are not on one socket and NUMA node"
  [ "$(hostname -s)" != mi355-gpu-43 ] || stop 2 "nothing of this spike runs on gpu-43"
  log "host $(hostname -s), CPUs $CPUS: socket $sock, NUMA $numa; MemAvailable $(mem) GB; load $(cut -d' ' -f1-3 /proc/loadavg)"
  podman image exists $IMG || podman pull -q $IMG > /dev/null || stop 3 "no image $IMG"
  { podman run -d --name xingjche_6596_ptest --entrypoint sleep $IMG 300 > /dev/null && gone xingjche_6596_ptest; } ||
    stop 3 "podman cannot start and remove a container"
  log "podman: a container started and removed; image $IMG"
  (
    flock 9
    if [ ! -d $B/in ]; then
      rm -rf $N/.4921.part && mkdir -p $N/.4921.part $B && zstd -dq < ~/spk_xfer/4921.tar.zst | tar -S -C $N/.4921.part -xf - &&
        mv $N/.4921.part/in $B/in && rm -rf $N/.4921.part || exit 1
      log "B/in from ~/spk_xfer/4921.tar.zst"
    fi
    if [ ! -x $B/in16/venv-sim/bin/python ]; then
      rm -rf $B/in16 && mkdir -p $B/in16 && tar -C $B/in16 -xf ~/agent_team/s5758/venv-sim16.tar || exit 1
      log "B/in16 from ~/agent_team/s5758/venv-sim16.tar"
    fi
    if [ ! -d $B/tok6597/cc.token_ids ]; then
      rm -rf $B/tok6597.part && mkdir -p $B/tok6597.part && tar -x -C $B/tok6597.part -f ~/agent_team/s5758/tok5758_55.tar || exit 1
      read -r n d < <(python3 -I - $B/tok6597.part/cc.token_ids << 'PY'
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
      [ "$n" = 61243 ] && [ "$d" = c78cb389a6db73f75ca8e51dfed4a406287dee98a8a25217b66079940e98af93 ] || {
        log "B/tok6597: $n files, digest $d: not the expected store; left as tok6597.part"; exit 1; }
      mv $B/tok6597.part $B/tok6597 && log "B/tok6597 from ~/agent_team/s5758/tok5758_55.tar: $n files, digest checked"
    fi
    if [ ! -d $K/in/x/src/laws_c1 ] || [ ! -d $K/models/x/dsv41 ] || [ ! -s $K/in/traces.jsonl ]; then
      rm -rf $N/.4922.part && mkdir -p $N/.4922.part && zstd -dq < ~/spk_xfer/4922.tar.zst | tar -S -C $N/.4922.part -xf - || exit 1
      for x in $N/.4922.part/*; do  # what K lacks, at the top level; nothing already in K is replaced
        [ -e $K/${x##*/} ] && { log "K/${x##*/} exists, kept; the bundle's copy left in $N/.4922.part"; continue; }
        mv "$x" $K/
      done
      [ -d $K/in/x/src/laws_c1 ] && [ -d $K/models/x/dsv41 ] && [ -s $K/in/traces.jsonl ] || exit 1
      log "K's missing entries from ~/spk_xfer/4922.tar.zst"
    fi
  ) 9> $N/.setup.lock || stop 4 "shared inputs: see the log"
  log "inputs: B/in $(ls $B/in | wc -l) entries, B/in16 $($HP -c 'import aiperf; print(aiperf.__version__)' 2> /dev/null || echo '?'), B/tok6597 present, K's 8P16D inputs present"
  if [ -d $W/tree ]; then
    cmp -s $W/tree/commit $STAGE/commit && cmp -s $W/tree/spike_head $STAGE/spike_head ||
      stop 5 "W/tree holds $(cat $W/tree/commit) with spike $(cat $W/tree/spike_head), the stage $(cat $STAGE/commit) with $(cat $STAGE/spike_head)"
  else
    rm -rf $W/tree.part && mkdir -p $W/tree.part && tar -C $W/tree.part -xf $STAGE/tree.tar &&
      cp $STAGE/commit $STAGE/spike_head $W/tree.part/ && mv $W/tree.part $W/tree || stop 5 "tree unpack failed"
  fi
  [ "$(git -C $T rev-parse HEAD)" = "$(cat $W/tree/commit)" ] || stop 5 "tree HEAD is not the stage's commit"
  log "tree $(cat $W/tree/commit), spike $(cat $W/tree/spike_head); untracked: $(git -C $T status --porcelain | tr '\n' ' ')"
  mkdir -p $IN/x
  [ -e $IN/x/src ] || ln -s ../../../in/x/src $IN/x/src
  [ -d $IN/x/tok ] || cp -a $K/in/x/tok $IN/x/tok || stop 6 "token store copy failed"
  ctr xingjche_6596_setup "$CPUS" >> $W/node.log 2>&1 || stop 6 "setup container failed"
  ex() { taskset -c "$CPUS" podman exec -w $T -e IN=$IN -e PYTHONPATH=$T xingjche_6596_setup "$@"; }
  i=$(ex python3 -c 'import atom; print(atom.__file__)' 2>&1 | tail -1)
  [ "$i" = "$T/atom/__init__.py" ] || stop 6 "atom resolves to $i, not under $T"
  [ -s $IN/x/laws.env ] || ex nice -n 19 bash spike/clock_flags/prep.sh x > $W/prep_x.log 2>&1 || stop 6 "prep.sh x: $(tail -2 $W/prep_x.log)"
  [ -x $IN/atomesh ] || ex nice -n 19 bash spike/clock_flags/prep.sh mesh > $W/prep_mesh.log 2>&1 || stop 6 "prep.sh mesh: $(tail -3 $W/prep_mesh.log)"
  gone xingjche_6596_setup || stop 6 "setup container stays"
  log "laws $(cat $IN/x/laws.env); $(tail -1 $IN/x/rekey.log); router: $(tail -2 $W/prep_mesh.log | tr '\n' ' ')"
  for s in default no-local-grants no-select-serve decode-lead; do
    [ -s $W/keys/$s/run_file.json ] && continue
    rm -rf $W/keys/$s $W/keys/$s.logs $W/keys/$s.tok && mkdir -p $W/keys
    ctr xingjche_6596_keys "$CPUS" > /dev/null || stop 7 "keys container failed"
    taskset -c "$CPUS" podman exec -d -w $T -e IN=$IN -e HARNESS_PYTHON=$HP xingjche_6596_keys bash spike/clock_flags/run.sh x $s $W/keys/$s
    ok=
    for i in $(seq 1 180); do
      python3 -I -c 'import json, sys; json.load(open(sys.argv[1]))' $W/keys/$s/run_file.json 2> /dev/null && { ok=1; break; }
      sleep 5
    done
    gone xingjche_6596_keys || stop 7 "keys container stays"
    [ -n "$ok" ] || stop 7 "$s wrote no run file in 15 min: $(tail -3 $W/keys/$s.logs/server.log 2> /dev/null)"
  done
  python3 -I $V/judge.py keys $W/keys > $W/keys.txt 2>&1
  i=$?
  log "keys: $(tr '\n' ' ' < $W/keys.txt)"
  [ $i = 0 ] || stop 7 "a setting's run-file keys are not the expected ones"
  if [ ! -s $W/smoke/x_def_s0/result.json ]; then
    rm -rf $W/smoke && mkdir -p $W/smoke
    ctr xingjche_6596_smoke "$CPUS" > /dev/null || stop 8 "smoke container failed"
    taskset -c "$CPUS" python3 -I $V/vendor/sockmon.py $W/smoke/x_def_s0.sockmon.jsonl "$CPUS" "$CPUS" 2> /dev/null &
    MON=$!
    log "smoke x_def_s0 starts (default, DURATION=120; not data)"
    taskset -c "$CPUS" podman exec -w $T -e IN=$IN -e HARNESS_PYTHON=$HP -e DURATION=120 xingjche_6596_smoke \
      nice -n 0 timeout 90m bash spike/clock_flags/run.sh x default $W/smoke/x_def_s0 > $W/smoke/x_def_s0.out 2>&1
    i=$?
    kill $MON 2> /dev/null
    MON=
    taskset -c "$CPUS" podman exec -w $T xingjche_6596_smoke python3 spike/clock_flags/measure.py result $W/smoke/x_def_s0 \
      $W/smoke/x_def_s0.sockmon.jsonl >> $W/node.log 2>&1
    gone xingjche_6596_smoke || stop 8 "smoke container stays"
    [ $i = 0 ] || stop 8 "smoke rc $i: $(tail -3 $W/smoke/x_def_s0.out)"
  fi
  python3 -I $V/judge.py check $W/smoke/x_def_s0 default >> $W/node.log 2>&1 || stop 8 "smoke's keys are not the default's"
  checks $W/smoke/x_def_s0 || stop 8 "smoke's causality: $(head -8 $W/smoke/x_def_s0.causality.txt | tr '\n' ' ')"
  log "smoke: $(python3 -I -c 'import json, sys; r = json.load(open(sys.argv[1]))
print({k: r[k] for k in ("window_s", "warmup_s", "calls", "grants", "errors")}, r["socket"])' $W/smoke/x_def_s0/result.json);" \
    "causality $(sed -n 1p $W/smoke/x_def_s0.causality.txt)"
  echo "$(cat $W/tree/commit) $(cat $W/tree/spike_head) $(date -u +%FT%TZ)" > $C/setup.done
  stop 0 "setup done"
}

round() {
  local PLAN=$1 CPUS=$2 SIBS=$3 OURS=$4 NUMA=$5 STOPAT=$6 PREV=${7:-} sock numa x pf t0 dflt setting name try rc lim
  read -r sock numa < <(where "$CPUS,$SIBS,$OURS")
  [ -n "${sock:-}" ] && [ "$numa" = "$NUMA" ] || stop 2 "CPUs $CPUS,$SIBS,$OURS: not all on one socket and NUMA $NUMA"
  [ "$(hostname -s)" != mi355-gpu-43 ] || stop 2 "nothing of this spike runs on gpu-43"
  [ "$(mem)" -ge "$MINMEM_GB" ] || stop 2 "MemAvailable $(mem) GB, under $MINMEM_GB"
  [ "$(git -C $T rev-parse HEAD)" = "$(cat $V/commit 2> /dev/null)" ] ||
    stop 2 "W/tree is at $(git -C $T rev-parse HEAD), these scripts were staged with $(cat $V/commit 2> /dev/null)"
  [ "$(cut -d' ' -f1-2 $C/setup.done 2> /dev/null)" = "$(git -C $T rev-parse HEAD) $(cat $W/tree/spike_head)" ] ||
    stop 2 "no setup done at this tree"
  if [ "${V##*/}" != "$(cat $W/tree/spike_head)" ]; then
    x=$(cd $T && md5sum -c --quiet $V/intree.md5 2>&1) && [ -s $V/intree.md5 ] ||
      stop 2 "these scripts are spike ${V##*/}, W/tree spike $(cat $W/tree/spike_head); in-tree files differ: $(echo $x)"
    log "W/tree staged at spike $(cat $W/tree/spike_head); its in-tree files match spike ${V##*/}'s:" \
      "$(cut -c35- $V/intree.md5 | tr '\n' ' ')"
  fi
  if [ -n "$PREV" ]; then
    [[ $PREV == /* ]] || PREV=$RUNS/$PREV
    python3 -I $V/judge.py counts $PREV default >> $W/node.log 2>&1 && [ -s $PREV/step_table.txt ] ||
      stop 2 "PREV $PREV is not a default run that counts"
  fi
  log "plan $PLAN on $(hostname -s): CPUs $CPUS (siblings $SIBS idle), ours $OURS, socket $sock, NUMA $NUMA;" \
    "governor $(cat /sys/devices/system/cpu/cpu${CPUS%%[-,]*}/cpufreq/scaling_governor); tree $(cat $C/setup.done);" \
    "STOPAT $(date -u -d @$STOPAT +%FT%TZ); PREV ${PREV:-none}"
  taskset -c "$CPUS" python3 -I $V/vendor/stallcheck.py 20 $(expand "$CPUS") > $W/stall.txt 2>&1
  [ $? = 4 ] && stop 3 "every CPU stalled together: $(tail -1 $W/stall.txt)"
  # vendor/preflight.sh's one look: lane A is ours, lane B the other socket (#6597's), RUNSD names our containers
  A_CPUS=$CPUS A_SIBS=$SIBS OURS=$OURS RUNSD=6596 PF_OWN_RUNNING=log B_SIBS=
  B_CPUS=$(for x in $(ls -d /sys/devices/system/cpu/cpu[0-9]* | sed 's/.*cpu//'); do
    [ "$(cat /sys/devices/system/cpu/cpu$x/topology/physical_package_id)" = "$sock" ] || echo $x; done | paste -sd,)
  . $V/vendor/preflight.sh
  t0=$(date +%s)
  pf=$(preflight)
  while [ -n "$pf" ] && [ $(($(date +%s) - t0)) -lt 600 ]; do
    log "pre-flight not clear, waiting: $pf"
    sleep 30
    pf=$(preflight)
  done
  [ -z "$pf" ] || stop 3 "pre-flight refused for 10 min: $pf"
  dflt=$RUNS/$(awk '$1 == "default" {print $2}' $PLAN)
  while read -r -u 3 setting name; do
    [[ -z $setting || $setting == \#* ]] && continue
    [ -n "${name:-}" ] || stop 2 "PLAN: \"$setting\" names no run"
    if x=$(python3 -I $V/judge.py counts $RUNS/$name $setting 2>&1); then small $name; log "$x: skipped"; continue; fi
    if [ -e $RUNS/$name ] || [ -e $RUNS/$name.out ] || [ -e $RUNS/$name.logs ]; then
      aside $name fail
      log "an earlier attempt of $name does not count ($(echo "$x" | tail -1)): kept as $A"
    fi
    if [ "${WATCH:-1}" != 0 ]; then
      rm -f $C/go
      echo "$name $(date +%s)" > $C/boundary
      for x in $(seq 1 180); do [ -e $C/stop ] || grep -qx "$name" $C/go 2> /dev/null && break; sleep 5; done
      [ -e $C/stop ] && stop 10 "watch.sh: stop before $name ($(cat $C/stop))"
      grep -qx "$name" $C/go 2> /dev/null || stop 11 "no word from watch.sh in 15 min before $name"
    fi
    for try in 1 2 3; do
      [ $(($(date +%s) + ${RUN_MIN:-85} * 60)) -le "$STOPAT" ] || stop 12 "$name: ${RUN_MIN:-85} min do not fit before STOPAT"
      rm -rf "${RUNS:?}/$name" "${RUNS:?}/$name.logs" "${RUNS:?}/$name.tok" "${RUNS:?}/$name.chk"
      ctr xingjche_6596_run "$CPUS" >> $W/node.log 2>&1 || stop 20 "container failed before $name"
      taskset -c "$OURS" nice -n 10 python3 -I $V/vendor/sockmon.py $RUNS/$name.sockmon.jsonl "$CPUS" "$SIBS" "$OURS" 2> /dev/null &
      MON=$!
      echo "$name $(date +%s)" > $C/current
      lim=$((STOPAT - 600 - $(date +%s)))
      [ $lim -le 9000 ] || lim=9000
      log "start $name: $setting (try $try), killed after $((lim / 60)) min at most, MemAvailable $(mem) GB," \
        "load $(cut -d' ' -f1-3 /proc/loadavg)"
      taskset -c "$CPUS" numactl --membind="$NUMA" podman exec -w $T -e IN=$IN -e HARNESS_PYTHON=$HP xingjche_6596_run \
        nice -n 0 timeout -k 60 ${lim}s bash spike/clock_flags/run.sh x $setting $RUNS/$name > $RUNS/$name.out 2>&1
      rc=$?
      kill $MON 2> /dev/null
      MON=
      rm -f $C/current
      if [ $rc != 0 ]; then
        gone xingjche_6596_run || stop 20 "container xingjche_6596_run stays after $name"
        x=$(tail -2 $RUNS/$name.out | tr '\n' ' ')
        { [ $rc = 124 ] || [ $rc = 137 ]; } && x="killed at the cap; $x"
        aside $name fail
        stop 20 "$name rc $rc, kept as $A: $x"
      fi
      taskset -c "$OURS" podman exec -w $T xingjche_6596_run python3 spike/clock_flags/measure.py result $RUNS/$name \
        $RUNS/$name.sockmon.jsonl >> $W/node.log 2>&1
      gone xingjche_6596_run || stop 20 "container xingjche_6596_run stays after $name"
      python3 -I -c 'import json, sys
p, host, head, commit, tree_head = sys.argv[1:]
r = json.load(open(p))
r.update(host=host, spike_head=head, tree_commit=commit, tree_spike_head=tree_head)
json.dump(r, open(p, "w"), indent=1)' $RUNS/$name/result.json "$(hostname -s)" "${V##*/}" "$(cat $W/tree/commit)" \
        "$(cat $W/tree/spike_head)" 2>> $W/node.log ||
        { aside $name fail; stop 20 "$name: no result.json, kept as $A"; }
      python3 -I $V/judge.py check $RUNS/$name $setting >> $W/node.log 2>&1 ||
        { aside $name fail; stop 20 "$name: run-file keys, kept as $A"; }
      x=$(python3 -I $V/judge.py void $RUNS/$name 2>&1)
      rc=$?
      log "end $name: window $(python3 -I -c 'import json, sys; print(round(json.load(open(sys.argv[1]))["window_s"], 1))' $RUNS/$name/result.json) s; outside load $x"
      if [ $rc = 3 ]; then
        aside $name void
        log "void $name (try $try): kept as $A"
        continue
      fi
      [ $rc = 0 ] || { aside $name fail; stop 20 "$name: the void check failed, kept as $A"; }
      rm -rf "${RUNS:?}/$name.tok"
      x=$dflt
      [ $RUNS/$name = "$dflt" ] && x=$PREV
      taskset -c "$CPUS" nice -n 10 bash -c "$(declare -f checks); V=$V; checks $RUNS/$name $x" ||
        { aside $name fail; stop 21 "$name causality, kept as $A: $(head -8 $RUNS/$A.causality.txt | tr '\n' ' ')"; }
      small $name
      log "checks $name: $(head -1 $RUNS/$name.causality.txt); step table against the default: $(python3 -I -c 'import json, sys
print((json.load(open(sys.argv[1])).get("steptable_vs_default") or {}).get("pass"))' $RUNS/$name/checks.json)"
      break
    done
    [ -s $RUNS/$name/result.json ] || stop 22 "$name void three times"
  done 3< $PLAN
  stop 0 "plan $PLAN done"
}

case $MODE in
setup)
  CTRS="xingjche_6596_ptest xingjche_6596_setup xingjche_6596_keys xingjche_6596_smoke"
  setup "$@"
  ;;
round)
  CTRS=xingjche_6596_run
  round "$@"
  ;;
*) echo "node.sh: setup or round" >&2; exit 2 ;;
esac
