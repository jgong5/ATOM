#!/bin/bash
# settle44.sh SUFFIX: on g27, after gpu-44's timing (jgong5/ATOM#6597's re-time and #6596's on socket 1): settles the
# re-time's per-point check against the old snapshot from the runs' files (node/retime_cmp.py --rows: the step tables,
# several GB, hashed again with line 1's law-store tree name written TREE). SUFFIX: spd1 (the speed-up head), spdw,
# spdx or spdy. Environment: VER and VER_MD5 (AAC ~/agent_team/s6597/VER and its MD5SUMS md5), both required. The
# fallback of the re-time's own settle before its release (watch.sh SETTLE, retime_cmp.py --own).
#   1. a look first, nothing asked while gpu-44 has any xingjche_6597_* or xingjche_6596_* container, a #6597 driver or
#      lane, #6596's round driver (x6596/bin/<head>/node.sh: alive between its runs, while xingjche_6596_run is gone
#      for a minute or two), or no answer;
#   2. one request, no retry loop: one card of gpu-44 (--node 44 --strict, CPU only), 90 min, waiting at most 60; an
#      acquire whose answer is lost (an ssh drop, or this script stopped while it waits) has its waiter on the login
#      node stopped by pid (args checked), then agp mine is read for up to 6.5 min (a request is dropped 5 min after
#      its waiter's last poll) and any grant of this request, found by its tag [settle44-SUFFIX-<time>], released;
#   3. retime_cmp.py --rows pinned to the lease's CPUs and their siblings (lease_cpus.py), ionice idle class, nice 10;
#      it refuses on its own, at its start and before each point's rows, while a #6597 lane or driver, #6596's round
#      driver or a #6596 container is up, or podman or pgrep does not answer;
#   4. the lease released by id once gpu-44 shows no retime_cmp.py --rows of this uid (one left is stopped first; this
#      step starts no container). On any exit after the grant, a signal included (HUP, INT, TERM), the same: a trap.
# Prints retime_cmp's lines and its last, "SETTLED n/8, UNSETTLED m, VOID k, PENDING p"; RES/retime_cmp_SUFFIX.json
# carries the states to table.py. Logs "s:" lines to /var/tmp/xingjche_queue/t6597.log.
set -u
SFX=${1:?spd1, spdw, spdx or spdy} VER=${VER:?VER} VER_MD5=${VER_MD5:?VER_MD5}
case $SFX in spd1 | spdw | spdx | spdy) ;; *) echo "SUFFIX spd1, spdw, spdx or spdy"; exit 2 ;; esac
Q=/var/tmp/xingjche_queue LOG=/var/tmp/xingjche_queue/t6597.log O=/share_nfs/xingjche/agent_team/setup/onaac.sh
R=/shared/amdgpu/home/xingjche_qle/agent_team RUNS=/media/NVME/var/tmp/xingjche_qle/spk/4921/runs_6597
TAG=settle44-$SFX-$(date -u +%m%dT%H%M%S)  # this request's mark in agp mine and in its waiter's args
P="[CPU] CPU only, GPU unused: jgong5/ATOM#6597 after-timing check, re-hashing the re-timed runs' step tables on gpu-44's disk (read-only, idle I/O), under an hour [$TAG]"
# gpu-44's timing drivers of this uid (node/retime_cmp.py's DRIVERS), and this script's retime_cmp; the brackets keep
# pgrep off the remote shell's own line, which carries the pattern
DRV='[n]ode/(drive|lane)\.sh|[x]6596/bin/.*/node\.sh' RCP='[r]etime_cmp\.py .* --rows '
log() { echo "$(date -u +%FT%TZ) s: $*" | tee -a $LOG; }
die() { echo "$(date -u +%FT%TZ) FAIL s: $*" | tee -a $LOG; exit 5; }
PH= L= CHILD=
stop44() {  # stops this uid's retime_cmp --rows on gpu-44, if any; prints NONE once none is left, else LEFT and what
  timeout 200 $O 44 bash -c 'p=$(pgrep -u "$(id -u)" -f "$1"); [ -z "$p" ] || kill $p 2> /dev/null
    for i in $(seq 30); do pgrep -u "$(id -u)" -f "$1" > /dev/null || { echo NONE; exit 0; }; [ $i != 10 ] || pkill -9 -u "$(id -u)" -f "$1"; sleep 3; done
    echo "LEFT $(pgrep -u "$(id -u)" -af "$1" | cut -c1-160 | tr "\n" " ")"' stop "$RCP" 2>&1 | tail -1
}
finish() {  # NOTE: the lease back by id once nothing of this script's runs on gpu-44; kept, and said, otherwise
  [ -n "$L" ] || return 0
  local s r; s=$(stop44)
  if [ "$s" != NONE ]; then log "FAIL lease $L NOT released: gpu-44 not seen clean of retime_cmp (${s:-no answer}); once it is: $O agp release $L"; return 1; fi
  r=$($O agp release $L --note "$1" 2>&1); log "release $L: $(echo "$r" | head -1)"
  echo "$r" | grep -q "^released $L" && L=
}
drop_req() {  # the acquire's answer was lost: its waiter stopped, any grant of TAG released; 0 once TAG is out of agp mine
  local i m a
  log "acquire $TAG gave no answer: its waiter on the login node: $(timeout 60 $O login bash -c 'for p in $(pgrep -u "$(id -u)" -f "[b]in/agp acquire .*$1"); do a=$(ps -o args= -p $p); case $a in *"bin/agp acquire"*"$1"*) kill $p && echo "pid $p stopped";; esac; done' drop "$TAG" 2>&1 | tr '\n' ' ')"
  for i in $(seq 13); do
    m=$(timeout 90 $O agp mine 2>&1 | grep -F "$TAG")
    for a in $(echo "$m" | grep -oE '^A[0-9a-f]+'); do
      log "late grant $a of $TAG released: $($O agp release $a --note "#6597 settle $SFX: granted after its acquire's answer was lost, unused" 2>&1 | head -1)"
    done
    [ -n "$m" ] || { log "request $TAG gone from agp mine"; return 0; }
    sleep 30
  done
  log "FAIL request $TAG still in agp mine after 6.5 min: $(echo "$m" | cut -c1-200 | tr '\n' ' '); compare squeue --me too"; return 1
}
on_exit() {
  local rc=$?
  trap '' HUP INT TERM
  [ -z "$CHILD" ] || kill $CHILD 2> /dev/null
  [ "$PH" != acquire ] || drop_req
  finish "#6597 settle $SFX: ended early (rc $rc), nothing of it left on gpu-44"
}
trap on_exit EXIT; trap 'exit 129' HUP; trap 'exit 130' INT; trap 'exit 143' TERM
m=$(timeout 60 $O login md5sum "$R/s6597/$VER/MD5SUMS" 2> /dev/null | cut -c1-32)
[ "$m" = "$VER_MD5" ] || die "~/agent_team/s6597/$VER/MD5SUMS has md5 '${m:-none}', not $VER_MD5"
c=$(timeout 150 $O 44 bash -c 'echo NODE_OK; timeout 60 podman ps -a --format "{{.Names}}" || echo PODMAN_ERROR
  timeout 30 pgrep -u "$(id -u)" -af "$1"; [ $? -le 1 ] || echo PGREP_ERROR' look "$DRV" 2>&1)
[ "$(echo "$c" | head -1)" = NODE_OK ] || die "gpu-44 did not answer: nothing asked"
t=$(echo "$c" | tail -n +2 | grep -E '^(xingjche_659[67]_|PODMAN_ERROR|PGREP_ERROR|[0-9]+ )' | cut -c1-160 | tr '\n' ' ')
[ -z "$t" ] || die "gpu-44 still has $t: timing is not over, nothing asked"
PH=acquire
$O agp acquire -g 1 --node 44 --strict --cpu -t 90m -p "$P" --wait --timeout 60m > $Q/settle44_$SFX.acq 2>&1 &
CHILD=$!; wait $CHILD; CHILD=
g=$(cat $Q/settle44_$SFX.acq)
L=$(echo "$g" | grep -oE "^GRANTED A[0-9a-f]+" | head -1 | awk '{print $2}'); J=$(echo "$g" | grep -oE "job [0-9]+" | head -1 | awk '{print $2}')
if [ -z "$L" ]; then
  echo "$g" | grep -q "^NOT GRANTED" && { PH=; die "no lease in 60 min (agp dropped the request): $(echo "$g" | tail -1)"; }
  drop_req; r=$?; PH=
  die "no answer from the acquire ($(echo "$g" | tail -1 | cut -c1-120)): $([ $r = 0 ] && echo "its request is gone, any late grant released" || echo "its request still in agp mine: by hand")"
fi
PH=
[ -n "$J" ] || die "lease $L: no job number in the grant"
read -r a b < <(timeout 60 $O login python3 -B -I $R/s5758/aac/lease_cpus.py $J)
[ -n "${a:-}" ] && [ -n "${b:-}" ] || die "lease $L's CPUs not read"
log "GRANTED $L job $J CPUs $a, siblings $b: retime_cmp.py $SFX --rows ($VER)"
timeout 3300 $O 44 bash -c "cd /tmp && timeout 3000 taskset -c $a,$b ionice -c3 nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 -B -I $R/s6597/$VER/node/retime_cmp.py $R/s6597/results/timed $SFX --rows $RUNS" > $Q/settle44_$SFX.out 2>&1 &
CHILD=$!; wait $CHILD; rc=$?; CHILD=
grep -v '^FIELDS' $Q/settle44_$SFX.out | while read -r l; do log "$l"; done
finish "#6597 settle $SFX: retime_cmp rc $rc, $(grep '^SETTLED' $Q/settle44_$SFX.out | cut -c1-80)" || die "lease $L kept: see above"
grep -q '^SETTLED' $Q/settle44_$SFX.out || die "retime_cmp gave no SETTLED line (rc $rc): see $Q/settle44_$SFX.out"
exit 0
