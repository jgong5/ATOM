#!/bin/bash
# settle44.sh [own] SUFFIX: on g27, jgong5/ATOM#6597's re-time's per-point check against the old snapshot, settled from
# the runs' files on gpu-44 under a lease of its own. SUFFIX: spd1 (the speed-up head), spdw, spdx or spdy.
# Environment: VER and VER_MD5 (AAC ~/agent_team/s6597/VER and its MD5SUMS md5), both required.
#   own   (ctrix, 12-30 01:16 and 01:40) right after the re-time: node/retime_cmp.py --own, beside #6596's timing as
#         the re-time's posts were: it reads each re-timed run's step table at most once (none where the four hashes
#         agree, none it settled SAME before), one file at a time, and no old run's file. Asked only once the
#         re-time is over: no #6597 timed lease or request ("ATOM#6597 MiniMax-M3.1 1P1D eight points") in agp mine,
#         no retime44.sh here, and on gpu-44 no xingjche_6597_* container and no #6597 driver or lane. 4 cards of gpu-44
#         (--strict, CPU only) for socket 0's CPUs, 45 min; a grant that is not socket 0 whole (0-63 and 128-191) is
#         given back. Pinned to the lanes' primaries 0-31 (their siblings idle), nice 10, one thread (no ionice: 44's
#         NVMe scheduler is none), at most 30 min. retime_cmp --own refuses on its own while a #6597 lane, driver or
#         lane container is up. Its VOID is a difference by the posts' hashes with no row read: the rows mode after
#         #6596 names the first differing row (it cannot turn it SAME: it normalizes line 1 the same way).
#   (none) after gpu-44's timing, #6596's included, the fallback: node/retime_cmp.py --rows (the step tables, several GB,
#         hashed again, each differing kind's first row named). Asked only while gpu-44 has no xingjche_6596_* or
#         xingjche_6597_* container, no #6597 driver or lane and no #6596 round driver (x6596/bin/<head>/node.sh: alive
#         between its runs, while xingjche_6596_run is gone for a minute or two). One card of gpu-44 (--strict, CPU
#         only), 90 min; pinned to the lease's CPUs and their siblings (lease_cpus.py), nice 10, one thread (no ionice:
#         44's NVMe scheduler is none);
#         retime_cmp --rows refuses on its own, at its start and before each point's rows, while either times.
# Both: one request, no retry loop, waiting at most 60 min. An acquire whose answer is lost (an ssh drop, or this script
# stopped while it waits) has its waiter on the login node stopped by pid (args checked), then agp mine is read for up
# to 6.5 min (a request is dropped 5 min after its waiter's last poll) and any grant of this request, found by its tag
# [settle44-...-<time>], released; then squeue --me (read before agp mine: agp records a lease in the lock of its salloc)
# against agp mine: an agp-A* job on gpu-44 that agp never recorded, new since this request and with its time limit, is
# this acquire's salloc left by the kill, and is cancelled; any other unbooked job is logged, never touched. The lease is released by id once gpu-44 shows no retime_cmp.py of this mode and uid
# (one left is stopped first; this step starts no container); on any exit after the grant, a signal included (HUP,
# INT, TERM), the same: a trap. Prints retime_cmp's lines and its last, "SETTLED n/8, UNSETTLED m, VOID k, PENDING p";
# RES/retime_cmp_SUFFIX.json carries the states to table.py. Logs "s:" lines to /var/tmp/xingjche_queue/t6597.log.
set -u
OWN=; [ "${1:-}" = own ] && { OWN=1; shift; }
SFX=${1:?[own] spd1, spdw, spdx or spdy} VER=${VER:?VER} VER_MD5=${VER_MD5:?VER_MD5}
case $SFX in spd1 | spdw | spdx | spdy) ;; *) echo "SUFFIX spd1, spdw, spdx or spdy"; exit 2 ;; esac
Q=/var/tmp/xingjche_queue LOG=/var/tmp/xingjche_queue/t6597.log O=/share_nfs/xingjche/agent_team/setup/onaac.sh
R=/shared/amdgpu/home/xingjche_qle/agent_team RUNS=/media/NVME/var/tmp/xingjche_qle/spk/4921/runs_6597
# gpu-44's timing drivers of this uid (node/retime_cmp.py's DRIVERS) and containers this mode waits for, and this mode's
# retime_cmp; the brackets keep pgrep off the remote shell's own line, which carries the pattern
if [ -n "$OWN" ]; then
  M=own TAG=settle44-own-$SFX-$(date -u +%m%dT%H%M%S) DRV='[n]ode/(drive|lane)\.sh' CTRS='^xingjche_6597_' RCP='[r]etime_cmp\.py .* --own '
  P="[CPU] CPU only, GPU unused: jgong5/ATOM#6597 after its re-time, re-hashing the re-timed runs' step tables on gpu-44's disk (read-only, one thread, one file at a time, at most 30 min); 4 cards only for socket 0's CPUs [$TAG]"
  G=4 T=45m LIM=1:45:00 OUT=$Q/settle44_own_$SFX.out  # LIM: Slurm's limit, -t plus agp's grace hour
else
  M=rows TAG=settle44-$SFX-$(date -u +%m%dT%H%M%S) DRV='[n]ode/(drive|lane)\.sh|[x]6596/bin/.*/node\.sh' CTRS='^xingjche_659[67]_' RCP='[r]etime_cmp\.py .* --rows '
  P="[CPU] CPU only, GPU unused: jgong5/ATOM#6597 after-timing check, re-hashing the re-timed runs' step tables on gpu-44's disk (read-only, one thread), under an hour [$TAG]"
  G=1 T=90m LIM=2:30:00 OUT=$Q/settle44_$SFX.out
fi
log() { echo "$(date -u +%FT%TZ) s: $*" | tee -a $LOG; }
die() { echo "$(date -u +%FT%TZ) FAIL s: $*" | tee -a $LOG; exit 5; }
PH= L= CHILD= BASE=
stop44() {  # stops this uid's retime_cmp of this mode on gpu-44, if any; prints NONE once none is left, else LEFT and what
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
      log "late grant $a of $TAG released: $($O agp release $a --note "#6597 settle $M $SFX: granted after its acquire's answer was lost, unused" 2>&1 | head -1)"
    done
    [ -n "$m" ] || { log "request $TAG gone from agp mine"; unbooked; return 0; }
    sleep 30
  done
  log "FAIL request $TAG still in agp mine after 6.5 min: $(echo "$m" | cut -c1-200 | tr '\n' ' ')"; unbooked; return 1
}
unbooked() {  # squeue --me, then agp mine: an agp-A* job whose lease agp does not hold; this request's (on gpu-44, not in
  # BASE, limit LIM) cancelled, any other logged
  local q m j n nd lim lid
  q=$(timeout 90 $O login squeue --me -h -o '%i %j %N %l' 2>&1) || { log "squeue --me did not answer: unbooked jobs not checked, by hand"; return 1; }
  m=$(timeout 90 $O agp mine 2>&1) || { log "agp mine did not answer: unbooked jobs not checked, by hand"; return 1; }
  while read -r j n nd lim; do
    [[ $n == agp-A* ]] || continue
    lid=${n#agp-}; lid=${lid%%-*}
    echo "$m" | grep -qE "^$lid " && continue
    if [ "$BASE" != unread ] && [[ " $BASE " != *" $j "* && $nd == mi355-gpu-44 && $lim == "$LIM" ]]; then
      log "unbooked job $j ($n on $nd, limit $lim), this acquire's salloc agp never recorded: scancel $j $(timeout 60 $O login scancel $j 2>&1 | head -1)"
    else
      log "unbooked job $j ($n on $nd, limit $lim) not shown to be this request's: left, by hand"
    fi
  done <<< "$q"
}
on_exit() {
  local rc=$?
  trap '' HUP INT TERM
  [ -z "$CHILD" ] || kill $CHILD 2> /dev/null
  [ "$PH" != acquire ] || drop_req
  finish "#6597 settle $M $SFX: ended early (rc $rc), nothing of it left on gpu-44"
}
trap on_exit EXIT; trap 'exit 129' HUP; trap 'exit 130' INT; trap 'exit 143' TERM
m=$(timeout 60 $O login md5sum "$R/s6597/$VER/MD5SUMS" 2> /dev/null | cut -c1-32)
[ "$m" = "$VER_MD5" ] || die "~/agent_team/s6597/$VER/MD5SUMS has md5 '${m:-none}', not $VER_MD5"
if [ -n "$OWN" ]; then  # the re-time is over: no #6597 timed lease or request, no retime44.sh here
  pgrep -u "$(id -u)" -af '[r]etime44\.sh go' > /dev/null && die "retime44.sh still runs here: the re-time is not over, nothing asked"
  a=$(timeout 120 $O agp mine 2>&1) || die "agp mine did not answer: nothing asked"
  t=$(echo "$a" | grep -F 'ATOM#6597 MiniMax-M3.1 1P1D eight points' | cut -c1-120 | tr '\n' ' ')
  [ -z "$t" ] || die "agp mine still shows #6597 timing ($t): nothing asked"
fi
c=$(timeout 150 $O 44 bash -c 'echo NODE_OK; timeout 60 podman ps -a --format "{{.Names}}" || echo PODMAN_ERROR
  timeout 30 pgrep -u "$(id -u)" -af "$1"; [ $? -le 1 ] || echo PGREP_ERROR' look "$DRV" 2>&1)
[ "$(echo "$c" | head -1)" = NODE_OK ] || die "gpu-44 did not answer: nothing asked"
t=$(echo "$c" | tail -n +2 | grep -E "$CTRS|^PODMAN_ERROR|^PGREP_ERROR|^[0-9]+ " | cut -c1-160 | tr '\n' ' ')
[ -z "$t" ] || die "gpu-44 still has $t: timing is not over, nothing asked"
BASE=$(timeout 90 $O login squeue --me -h -o %i 2> /dev/null | tr '\n' ' ') || BASE=unread
PH=acquire
$O agp acquire -g $G --node 44 --strict --cpu -t $T -p "$P" --wait --timeout 60m > $Q/settle44_${M}_$SFX.acq 2>&1 &
CHILD=$!; wait $CHILD; CHILD=
g=$(cat $Q/settle44_${M}_$SFX.acq)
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
if [ -n "$OWN" ]; then
  [ "$a $b" = "0-63 128-191" ] || die "lease $L is not socket 0 whole ($a $b): given back (the trap releases it)"
  PIN=0-31 RUN="timeout 1800 taskset -c 0-31 nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 -B -I $R/s6597/$VER/node/retime_cmp.py $R/s6597/results/timed $SFX --own $RUNS"
else
  PIN=$a,$b RUN="timeout 3000 taskset -c $a,$b nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 -B -I $R/s6597/$VER/node/retime_cmp.py $R/s6597/results/timed $SFX --rows $RUNS"
fi
log "GRANTED $L job $J CPUs $a, siblings $b: retime_cmp.py $SFX --$M on CPUs $PIN ($VER)"
timeout $([ -n "$OWN" ] && echo 2000 || echo 3300) $O 44 bash -c "cd /tmp && $RUN" > $OUT 2>&1 &
CHILD=$!; wait $CHILD; rc=$?; CHILD=
grep -v '^FIELDS' $OUT | while read -r l; do log "$l"; done
finish "#6597 settle $M $SFX: retime_cmp rc $rc, $(grep '^SETTLED' $OUT | cut -c1-80)" || die "lease $L kept: see above"
grep -q '^SETTLED' $OUT || die "retime_cmp gave no SETTLED line (rc $rc): see $OUT"
grep -qE '^SETTLED .*UNSETTLED 0, VOID 0,' $OUT ||
  log "UNSETTLED or VOID points$([ -n "$OWN" ] && echo " (own: no row read; settle with rows mode after #6596)"): once gpu-44's timing is over (#6596's too), VER=$VER VER_MD5=$VER_MD5 bash $(cd "$(dirname "$0")" && pwd)/settle44.sh $SFX"
exit 0
