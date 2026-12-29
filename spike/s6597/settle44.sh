#!/bin/bash
# settle44.sh SUFFIX: on g27, after gpu-44's timing (jgong5/ATOM#6597's re-time and #6596's on socket 1): settles the
# re-time's per-point check against the old snapshot from the runs' files (node/retime_cmp.py --rows: the step tables,
# several GB, hashed again with line 1's law-store tree name written TREE). SUFFIX: spd1 (the speed-up head), spdw,
# spdx or spdy. Environment: VER and VER_MD5 (AAC ~/agent_team/s6597/VER and its MD5SUMS md5), both required.
#   1. a look first, nothing asked while gpu-44 has any xingjche_6597_* or xingjche_6596_* container, or no answer;
#   2. one request, no retry loop: one card of gpu-44 (--node 44 --strict, CPU only), 90 min, waiting at most 60;
#   3. retime_cmp.py --rows pinned to the lease's CPUs and their siblings (lease_cpus.py), ionice idle class, nice 10;
#      it refuses on its own while a #6597 lane or driver, or a #6596 container, is up, or podman does not answer;
#   4. the lease released by id (this step starts no container).
# Prints retime_cmp's lines and its last, "SETTLED n/8, UNSETTLED m, VOID k, PENDING p"; RES/retime_cmp_SUFFIX.json
# carries the states to table.py. Logs "s:" lines to /var/tmp/xingjche_queue/t6597.log.
set -u
SFX=${1:?spd1, spdw, spdx or spdy} VER=${VER:?VER} VER_MD5=${VER_MD5:?VER_MD5}
case $SFX in spd1 | spdw | spdx | spdy) ;; *) echo "SUFFIX spd1, spdw, spdx or spdy"; exit 2 ;; esac
Q=/var/tmp/xingjche_queue LOG=/var/tmp/xingjche_queue/t6597.log O=/share_nfs/xingjche/agent_team/setup/onaac.sh
R=/shared/amdgpu/home/xingjche_qle/agent_team RUNS=/media/NVME/var/tmp/xingjche_qle/spk/4921/runs_6597
P="[CPU] CPU only, GPU unused: jgong5/ATOM#6597 after-timing check, re-hashing the re-timed runs' step tables on gpu-44's disk (read-only, idle I/O), under an hour"
log() { echo "$(date -u +%FT%TZ) s: $*" | tee -a $LOG; }
die() { echo "$(date -u +%FT%TZ) FAIL s: $*" | tee -a $LOG; exit 5; }
m=$(timeout 60 $O login md5sum "$R/s6597/$VER/MD5SUMS" 2> /dev/null | cut -c1-32)
[ "$m" = "$VER_MD5" ] || die "~/agent_team/s6597/$VER/MD5SUMS has md5 '${m:-none}', not $VER_MD5"
c=$(timeout 120 $O 44 bash -c "echo NODE_OK; podman ps -a --format '{{.Names}}' || echo PODMAN_ERROR" 2>&1)
[ "$(echo "$c" | head -1)" = NODE_OK ] || die "gpu-44 did not answer: nothing asked"
t=$(echo "$c" | tail -n +2 | grep -E '^(xingjche_659[67]_|PODMAN_ERROR)' | tr '\n' ' ')
[ -z "$t" ] || die "gpu-44 still has $t: timing is not over, nothing asked"
g=$($O agp acquire -g 1 --node 44 --strict --cpu -t 90m -p "$P" --wait --timeout 60m 2>&1)
L=$(echo "$g" | grep -oE "GRANTED A[0-9a-f]+" | head -1 | awk '{print $2}'); J=$(echo "$g" | grep -oE "job [0-9]+" | head -1 | awk '{print $2}')
if [ -z "$L" ] || [ -z "$J" ]; then
  log "no lease: $(echo "$g" | tail -2 | tr '\n' ' ')"
  die "no lease in 60 min; agp mine's lines of this request (a late grant is released or the request cancelled by hand): $($O agp mine 2>&1 | grep -F 'after-timing check' | tr '\n' ' ')"
fi
read -r a b < <($O login python3 -B -I $R/s5758/aac/lease_cpus.py $J)
[ -n "${a:-}" ] && [ -n "${b:-}" ] || { log "release $L: $($O agp release $L --note "#6597 settle: CPUs not read, unused" 2>&1 | head -1)"; die "lease $L's CPUs not read"; }
log "GRANTED $L job $J CPUs $a, siblings $b: retime_cmp.py $SFX --rows ($VER)"
timeout 3300 $O 44 bash -c "cd /tmp && timeout 3000 taskset -c $a,$b ionice -c3 nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 -B -I $R/s6597/$VER/node/retime_cmp.py $R/s6597/results/timed $SFX --rows $RUNS" > $Q/settle44_$SFX.out 2>&1
rc=$?
grep -v '^FIELDS' $Q/settle44_$SFX.out | while read -r l; do log "$l"; done
log "release $L: $($O agp release $L --note "#6597 settle $SFX: retime_cmp rc $rc, $(grep '^SETTLED' $Q/settle44_$SFX.out | cut -c1-80)" 2>&1 | head -1)"
grep -q '^SETTLED' $Q/settle44_$SFX.out || die "retime_cmp gave no SETTLED line (rc $rc): see $Q/settle44_$SFX.out"
exit 0
