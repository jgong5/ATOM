#!/bin/bash
# id6597.sh MODE LEASE JOB [--release]: on g27, jgong5/ATOM#6597's identity check (node/ident.sh) on the node of an agp
# lease LEASE (Slurm job JOB) that ctrix holds: no acquire here, one lease a call; a second lease joins by a second call
# beside the first (its own containers, ctl dir and claims). Untimed: nothing it runs is timed or a real/sim ratio.
#   MODE  prep       the image, the trees, the ported and clock tests (PREP_OK / PREP_FAIL);
#         identity   c1 on the old tree twice and the new twice, then c16 under STOP_CHECK, the old c16, the drop order;
#         c256check  the c256 slice under STOP_CHECK (a second card);
#         end        only the end step below (a call cut short).
# VER (AAC's ~/agent_team/s6597/VER) and VER_MD5 (the md5 of its MD5SUMS, the reviewed one) must both be given: a VER
# whose MD5SUMS has another md5 is refused. LEASE and JOB must be one pair: the job's name is agp-LEASE, or, for an
# adopted lease, the job's node and GPU indices are the lease's (agp mine). It starts ident.sh detached on the node,
# follows its log every minute,
# and on the lease's YIELD has it stop at the run's end. At the end, always: ident.sh's process group killed (it is a
# setsid leader: setup.sh, lane.sh and podman exec go with it), ident.sh clean (this job's containers
# xingjche_6597_I<JOB>, _t<JOB>, _imgbuild_<JOB> removed, and the setup's xingjche_6597_setup_* where this job's
# setup was cut short), `podman ps -a` checked for this job's and for any xingjche_6597_setup_*, the verdict or prep
# summary printed from AAC; then the release command, run by id with --release only when none of them is left.
set -u
MODE=${1:?MODE prep, identity, c256check or end} LEASE=${2:?LEASE} JOB=${3:?JOB} REL=${4:-}
VER=${VER:?VER (AAC ~/agent_team/s6597/VER)} VER_MD5=${VER_MD5:?VER_MD5 (the md5 of VER/MD5SUMS)}
O=/share_nfs/xingjche/agent_team/setup/onaac.sh R=/shared/amdgpu/home/xingjche_qle/agent_team
H=$(cd "$(dirname "$0")" && pwd)
. "$H/lease_flags.sh" || { echo "lease_flags.sh missing beside $0"; exit 2; }  # yield_flag: what agp prints for the lease, not its purpose
UI=/media/NVME/var/tmp/xingjche_qle/s6597/ident
say() { echo "$(date -u +%FT%TZ) id6597 $MODE $LEASE/$JOB: $*"; }
case $MODE in prep | identity | c256check | end) ;; *) say "MODE is prep, identity, c256check or end"; exit 2 ;; esac
[[ $LEASE =~ ^A[0-9a-f]+$ && $JOB =~ ^[0-9]+$ ]] || { say "LEASE is A<hex>, JOB a number"; exit 2; }
[ -z "$REL" ] || [ "$REL" = --release ] || { say "the fourth argument is --release or nothing"; exit 2; }
mine=$(timeout 120 $O agp mine 2>&1)
echo "$mine" | grep -qE "^ *$LEASE " || { say "lease $LEASE is not in agp mine: $(echo "$mine" | tail -2 | tr '\n' ' ')"; exit 2; }
NODE=$(timeout 60 $O login bash -c "scontrol show job $JOB | grep -oE ' NodeList=mi355-gpu-[0-9]+' | grep -oE '[0-9]+\$'" 2> /dev/null)
[[ $NODE =~ ^[0-9]+$ ]] || { say "job $JOB's node not read"; exit 2; }
jn=$(timeout 60 $O login squeue -h -j "$JOB" -o %j 2> /dev/null)
if [ "$jn" != "agp-$LEASE" ]; then  # an adopted lease keeps its salloc's name: its node and GPU indices must be the job's
  idx=$(timeout 60 $O login bash -c "scontrol show job -d $JOB | grep -oE 'IDX:[0-9,-]+' | head -1 | cut -d: -f2" 2> /dev/null)
  held=$(echo "$mine" | grep -E "^ *$LEASE " | grep -oE "\b[0-9]+\[[0-9,]+\]" | head -1)
  python3 -B -I -c 'import sys
def s(x):
    out = set()
    for p in filter(None, x.split(",")):
        a, _, b = p.partition("-"); out |= set(range(int(a), int(b or a) + 1))
    return out
node, idx, held = sys.argv[1:4]
n, _, g = held.partition("[")
sys.exit(not (idx and n == node and s(g.rstrip("]")) == s(idx)))' "$NODE" "${idx:-}" "${held:-x[}" ||
    { say "lease $LEASE ($held) and job $JOB ($jn on gpu-$NODE, GPUs ${idx:-?}) are not one pair"; exit 2; }
  say "lease $LEASE is adopted: job $JOB ($jn) holds its GPUs $held"
fi
read -r PRI SIB < <(timeout 60 $O login python3 -B -I $R/s5758/aac/lease_cpus.py $JOB)
[ -n "${PRI:-}" ] && [ -n "${SIB:-}" ] || { say "job $JOB's CPUs not read"; exit 2; }
END=$(timeout 60 $O login bash -c "date -d \"\$(scontrol show job $JOB | grep -oE 'EndTime=[^ ]+' | cut -d= -f2)\" +%s" 2> /dev/null)
[[ ${END:-} =~ ^[0-9]+$ ]] || { say "job $JOB's EndTime not read"; exit 2; }
STOPAT=$((END - 900))
on() { timeout "${2:-120}" $O "$NODE" bash -c "$1"; }
say "gpu-$NODE, CPUs $PRI, siblings $SIB, job ends $(date -u -d @$END +%FT%TZ), runs end by $(date -u -d @$STOPAT +%FT%TZ)"
if [ "$MODE" != end ]; then
  m=$(timeout 60 $O login md5sum "$R/s6597/$VER/MD5SUMS" 2> /dev/null | cut -c1-32)
  [ "$m" = "$VER_MD5" ] || { say "~/agent_team/s6597/$VER/MD5SUMS has md5 '${m:-none}', not $VER_MD5: refused"; exit 2; }
  senv=; for k in STORE STORE_TAR STORE_TAR_MD5 STORE_N STORE_DIGEST IDENT_PLAN; do [ -z "${!k:-}" ] || senv="$senv $k=${!k}"; done  # setup.sh's store, where a tree has one
  st=$(on "mkdir -p $UI/$JOB && rm -f $UI/$JOB/$MODE.end $UI/$JOB/stop && env$senv setsid nohup bash $R/s6597/$VER/node/ident.sh $MODE $JOB $PRI $SIB $VER $STOPAT > $UI/$JOB/$MODE.out 2>&1 < /dev/null & echo started")
  [ "$st" = started ] || { say "ident.sh not started: $st"; MODE=end; }
fi
if [ "$MODE" != end ]; then
  say "ident.sh $MODE started on gpu-$NODE"
  n=0 miss=0
  while :; do
    sleep 60
    x=$(on "echo NODE_OK; cat $UI/$JOB/$MODE.end 2> /dev/null; echo ---; tail -n +$((n + 1)) $UI/$JOB/$MODE.log 2> /dev/null")
    if [ "$(echo "$x" | head -1)" != NODE_OK ]; then miss=$((miss + 1)); [ $miss -lt 10 ] && continue; say "the node did not answer for 10 min"; break; fi
    miss=0
    new=$(echo "$x" | sed '1,/^---$/d'); [ -n "$new" ] && { echo "$new"; n=$((n + $(echo "$new" | wc -l))); }
    e=$(echo "$x" | sed 1d | sed '/^---$/,$d')  # the end file's lines: none while it is absent (ctrix's fix, 00:38)
    [ -n "$e" ] && { say "ident.sh ended: $e"; break; }
    m=$(timeout 120 $O agp mine 2>&1)
    if ! echo "$m" | grep -qE "^ *$LEASE "; then say "lease $LEASE is gone"; break; fi
    if yield_flag "$(lease_block "$m" "$LEASE")"; then on "touch $UI/$JOB/stop" > /dev/null && say "YIELD: ident.sh stops at its run's end"; fi
  done
fi
c=$(on "for p in \$(pgrep -f 'node/ident.sh (prep|identity|c256check) $JOB '); do kill -- -\$p 2> /dev/null; done; sleep 5; bash $R/s6597/$VER/node/ident.sh clean $JOB" 300)
left=$(on "if o=\$(podman ps -a --format '{{.Names}}' 2>&1); then echo PS_OK; echo \"\$o\"; fi" 120)  # no PS_OK: not read
[ "$(echo "$left" | head -1)" = PS_OK ] && left=$(echo "$left" | tail -n +2 | grep -E "^xingjche_6597_((I|t|imgbuild_)$JOB|setup_I${JOB}_.*)\$" | tr '\n' ' ') ||
  left="not read (podman ps or the node gave no answer)"
say "containers: $c; podman ps -a for this job: ${left:-none}"
case $MODE in
  prep) timeout 60 $O login cat "$R/s6597/results/ident/prep_$JOB/summary.txt" 2> /dev/null ;;
  identity | c256check) timeout 60 $O login cat "$R/s6597/results/ident/verdict_${MODE}_$JOB.txt" 2> /dev/null ;;
esac
if [ -n "$left" ] || [ "$c" != CLEAN ]; then say "NOT released: containers left ($left)"; exit 9; fi
cmd="$O agp release $LEASE --note \"#6597 identity $MODE done, podman ps -a clean of its containers\""
if [ "$REL" = --release ]; then say "release: $($O agp release $LEASE --note "#6597 identity $MODE done, podman ps -a clean of its containers" 2>&1 | head -1)"
else say "release by hand: $cmd"; fi
