#!/bin/bash
# retime44.sh go|plan TREE NOT_BEFORE STOP_BY [OPTIONS]: on g27, jgong5/ATOM#6597's re-time of the eight points on the
# speed-up tree TREE on gpu-44's socket 0 (owner, 12-29 23:35; ctrix, 12-30 00:27). TREE: hpsnp1 (the head), hpsnpw
# (without #5841: the rerun-without-#5841 option), hpsnpx (without #5357), hpsnpy (without both). NOT_BEFORE and
# STOP_BY are UTC instants (date -d forms). Without "go" it prints the plan and the gates, and asks nothing.
# Environment: VER and VER_MD5 (AAC ~/agent_team/s6597/VER and its MD5SUMS md5: both required), TIMED_POINTS (a rerun:
# those points alone, e.g. "c256 c64"; c160 is a segment of c120's server run, so "c160" means c120's line).
# Gates, read from AAC's results/ident before anything is asked (none skipped without --force-gates, which is logged):
#   - the newest identity verdict with a VERDICT line (verdict_identity_*.txt; the newest re-judge,
#     verdict_identity_rejudge*.txt, before any call's own file) is "VERDICT PASS"; with "#5841 not passed" (c16 did not
#     reach the keep path) a TREE holding #5841 (hpsnp1, hpsnpx) needs --accept-5841-unreached;
#   - no c256check verdict holds STOP_CHECK_FAIL for a TREE holding #5841 (ctrix 00:30: a raise before timing starts
#     means timing without #5841); one not finished does not hold it back.
# Then one request, no retry loop: 4 cards of gpu-44 (--node 44 --strict, CPU only); the runs end by STOP_BY (the lease
# may outlive it by watch.sh's 50-min HARD margin when the grant comes late). A
# grant that is not socket 0 whole (CPUs 0-63 and 128-191) is given back and the script ends. The socket's quiet look
# as before (whole socket at most 0.45 busy cores, 25 tries), then watch.sh timed 44 with TIMED_TREE=TREE (setup lays
# the tree, its laws and router out first: the old trees' prep left them off gpu-44), the plan plans/timed_TREE.txt
# (lane A c120's server, c140, c16; lane B c1 first, c64, c128, c256 last), the old snapshot's lanes, quiet line, void
# and provisional rules (rules.py); watch.sh releases the lease by id at its end, YIELD stops the lanes at their
# run's end; a lease watch.sh left (an exit before the launch) is released here once gpu-44 shows no xingjche_6597_*
# container and no live timed driver (node/drive.sh). Before its release watch.sh settles the points on the lease
# (SETTLE=SUFFIX: node/retime_cmp.py --own on the lanes' CPUs, beside #6596 as the posts were; ctrix, 12-30 01:16). At the
# end: node/retime_cmp.py on AAC by the posts' hashes alone, each point against the old snapshot's by sha (SAME / DIFF:
# VOID / UNSETTLED / PENDING), then the settle's SETTLED line; settle44.sh is named only when that left a point
# UNSETTLED or did not run. Logs "r:" lines to /var/tmp/xingjche_queue/t6597.log.
{
set -u
GO=${1:?go or plan} TREE=${2:?TREE} NB=$(date -u -d "${3:?NOT_BEFORE (UTC)}" +%s) SB=$(date -u -d "${4:?STOP_BY (UTC)}" +%s)
shift 4; FORCE= ACC=
for a in "$@"; do case $a in --force-gates) FORCE=1 ;; --accept-5841-unreached) ACC=1 ;; *) echo "unknown option $a"; exit 2 ;; esac; done
VER=${VER:?VER} VER_MD5=${VER_MD5:?VER_MD5}
if [[ " ${TIMED_POINTS:-} " == *" c160 "* ]]; then  # c160 is c120's server run's first segment: its line is c120's
  TIMED_POINTS=$(echo " $TIMED_POINTS " | sed 's/ c160 / c120 /g; s/^ *//; s/ *$//' | tr ' ' '\n' | sort -u | tr '\n' ' ')
  echo "TIMED_POINTS: c160 runs as c120's server run (both segments): ${TIMED_POINTS% }"
fi
Q=/var/tmp/xingjche_queue LOG=$Q/t6597.log O=/share_nfs/xingjche/agent_team/setup/onaac.sh R=/shared/amdgpu/home/xingjche_qle/agent_team
SDIR=$(cd "$(dirname "$0")" && pwd) TL=/share_nfs/xingjche/agent_team/scratch/6597/logs/timed.log
case $TREE in hpsnp1) SFX=spd1 W5841=1 ;; hpsnpx) SFX=spdx W5841=1 ;; hpsnpw) SFX=spdw W5841= ;; hpsnpy) SFX=spdy W5841= ;;
  *) echo "TREE hpsnp1, hpsnpw, hpsnpx or hpsnpy"; exit 2 ;; esac
P="[CPU] CPU only, GPU unused: jgong5/ATOM#6597 MiniMax-M3.1 1P1D eight points re-timed on the sped-up simulator ($TREE) on one quiet socket (paper, high priority); stops between runs when someone needs the node"
log() { echo "$(date -u +%FT%TZ) r: $*" | tee -a $LOG; }
die() { echo "$(date -u +%FT%TZ) FAIL r: $*" | tee -a $LOG; exit 5; }
m=$(timeout 60 $O login md5sum "$R/s6597/$VER/MD5SUMS" 2> /dev/null | cut -c1-32)
[ "$m" = "$VER_MD5" ] || die "~/agent_team/s6597/$VER/MD5SUMS has md5 '${m:-none}', not $VER_MD5"
[ "$(cat "$SDIR/../../HEAD" 2> /dev/null)" = "$(timeout 60 $O login cat "$R/s6597/$VER/spike_head")" ] ||
  die "this copy ($SDIR) is not the spike head $VER was put from"
gates() {  # prints the gate lines; exit 0 when they pass
  timeout 120 $O login env PYTHONDONTWRITEBYTECODE=1 python3 -B -I -c 'import glob, os, sys
res, w5841, acc = sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1"
ok = True
idv = sorted((f for f in glob.glob(res + "/verdict_identity_*.txt") if any(l.startswith("VERDICT ") for l in open(f))),
             key=lambda f: ("_rejudge" in os.path.basename(f), os.path.getmtime(f)))
# a verdict file without a VERDICT line (the v9j comparator) is not read; a re-judge (verdict_identity_rejudge*.txt,
# the fixed comparator over the same runs) is read before the file of any identity call, whatever their times
if not idv:
    print("GATE identity: no verdict with a VERDICT line yet"); sys.exit(1)
v = [l for l in open(idv[-1]) if l.startswith("VERDICT ")]
v = v[-1].strip() if v else "VERDICT none"
print(f"GATE identity ({os.path.basename(idv[-1])}): {v}")
for l in open(idv[-1]):
    if l.startswith("VS_44"):
        print(f"INFO {l.strip()[:300]}")  # informational, never a gate
if not v.startswith("VERDICT PASS"):
    ok = False
elif "#5841 not passed" in v and w5841 and not acc:
    print("GATE #5841: c16 did not reach the keep path (c16 没走到); a tree holding #5841 needs --accept-5841-unreached"); ok = False
for f in sorted(glob.glob(res + "/verdict_c256check_*.txt")):
    sc = [l.strip() for l in open(f) if l.startswith("STOP_CHECK")]
    last = sc[-1][:300] if sc else "no STOP_CHECK line yet"
    print(f"GATE c256check ({os.path.basename(f)}): {last}")
    if any(l.startswith("STOP_CHECK_FAIL") for l in sc) and w5841:
        print("GATE #5841: the c256 slice raised: time without #5841 (TREE hpsnpw or hpsnpy)"); ok = False
sys.exit(not ok)' "$R/s6597/results/ident" "${W5841:-0}" "${ACC:-0}"
}
g=$(gates); grc=$?
echo "$g" | sed 's/^/  /'
if [ "$GO" != go ]; then
  echo "plan only (no 'go'): $TREE (tags HP_cNNN_$SFX), ${TIMED_POINTS:-all eight points}, 4 cards of gpu-44 from $(TZ=Asia/Shanghai date -d @$NB '+%m-%d %H:%M') Beijing, the lease ending by $(TZ=Asia/Shanghai date -d @$SB '+%m-%d %H:%M'); gates $([ $grc = 0 ] && echo pass || echo 'do not pass')"
  exit 0
fi
log "retime44 $TREE ($VER) started: ${TIMED_POINTS:-all points}; not before $(date -u -d @$NB +%FT%TZ), stop by $(date -u -d @$SB +%FT%TZ)"
echo "$g" | while read -r l; do log "$l"; done
if [ $grc != 0 ]; then
  [ -n "$FORCE" ] || die "gates do not pass: nothing asked"
  log "gates do not pass: --force-gates given, going on"
fi
now=$(date +%s); [ $now -ge $NB ] || { log "waits until $(date -u -d @$NB +%FT%TZ)"; sleep $((NB - now)); }
left=$(((SB - $(date +%s)) / 60)); [ $left -ge 120 ] || die "under 120 min to the stop-by"
T=$left; [ $T -gt 300 ] && T=300
g=$($O agp acquire -g 4 --node 44 --strict --cpu -t ${T}m -p "$P" --wait --timeout $((left - 100))m 2>&1)
L=$(echo "$g" | grep -oE "GRANTED A[0-9a-f]+" | head -1 | awk '{print $2}'); J=$(echo "$g" | grep -oE "job [0-9]+" | head -1 | awk '{print $2}')
[ -n "$L" ] && [ -n "$J" ] || die "no lease: $(echo "$g" | tail -2 | tr '\n' ' ')"
read -r a b < <($O login python3 -B -I $R/s5758/aac/lease_cpus.py $J); SET="$a $b"
log "GRANTED $L job $J CPUs $SET"
if [ "$SET" != "0-63 128-191" ]; then
  log "release $L: $($O agp release $L --note "#6597 re-time: not socket 0 whole, given back" 2>&1 | head -1)"
  die "lease $L is not socket 0 whole ($SET): given back; ask again by hand"
fi
quiet() {
  local i b
  for i in $(seq 1 25); do
    b=$(timeout 100 $O 44 python3 -B -I $R/s6597/$VER/node/quiet.py 0-63,128-191 "255" 20 2>&1 | tail -1)
    log "socket 0 busy cores, whole socket outside the lanes' look: $b"
    [[ $b =~ ^-?[0-9.]+$ ]] && python3 -B -I -c 'import sys; sys.exit(float(sys.argv[1]) > 0.45)' "$b" && return 0
    sleep 30
  done
  return 1
}
quiet || { log "release $L: $($O agp release $L --note "#6597 re-time: socket not quiet in 25 min" 2>&1 | head -1)"; die "socket 0 not quiet"; }
BUD=$(((SB - $(date +%s)) / 60 - 30)); [ $BUD -gt 300 ] && BUD=300
[ $BUD -ge 60 ] || { log "release $L: $($O agp release $L --note "#6597 re-time: too close to the stop-by" 2>&1 | head -1)"; die "too close to the stop-by"; }
log "lane markers of an earlier attempt: $($O 44 bash -c 'cd /media/NVME/var/tmp/xingjche_qle/s6597/timed 2>/dev/null && ls bad_* stop 2>/dev/null && rm -f bad_* stop && echo removed' | tr '\n' ' ')"
unset OTHER_CTR OTHER_STATE SKIP_SETUP
n0=$(wc -l < $TL 2> /dev/null || echo 0)
log "timed starts on $TREE, budget $BUD min"
cd "$SDIR" || die "scripts missing"
TIMED_TREE=$TREE TIMED_POINTS=${TIMED_POINTS:-} SETTLE=$SFX IMG=localhost/xingjche_6597:aiter_c2f06e016 bash ./watch.sh timed 44 $L $J $VER $BUD > $Q/w6597_retime_$TREE.out 2>&1; rc=$?
log "timed ended rc=$rc: $(tail -n +$((n0 + 1)) $TL 2> /dev/null | grep -E 'driver ended|refused|YIELD|gone' | tail -2 | tr '\n' ' ')"
if timeout 120 $O agp mine 2>&1 | grep -qE "^ *$L "; then  # watch.sh left it (an exit before the launch): release once no container is up
  # each look inside its own timeout, and the answer whole only with its last line LOOK_END (one cut short by the 120 s
  # or a dropped ssh is no answer, never clean)
  c=$(timeout 120 $O 44 bash -c "echo NODE_OK; if o=\$(timeout 60 podman ps -a --format '{{.Names}}' 2>&1); then echo \"\$o\" | grep -E '^xingjche_6597_'; else echo PODMAN_ERROR; fi
    p=\$(timeout 20 pgrep -u \$USER -f '[n]ode/drive.sh timed'); [ \$? -le 1 ] || echo PGREP_ERROR; echo \"\$p\" | sed '/^\$/d; s/^/driver pid /'; echo LOOK_END" 2>&1)
  if [ "$(echo "$c" | head -1)" = NODE_OK ] && [ "$(echo "$c" | tail -1)" = LOOK_END ] && [ -z "$(echo "$c" | sed '1d;$d')" ]; then
    log "release $L (watch.sh left it): $($O agp release $L --note "#6597 re-time: watch.sh ended rc $rc before or without releasing; no container" 2>&1 | head -1)"
  else
    log "lease $L still held and gpu-44 shows: $(echo "$c" | tr '\n' ' '): NOT released, by hand"
  fi
fi
log "per point against the old snapshot, by the posts' hashes alone (no run file read):"
timeout 300 $O login env PYTHONDONTWRITEBYTECODE=1 python3 -B -I $R/s6597/$VER/node/retime_cmp.py $R/s6597/results/timed $SFX 2>&1 | while read -r l; do log "$l"; done
s=$(tail -n +$((n0 + 1)) $TL 2> /dev/null | grep -oE 'settle: SETTLED .*' | tail -1)
log "settled before the release (retime_cmp --own, the run files; RES/retime_cmp_$SFX.json): $([ -n "$s" ] && echo "${s#settle: }" || echo "none: see $TL")"
# no settle before the release: settle44.sh own right after the re-time (--own under a fresh socket-0 lease, beside
# #6596); a point it leaves UNSETTLED (a step table not readable) or VOID (no row read) goes to settle44.sh's rows mode
# once gpu-44's timing has ended, #6596's too (retime_cmp --rows refuses while either times; it names the first row)
case $s in
  "") log "no settle before the release: now (beside #6596), VER=$VER VER_MD5=$VER_MD5 bash $SDIR/settle44.sh own $SFX; for its UNSETTLED or VOID points, once gpu-44's timing is over (#6596's too): VER=$VER VER_MD5=$VER_MD5 bash $SDIR/settle44.sh $SFX" ;;
  *"UNSETTLED 0, VOID 0,"*) ;;
  *) log "UNSETTLED or VOID points (own: no row read): once gpu-44's timing is over (#6596's too), VER=$VER VER_MD5=$VER_MD5 bash $SDIR/settle44.sh $SFX" ;;
esac
[ $rc != 9 ] || die "containers or lease $L left behind, see timed.log: by hand"
exit 0
}
