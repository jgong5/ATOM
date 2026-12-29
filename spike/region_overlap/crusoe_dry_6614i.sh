#!/bin/bash
# crusoe_dry_6614i.sh WORK [PY]: #6614's CPU dry run of the one-stream ("inline") arm before any card (owner
# instruction 170), never landed. CPU only: no GPU, no container. In WORK it checks out jgong5/ATOM's
# 6614/region-check @ 7a539624ec (the bench with the inline arm) and reads dry_fj.py, table2.py and run2.sh from
# task-6614 @ SPIKE below. Then:
#  1. dry_fj.py: `measure ops --fork-join`'s graph building and "timing" with torch.cuda and the replay faked,
#     with and without the stand-ins; checks the arms (forked, twin, slept, inline [, sleepn, spin, stream]), the
#     inline arm adding the side branch whole, and the node counts; writes two FORK_JOIN lines as run2.sh logs them;
#  2. table2.py on those two lines: two rows, each with an "inline - forked" column;
#  3. run2.sh: bash -n, and the check it makes of the tree (the stand-in switch in ops.py).
# PY (default python3) must import torch and the repository's own modules, as the CPU gate's python does.
# Last line "DRY OK" or "DRY FAIL: <step>"; exit 0 or 1.
set -u
WORK=${1:?WORK, an empty or earlier work directory} PY=${2:-python3}
RC=7a539624ec SPIKE=SPIKE_COMMIT
mkdir -p "$WORK" && cd "$WORK" || exit 1
fail() { echo "DRY FAIL: $1"; exit 1; }
if [ ! -d atom/.git ]; then
    git clone -q --no-checkout https://github.com/jgong5/ATOM.git atom || fail "clone"
fi
cd atom || fail "cd atom"
git fetch -q origin 6614/region-check task-6614 || fail "fetch"
git checkout -q --detach "$RC" || fail "checkout $RC"
mkdir -p "$WORK/spike" "$WORK/out"
for f in dry_fj.py table2.py run2.sh; do
    git show "$SPIKE:spike/region_overlap/$f" > "$WORK/spike/$f" || fail "read $f at $SPIKE"
done
echo "tree $(git rev-parse --short=10 HEAD), spike $SPIKE, python $($PY -c 'import sys, torch; print(sys.version.split()[0], torch.__version__)')"
PYTHONPATH="$WORK/atom" "$PY" -I "$WORK/spike/dry_fj.py" "$WORK/out" > "$WORK/dry_fj.log" 2>&1
rc=$?
grep -E "checks:|per region|side alone" "$WORK/dry_fj.log"
((rc == 0)) || { tail -20 "$WORK/dry_fj.log"; fail "dry_fj.py rc=$rc"; }
"$PY" -I "$WORK/spike/table2.py" "$WORK/out" | tee "$WORK/table2.txt"
rows=$(grep -cE '^1 \| [ab] \|' "$WORK/table2.txt")
[ "$rows" = 2 ] || fail "table2.py printed $rows rows, not 2"
bash -n "$WORK/spike/run2.sh" || fail "run2.sh syntax"
grep -q COMPASS_FORK_JOIN_STAND_INS "$WORK/atom/compass/engines/atom/bench/ops.py" || fail "no stand-in switch in ops.py"
echo "DRY OK"
