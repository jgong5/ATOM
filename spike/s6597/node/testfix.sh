#!/bin/bash
# testfix.sh JOB CPUS: on gpu-43 under the lease of job JOB (pinned to CPUS), untimed, no prep or setup: prep's two
# pytest steps shown clean on the image, in one container xingjche_6597_tf<JOB> that mounts the node's spk/4921
# read-only and writes only its own output dir (node U/s6597/testfix_<JOB>, mounted at /tfout):
#   1. tree hpsnp0 (the snapshot 5d22db8ea6) as staged: its own test_kv_call_nic_ps.py and test_kv_notice_at_done.py,
#      expected to fail with "'Stage' object has no attribute '_tasks'" (the fault predates the ports);
#   2. tree hpsnp1 (7ac2c640b2) with the three fixed test files of task-6597-hpspeed 9041311b9e (~/agent_team/s6597/
#      testfix, bind-mounted read-only over the tree's) and the other ported tests: expected to pass;
#   3. tree hpsnp1's tests/compass/clock/ with prep's plugin checking `_due` against `_lbts` at every call, except on an
#      authority whose `_lbts` the test patched on the instance ("_lbts" in vars(self)), and without
#      test_a_message_handed_one_grant_late_is_a_step_over, an artefact of its own patch: it sets the instance's
#      `_lbts` one ulp up, which `_due`'s guard (a subclass's `_lbts` only) does not see; nothing outside that test
#      patches `_lbts`, and the guard's fix lands after tonight's timing (it changes hpsnp1's sha).
# Writes ~/agent_team/s6597/results/ident/testfix_<JOB>/ (pytest_hpsnp0.txt, pytest_hpsnp1.txt, pytest_clock_due.txt,
# summary.txt); the last summary line is TESTFIX_OK or TESTFIX_FAIL.
set -u
JOB=${1:?job} CPUS=${2:?cpus}
U=/media/NVME/var/tmp/$USER B=$U/spk/4921 S=/tmp/xingjche_spk SP=$U/spk H=$HOME/agent_team/s6597
IMG=${IMG:-localhost/xingjche_6597:aiter_c2f06e016} C=xingjche_6597_tf$JOB FIX=$H/testfix
O=$H/results/ident/testfix_$JOB W=$U/s6597/testfix_$JOB
rm -rf "$O" "$W"; mkdir -p "$O" "$W/plug" "$SP/empty_kfd"
(cd "$FIX" && md5sum test_kv_call_nic_ps.py test_kv_notice_at_done.py test_kv_stop_projection.py) > "$O/fix_md5.txt" || { echo "no $FIX"; exit 1; }
cat > "$W/plug/ident_due_check.py" << 'PY'
"""A pytest plugin (testfix.sh): `ClockAuthority._due(i, n)` checked against ``n < _lbts(i)`` at every call, except on
an authority whose `_lbts` the test patched on the instance (counted apart)."""
from atom.compass.clock.authority import ClockAuthority

_due = ClockAuthority._due
CALLS = [0, 0]


def _checked(self, i, n):
    due = _due(self, i, n)
    if "_lbts" in vars(self):
        CALLS[1] += 1
        return due
    assert due == (n < self._lbts(i)), (i, n, due)
    CALLS[0] += 1
    return due


ClockAuthority._due = _checked


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"ident_due_check: {CALLS[0]} _due calls checked against _lbts, {CALLS[1]} on a patched _lbts not checked")
PY
podman rm -f "$C" > /dev/null 2>&1
T0=$S/4921/tree/hpsnp0/ATOM T1=$S/4921/tree/hpsnp1/ATOM
m=(); for f in test_kv_call_nic_ps.py test_kv_notice_at_done.py test_kv_stop_projection.py; do m+=(-v "$FIX/$f:$T1/tests/compass/$f:ro"); done
taskset -c "$CPUS" timeout 2400 podman run --rm --name "$C" --memory 64g --entrypoint bash -v "$B:$S/4921:ro" -v "$W:/tfout" \
  -v "$SP/empty_kfd:/sys/class/kfd:ro" "${m[@]}" -e PYTHONDONTWRITEBYTECODE=1 "$IMG" -c "git config --global --add safe.directory '*'
cd $T0 && PYTHONPATH=$T0 python3 -m pytest -q -p no:cacheprovider tests/compass/test_kv_call_nic_ps.py tests/compass/test_kv_notice_at_done.py > /tfout/p0.txt 2>&1; echo rc0=\$?
cd $T1 && PYTHONPATH=$T1 python3 -m pytest -q -p no:cacheprovider tests/compass/test_run_metrics.py tests/compass/test_one_blas_thread.py \
  tests/compass/test_kv_stop_projection.py tests/compass/clock/test_grant_scan.py tests/compass/test_offload_shell_reports.py \
  tests/compass/test_pp_frames_retire.py tests/compass/test_kv_call_nic_ps.py tests/compass/test_kv_notice_at_done.py > /tfout/p1.txt 2>&1; echo rc1=\$?
cd $T1 && PYTHONPATH=$T1:/tfout/plug python3 -m pytest -q -p no:cacheprovider -p ident_due_check tests/compass/clock/ \
  -k 'not test_a_message_handed_one_grant_late_is_a_step_over' > /tfout/p2.txt 2>&1; echo rc2=\$?" > "$O/rc.txt" 2>&1
cp "$W/p0.txt" "$O/pytest_hpsnp0.txt"; cp "$W/p1.txt" "$O/pytest_hpsnp1.txt"; cp "$W/p2.txt" "$O/pytest_clock_due.txt"
podman rm -f "$C" > /dev/null 2>&1; rm -rf "$W"
n0=$(grep -c "has no attribute '_tasks'" "$O/pytest_hpsnp0.txt" 2> /dev/null)
nd=$(sed -n 's/.*ident_due_check: \([0-9]*\) _due calls checked.*/\1/p' "$O/pytest_clock_due.txt" | tail -1)
{
  echo "hpsnp0 (snapshot, own tests): $(grep rc0 "$O/rc.txt") $(tail -1 "$O/pytest_hpsnp0.txt" 2> /dev/null); lines naming the missing _tasks: ${n0:-0}"
  echo "hpsnp1 (fixed tests): $(grep rc1 "$O/rc.txt") $(tail -1 "$O/pytest_hpsnp1.txt" 2> /dev/null)"
  echo "hpsnp1 clock tests, _due checked: $(grep rc2 "$O/rc.txt") $(grep ident_due_check "$O/pytest_clock_due.txt" | tail -1) $(tail -1 "$O/pytest_clock_due.txt" 2> /dev/null)"
  echo "deselected: test_a_message_handed_one_grant_late_is_a_step_over (both params), an artefact of its own instance patch of _lbts"
  if [ "${n0:-0}" -gt 0 ] && grep -q "rc1=0" "$O/rc.txt" && grep -q "rc2=0" "$O/rc.txt" && [ "${nd:-0}" -gt 0 ]; then
    echo "TESTFIX_OK: the snapshot's own tests fail on _tasks; with the fake fixed the ported tests pass; the clock tests pass with _due checked"
  else echo "TESTFIX_FAIL (see the pytest files)"; fi
} > "$O/summary.txt"
cat "$O/summary.txt"
