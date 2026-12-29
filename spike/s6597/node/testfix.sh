#!/bin/bash
# testfix.sh JOB CPUS: on gpu-43 under the lease of job JOB (pinned to CPUS), untimed, no prep or setup: the KV tests'
# fake-Stage fix (task-6597-hpspeed 9041311b9e, tests only) shown on the image, in one container xingjche_6597_tf<JOB>:
#   1. tree hpsnp0 (the snapshot 5d22db8ea6) as staged: its own test_kv_call_nic_ps.py and test_kv_notice_at_done.py,
#      expected to fail with "'Stage' object has no attribute '_tasks'" (the fault predates the ports);
#   2. tree hpsnp1 (7ac2c640b2) with the three fixed test files (~/agent_team/s6597/testfix, bind-mounted read-only
#      over the tree's) and the other ported tests: expected to pass.
# Writes ~/agent_team/s6597/results/ident/testfix_<JOB>/ (pytest_hpsnp0.txt, pytest_hpsnp1.txt, summary.txt).
set -u
JOB=${1:?job} CPUS=${2:?cpus}
B=/media/NVME/var/tmp/$USER/spk/4921 S=/tmp/xingjche_spk SP=/media/NVME/var/tmp/$USER/spk H=$HOME/agent_team/s6597
IMG=${IMG:-localhost/xingjche_6597:aiter_c2f06e016} C=xingjche_6597_tf$JOB FIX=$H/testfix
O=$H/results/ident/testfix_$JOB; rm -rf "$O"; mkdir -p "$O" "$SP/empty_kfd"
T0=$S/4921/tree/hpsnp0/ATOM T1=$S/4921/tree/hpsnp1/ATOM
(cd "$FIX" && md5sum test_kv_call_nic_ps.py test_kv_notice_at_done.py test_kv_stop_projection.py) > "$O/fix_md5.txt" || { echo "no $FIX"; exit 1; }
podman rm -f "$C" > /dev/null 2>&1
m=(); for f in test_kv_call_nic_ps.py test_kv_notice_at_done.py test_kv_stop_projection.py; do m+=(-v "$FIX/$f:$T1/tests/compass/$f:ro"); done
taskset -c "$CPUS" timeout 2400 podman run --rm --name "$C" --memory 64g --entrypoint bash -v "$B:$S/4921" -v "$SP/empty_kfd:/sys/class/kfd:ro" \
  "${m[@]}" -e PYTHONDONTWRITEBYTECODE=1 "$IMG" -c "git config --global --add safe.directory '*'
cd $T0 && PYTHONPATH=$T0 python3 -m pytest -q -p no:cacheprovider tests/compass/test_kv_call_nic_ps.py tests/compass/test_kv_notice_at_done.py > /tmp/p0.txt 2>&1; echo rc0=\$?
cd $T1 && PYTHONPATH=$T1 python3 -m pytest -q -p no:cacheprovider tests/compass/test_run_metrics.py tests/compass/test_one_blas_thread.py \
  tests/compass/test_kv_stop_projection.py tests/compass/clock/test_grant_scan.py tests/compass/test_offload_shell_reports.py \
  tests/compass/test_pp_frames_retire.py tests/compass/test_kv_call_nic_ps.py tests/compass/test_kv_notice_at_done.py > /tmp/p1.txt 2>&1; echo rc1=\$?
cat /tmp/p0.txt > $S/4921/.tf0_$JOB; cat /tmp/p1.txt > $S/4921/.tf1_$JOB" > "$O/rc.txt" 2>&1
mv "$B/.tf0_$JOB" "$O/pytest_hpsnp0.txt" 2> /dev/null; mv "$B/.tf1_$JOB" "$O/pytest_hpsnp1.txt" 2> /dev/null
podman rm -f "$C" > /dev/null 2>&1
n0=$(grep -c "has no attribute '_tasks'" "$O/pytest_hpsnp0.txt" 2> /dev/null)
{
  echo "hpsnp0 (snapshot, own tests): $(grep rc0 "$O/rc.txt") $(tail -1 "$O/pytest_hpsnp0.txt" 2> /dev/null); lines naming the missing _tasks: ${n0:-0}"
  echo "hpsnp1 (fixed tests): $(grep rc1 "$O/rc.txt") $(tail -1 "$O/pytest_hpsnp1.txt" 2> /dev/null)"
  if [ "${n0:-0}" -gt 0 ] && grep -q "rc1=0" "$O/rc.txt"; then echo "TESTFIX_OK: the snapshot's own tests fail on _tasks; with the fake fixed the ported tests pass"
  else echo "TESTFIX_FAIL (see the pytest files)"; fi
} > "$O/summary.txt"
cat "$O/summary.txt"
