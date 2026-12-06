#!/bin/bash
# SPDX-License-Identifier: MIT
# fit_steps.sh OUT TREE [ENV=VAL...] : the P step law fit of DeepSeek-V4.1 Cell B (wuhuikx/LLM-Booster#752), as the law
# v2gA_h0bsq_r3kpsC's P step entry (token 1ef15307edea) was fitted: `compass fit steps --backend step-linear --form
# history` from TREE over the cal + hi prefill records, their client runs and cal's ladders (ldl, ldl2), with
# --cold-peer-rows --peer-share --keep-peer-tail and COMPASS_PREFILL_LABEL=record COMPASS_FIT_GRADED_ONLY=1
# COMPASS_FIT_MOE_FOLDS=covered COMPASS_FIT_PREFILL_SEQS_HINGE=12, every other COMPASS_FIT_* unset but the ENV=VAL
# arguments. With COMPASS_FIT_COPY_CONTENTION=load among them, caladdps c307:900 goes in as --contention-run (priced
# by the copy-contention fit only, never by the law). CAL records only. Run inside a CPU container (no GPU).
#   RUNS   the dir holding cal/, hi/ and caladdps/: each real/prefill and its point dirs
#   STORE  the base artifact store the fit starts from; copied to OUT/store, never written
#   MODEL  the model dir `--model` names (default /models/dsv41, the DeepSeek-V4.1 checkpoint the law is keyed by)
#   CHOWN  optional uid:gid OUT is handed to at the end
# Out: OUT/{store,steps,log,env.txt,DONE}; DONE = "rc=<rc> token=<the published entry's token>". Refuses an existing
# OUT. r3kpsC's P step entry: TREE the snapshot of 07db70f49, ENV COMPASS_FIT_COPY_CONTENTION=load, then graft_law.py
# --kind step_linear_law onto v2gA_h0bsq_r3kps (README.md). Originally c2fix_f2p's fit_f2p.sh (sha256 c0ded746...),
# whose paths are arguments here.
set -u
O=${1:?OUT}; FT=${2:?TREE}; shift 2
: "${RUNS:?RUNS: the dir holding cal/, hi/ and caladdps/}" "${STORE:?STORE: the base artifact store}"
abs() { realpath -m -s "$1"; }; O=$(abs "$O"); FT=$(abs "$FT"); RUNS=$(abs "$RUNS"); STORE=$(abs "$STORE")
MODEL=${MODEL:-/models/dsv41}; R=$RUNS
[ -d "$FT" ] || { echo "refused: no $FT"; exit 1; }
[ -e "$O" ] && { echo "refused: $O exists"; exit 1; }
mkdir -p "$O"; cp -a "$STORE" "$O/store"; cd /
unset OMP_NUM_THREADS; for v in $(env | grep -o '^COMPASS_FIT_[A-Z_]*'); do unset $v; done; unset COMPASS_REPLAY_STALLS COMPASS_COPY_CONTENTION
export PYTHONPATH=$FT PYTHONDONTWRITEBYTECODE=1 COMPASS_ACCEPT_JIT_BUILDS=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  COMPASS_PREFILL_LABEL=record COMPASS_FIT_GRADED_ONLY=1 COMPASS_FIT_MOE_FOLDS=covered COMPASS_FIT_PREFILL_SEQS_HINGE=12
for e in "$@"; do export "$e"; done
C=$R/cal/real/prefill; H=$R/hi/real/prefill; A=$R/caladdps/real/prefill; CR=()
for p in sd sp b40 b48 pb64 c64:600 c32:600 c16:600 c8:600; do CR+=(--client-run $C $R/cal/$p/artifacts/client_run.json); done
for p in c256:900 c307:900; do CR+=(--client-run $H $R/hi/$p/artifacts/client_run.json); done
for p in ldl ldl2; do CR+=(--ladder-run $C $R/cal/$p/artifacts/client_run.json 64); done
[ -n "${COMPASS_FIT_COPY_CONTENTION:-}" ] && CR+=(--contention-run $A $R/caladdps/c307:900/artifacts/client_run.json)
echo "FT=$FT ($(cat $FT/.compass-commit)) env: $(env | grep -E '^COMPASS_' | sort | tr '\n' ' ')" > $O/env.txt
nice -n 19 python3 -P -c 'import sys; from atom.compass.cli import main; main(sys.argv[1:])' fit steps --backend step-linear \
  --form history --model $MODEL --cold-peer-rows $C $H "${CR[@]}" --peer-share --keep-peer-tail --store $O/store \
  --out $O/steps > $O/log 2>&1
rc=$?
echo "rc=$rc token=$(awk '/^published / {t = $NF} END {print t}' $O/log)" | tee $O/DONE
[ -n "${CHOWN:-}" ] && chown -R "$CHOWN" "$O" 2>/dev/null
exit $rc
