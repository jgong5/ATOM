#!/bin/bash
# SPDX-License-Identifier: MIT
# fit_host.sh OUT TREE MODE [ENV=VAL...] : the P host law fit of DeepSeek-V4.1 Cell B (wuhuikx/LLM-Booster#752), as the law
# v2gA_h0bsq_r3kps's P host entry (token 78e61d86647c) was fitted: `compass fit host` from TREE over the cal + hi
# prefill records, their client runs, the stated hops, COMPASS_FIT_GRADED_ONLY=1 and every other COMPASS_FIT_* unset
# but the ENV=VAL arguments; MODE burst also passes cal's burst segments sd b40 b48 pb64 as --intake-burst-run, plain
# does not. CAL records only. Run inside a CPU container with the tree's Python deps (no GPU).
#   RUNS   the dir holding cal/ and hi/: each real/prefill (the record) and its point dirs (<point>/artifacts/client_run.json)
#   STORE  the base artifact store the fit starts from; copied to OUT/store, never written
#   EXPECT_ATOM_DIGEST  the tree's atom digest the fit must see (digest.py; default the 752/dev laws' 7d7bd41e...);
#                       set it empty to fit on a tree of another digest
#   CHOWN  optional uid:gid OUT is handed to at the end (a root container writing a user's dir)
# Out: OUT/{store,host,log,env.txt,DONE}; DONE = "rc=<rc> <s> s token=<the published entry's token>". Refuses an
# existing OUT. r3kps's P host entry: MODE burst with
#   COMPASS_FIT_HOST_QUEUE='8:prefill.E,prefill.W_pre,prefill.E_out;16:prefill.W_inputs,prefill.W_launch,prefill.W_post;4:dummy.E'
#   COMPASS_FIT_HOST_EQUAL_RUNS=prefill.E,prefill.W_pre,prefill.E_out,prefill.W_launch,prefill.W_post
#   COMPASS_FIT_DUMMY_LOOP=1 COMPASS_FIT_ADMIT_PARK=1 COMPASS_FIT_SAVE_POLL=1
# then graft_law.py --kind host_laws onto v2gA_h0bsq_r3k (README.md). Originally fit_host_q.sh (sha256 82c0c8f6...),
# whose paths are arguments here.
set -u
O=${1:?OUT}; FT=${2:?TREE}; MODE=${3:?MODE burst|plain}; shift 3
: "${RUNS:?RUNS: the dir holding cal/ and hi/}" "${STORE:?STORE: the base artifact store}"
abs() { realpath -m -s "$1"; }; O=$(abs "$O"); FT=$(abs "$FT"); RUNS=$(abs "$RUNS"); STORE=$(abs "$STORE")
case "$MODE" in burst|plain) ;; *) echo "refused: MODE $MODE is not burst or plain"; exit 1 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
CAL=$RUNS/cal; HI=$RUNS/hi
WANT=${EXPECT_ATOM_DIGEST-7d7bd41e399d309fca9acf621a4947589ca913d3dedde74b5bed2323f2d0f1c3}
d=$(cd "$FT" && python3 "$HERE/digest.py" atom atom/compass/run/__init__.py) || { echo "refused: no digest for $FT"; exit 1; }
[ -z "$WANT" ] || [ "$d" = "$WANT" ] || { echo "refused: $FT digest $d"; exit 1; }
[ -e "$O" ] && { echo "refused: $O exists"; exit 1; }
unset OMP_NUM_THREADS; for v in $(env | grep -o '^COMPASS_FIT_[A-Z_]*'); do unset $v; done; unset COMPASS_REPLAY_STALLS
for kv in "$@"; do export "$kv"; done
export PYTHONDONTWRITEBYTECODE=1 COMPASS_ACCEPT_JIT_BUILDS=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
RC=$CAL/real/prefill; RH=$HI/real/prefill; CR=(); BR=()
for p in sd sp b40 b48 pb64 c64:600 c32:600 c16:600 c8:600; do CR+=(--client-run $RC $CAL/$p/artifacts/client_run.json); done
for p in c256:900 c307:900; do CR+=(--client-run $RH $HI/$p/artifacts/client_run.json); done
[ "$MODE" = burst ] && for p in sd b40 b48 pb64; do BR+=(--intake-burst-run $RC $CAL/$p/artifacts/client_run.json); done
mkdir -p "$O"; cp -a "$STORE" "$O/store"
echo "T=$FT ($(cat $FT/.compass-commit 2>/dev/null || git -C $FT rev-parse HEAD)) MODE=$MODE ENV: $*" > $O/env.txt
cd /; t0=$SECONDS
COMPASS_FIT_GRADED_ONLY=1 nice -n 19 timeout 3600 $FT/scripts/compass/compass fit host $RC $RH "${CR[@]}" "${BR[@]}" \
  --stated-hop router_s=0.0015 --stated-hop kv_write_req_s=0.000106 --store $O/store --out $O/host > $O/log 2>&1
rc=$?
echo "rc=$rc $((SECONDS - t0)) s token=$(awk '/^published / {t = $NF} END {print t}' $O/log)" > $O/DONE
[ -n "${CHOWN:-}" ] && chown -R "$CHOWN" "$O" 2>/dev/null
cat $O/DONE
exit $rc
