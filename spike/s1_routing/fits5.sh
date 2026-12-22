#!/bin/bash
# fits5.sh: fits4.sh, its per-run held-out laws in parallel too (the fit checkout's second local commit), so the D
# step fit's twelve leave-one-run-out fits, and its draft law's, each run in a forked process, each fit unchanged.
# Into OUT4, pair5 here (the records linked from OUT, the three fits fit3 kept copied in, their commands naming OUT4's records,
# so fit.sh refits only D's steps),
# publishing into STORE; whichever of the two ends first gives the D step law. Log: OUT4/fit.log.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333-fit@7ae4ee3540/ATOM OUT=$H/agent_team/5333/pair OUT4=$H/agent_team/5333/pair5
STORE=$H/agent_team/5333/store
mkdir -p "$OUT4/fit/prefill" "$OUT4/fit/decode"
for r in cal sd2 load c512; do [ -e "$OUT4/$r" ] || ln -s "$OUT/$r" "$OUT4/$r"; done
# fit.sh keeps a fit only where its command is this run's, which names OUT4's records: the copies name them so.
for f in prefill/host prefill/steps decode/host; do
    [ -d "$OUT4/fit/$f" ] || { cp -r "$OUT/fit/$f" "$OUT4/fit/$f" && sed -i "s#$OUT/#$OUT4/#g" "$OUT4/fit/$f/argv.txt"; }
done
F2=$T/scripts/compass/pair/fit_2node.sh
sed -e "s/f\"jit_{point}.txt\"/f\"jit_{point.replace(':', '_')}.txt\"/" \
    -e "s/out \/ record \/ point \/ \"artifacts\"/out \/ record \/ point.replace(':', '_') \/ \"artifacts\"/" \
    "$T/scripts/compass/pair/fit.sh" > "$F2"
(cd /app/aiter-test && f=$(git rev-parse --git-path info/exclude) && mkdir -p "$(dirname "$f")" &&
    { grep -qxF aiter/jit/flydsl_cache/ "$f" || echo aiter/jit/flydsl_cache/ >> "$f"; })
cd / && FIT_FOLD_JOBS=${FIT_FOLD_JOBS:-12} OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MODEL=/models/dsv41 STORE=$STORE PYTHONPATH=$T \
    bash "$F2" "$OUT4" "$K/s1.json" > "$OUT4/fit.log" 2>&1
echo "fits5: fit.sh rc=$?"
