#!/bin/bash
# fits4.sh: fits.sh's D step fit again, beside fit3's, its held-out fold refits in parallel: on the fit checkout,
# the search checkout plus one local commit that runs them in FIT_FOLD_JOBS forked processes, each refit unchanged.
# Into OUT4 (the records linked from OUT, the three fits fit3 kept copied in, their commands naming OUT4's records,
# so fit.sh refits only D's steps),
# publishing into STORE; whichever of the two ends first gives the D step law. Log: OUT4/fit.log.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333-fit@d3ac9b8005/ATOM OUT=$H/agent_team/5333/pair OUT4=$H/agent_team/5333/pair4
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
cd / && FIT_FOLD_JOBS=${FIT_FOLD_JOBS:-4} MODEL=/models/dsv41 STORE=$STORE PYTHONPATH=$T \
    bash "$F2" "$OUT4" "$K/s1.json" > "$OUT4/fit.log" 2>&1
echo "fits4: fit.sh rc=$?"
