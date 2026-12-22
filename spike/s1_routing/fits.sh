#!/bin/bash
# fits.sh: inside a GPU-less container (ctr.sh, no ROCR) on a CPU-only lease's node: the side pair's four laws
# by pair/fit.sh from s1.json's `fits` over OUT's records, its point files named with _ for each : (rec.sh), into
# STORE; then the c512 record's Mooncake Store entry (tools/store_entry.py) into OUT/fits/c512/. Log OUT/fit.log.
# The fits run on the search's checkout, task-5332's head with one local commit that prices a DP dummy's decoder
# tail at its group's running_bs, as ATOM runs it (the head's provider prices it at one request and refuses the
# P records' dummies); its ATOM digest is the records'.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333-sim@fa94b8ff39/ATOM OUT=$H/agent_team/5333/pair STORE=$H/agent_team/5333/store
F2=$T/scripts/compass/pair/fit_2node.sh
sed -e "s/f\"jit_{point}.txt\"/f\"jit_{point.replace(':', '_')}.txt\"/" \
    -e "s/out \/ record \/ point \/ \"artifacts\"/out \/ record \/ point.replace(':', '_') \/ \"artifacts\"/" \
    "$T/scripts/compass/pair/fit.sh" > "$F2"
grep -qF "jit_{point.replace(':', '_')}.txt" "$F2" && grep -qF "point.replace(':', '_') / \"artifacts\"" "$F2" ||
    { echo "fits: fit_2node.sh: the patch did not apply"; exit 1; }
# The image's untracked aiter JIT cache refuses every law's publish (the complete case's fitL.sh).
(cd /app/aiter-test && f=$(git rev-parse --git-path info/exclude) && mkdir -p "$(dirname "$f")" &&
    { grep -qxF aiter/jit/flydsl_cache/ "$f" || echo aiter/jit/flydsl_cache/ >> "$f"; })
[ "$(git -C /app/aiter-test status --porcelain | wc -l)" = 0 ] || { echo "fits: aiter is dirty: every publish would refuse"; exit 1; }
cd / && MODEL=/models/dsv41 STORE=$STORE PYTHONPATH=$T bash "$F2" "$OUT" "$K/s1.json" > "$OUT/fit.log" 2>&1
rc=$?
echo "fits: fit.sh rc=$rc"
# The side pair entry: the four laws' tokens and s1.json's run switches (IRSW4's, less the NIC and Store-owner
# fabric terms, which need a topology of the deployment and the fabric's parameters, both pit2's).
tok() { sed -n 's/^rc=0 .* token=//p' "$OUT/fit/$1/DONE"; }
if [ $rc = 0 ]; then
    PYTHONPATH=$T python3 "$T/scripts/compass/pair/write_pair.py" "$OUT" "$K/s1.json" "$STORE" \
        "$(tok prefill/steps)" "$(tok prefill/host)" "$(tok decode/steps)" "$(tok decode/host)" >> "$OUT/fit.log" 2>&1
    rc=$?
    echo "fits: pair entry rc=$rc"
fi
mkdir -p "$OUT/fits/c512"
PYTHONPATH=$T python3 "$K/tools/store_entry.py" "$OUT/fits/c512/mooncake_store_entry.json" "$OUT/c512/real" $((512 << 29)) \
    > "$OUT/fits/c512/store_entry.txt" 2>&1
echo "fits: store entry rc=$?"
exit $rc
