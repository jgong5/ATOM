#!/bin/bash
# unit_in.sh UNIT: inside the pinned image (run_unit.sh starts it), one of #5384's P measure-ops units on its card
# (ROCR_VISIBLE_DEVICES, by UUID): `compass measure ops --plan UNIT/plan` into UNIT/store and UNIT/out under P's
# arguments (args.sh: DEPA2), mono off, --enforce-eager --level 0 --max-model-len 1048576, as #5384's AAC units ran;
# stopped as its round 2 begins (round 1, the record's own points, published), then the points packed to
# UNIT.points.tar beside UNIT (out/, store/op_measurement/, unit.log). Exit 0 only with round 1 published.
set -u
U=${1%/} T=/work/tree/ATOM
: "${ROCR_VISIBLE_DEVICES:?ROCR_VISIBLE_DEVICES: GPU-<16 hex> of the unit card}"
# rocm-smi from eight containers at once (--ipc host) segfaults (-11, its /rocm_smi_renderD* mutex): every call here and
# in compass goes through a wrapper that serializes them over the node (WORK's lock) and retries a crash up to 5 times
REAL=$(command -v rocm-smi)
mkdir -p /work/bin
cat > "/work/bin/rocm-smi.$$" << EOF
#!/bin/bash
for i in 1 2 3 4 5; do
    flock /work/rocm-smi.lock "$REAL" "\$@" > /tmp/rsmi.\$\$.out 2> /tmp/rsmi.\$\$.err
    rc=\$?
    ((rc < 128)) && break
    sleep 2
done
cat /tmp/rsmi.\$\$.out
cat /tmp/rsmi.\$\$.err >&2
rm -f /tmp/rsmi.\$\$.out /tmp/rsmi.\$\$.err
exit \$rc
EOF
chmod +x "/work/bin/rocm-smi.$$" && mv -f "/work/bin/rocm-smi.$$" /work/bin/rocm-smi
export PATH=/work/bin:$PATH
G=""
for i in 1 2 3 4 5; do
    G=$(rocm-smi --showuniqueid | python3 -c '
import re, sys
u = sys.argv[1].removeprefix("GPU-").lower().lstrip("0")
for m in re.finditer(r"GPU\[(\d+)\].*?Unique ID: (?:0x)?([0-9a-fA-F]+)", sys.stdin.read()):
    if m[2].lower().lstrip("0") == u:
        print(m[1])
        break' "$ROCR_VISIBLE_DEVICES")
    [ -n "$G" ] && break
    sleep 5
done
[ -n "$G" ] || { echo "no rocm-smi GPU holds unique id $ROCR_VISIBLE_DEVICES"; exit 3; }
. "$T/spike/dsv41_pd_op_level/args.sh"
side_args P
export PYTHONPATH=$T AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=0
LOG=$U/unit.log
echo "$(date -u +%FT%TZ) unit $(basename "$U") on rocm-smi GPU $G ($ROCR_VISIBLE_DEVICES)" | tee "$LOG"
cd /
"$T/scripts/compass/compass" measure ops --plan "$U/plan" --llc-mib 256 --gpu "$G" --store "$U/store" --out "$U/out" -- \
    --model /models/dsv41 "${ARGS[@]}" --enforce-eager --level 0 --max-model-len 1048576 >> "$LOG" 2>&1 &
pid=$!
while kill -0 $pid 2> /dev/null; do
    sleep 20
    if grep -q '^round 2:' "$LOG"; then
        echo "$(date -u +%FT%TZ) round 1 published: stopping" | tee -a "$LOG"
        pkill -TERM -f "measure ops"
        sleep 30
        pkill -KILL -f "measure ops"
        break
    fi
done
wait $pid 2> /dev/null
grep -E '^round [0-9]+:' "$LOG"
[ -s "$U/out/round1/ops.jsonl" ] || { echo "round 1 not published; see $LOG"; exit 4; }
tar -C "$U" -cf "$U.points.tar" out store/op_measurement unit.log
echo "$(date -u +%FT%TZ) $(basename "$U"): $(wc -l < "$U/out/round1/ops.jsonl") points measured -> $U.points.tar ($(du -h "$U.points.tar" | cut -f1))"
