#!/bin/bash
# run_job.sh: inside one 8-card job on one MI355X node, every unit of P5384/units/: the control unit
# (c128_r1_prefill_s0, which AAC measured) on card 0 while cards 1 to 7 run the others, each card its share one
# after another (units in name order, card k the k-th of every 8: card 0's share waits for the control). When the
# control ends, check_control.py compares its times with AAC's: PASS lets card 0 run its share too; FAIL stops every
# unit and discards their points. At the end every points tar, the verdict and the logs go to BACK.
# Needs P5384 (this folder), WEIGHTS, WORK (node-local, >= 20 GB free), TREE_TAR, BACK; optional UUIDS (8 GPU-<hex>
# comma-separated; default every card the node's sysfs lists, in that order), RUNTIME.
set -u
: "${P5384:?}" "${WEIGHTS:?}" "${WORK:?}" "${TREE_TAR:?}" "${BACK:?}"
IMG=docker.io/rocm/atom-dev@sha256:b1dba76e168983ee538bb6aecd7275efdc020dc33638750b3f577c64321bd788
RUNTIME=${RUNTIME:-docker}
export P5384 WEIGHTS WORK TREE_TAR RUNTIME
mkdir -p "$WORK/cache/flydsl" "$WORK/logs" "$BACK"
exec > >(tee -a "$WORK/logs/job.log") 2>&1
log() { echo "$(date -u +%FT%TZ) job: $*"; }
if [ -z "${UUIDS:-}" ]; then
    UUIDS=$(for f in /sys/class/drm/card*/device/unique_id; do u=$(cat "$f"); u=${u#0x}; printf 'GPU-%s\n' "$(printf '%16s' "$u" | tr ' ' 0)"; done | sort -u | paste -sd,)
fi
IFS=, read -ra U <<< "$UUIDS"
((${#U[@]} >= 8)) || { log "8 cards needed, found ${#U[@]}: $UUIDS"; exit 2; }
log "cards: ${U[*]}"
$RUNTIME pull -q "$IMG" > /dev/null || { log "pull failed"; exit 2; }
# the image's FlyDSL builds seed the shared cache the units mount
if [ ! -e "$WORK/cache/flydsl/.seeded" ]; then
    $RUNTIME run --rm -v "$WORK/cache/flydsl:/seed" --entrypoint bash "$IMG" \
        -c 'cp -a /app/aiter-test/aiter/jit/flydsl_cache/. /seed/ 2> /dev/null; touch /seed/.seeded'
fi
ls "$P5384"/units/*.tar | grep -v '/c128_r1_prefill_s0\.tar$' > "$WORK/queue.txt"
log "$(wc -l < "$WORK/queue.txt") units beside the control"
share() {  # share K: card K's units, one after another
    sed -n "$(($1 + 1))~8p" "$WORK/queue.txt" | while read -r t; do
        [ -e "$WORK/STOP" ] && break
        n=$(basename "$t" .tar)
        bash "$P5384/run_unit.sh" "$t" "${U[$1]}" > "$WORK/logs/$n.log" 2>&1
        rc=$?
        log "card $1: $n rc=$rc $(tail -1 "$WORK/logs/$n.log")"
        [ $rc = 0 ] && cp "$WORK/$n.points.tar" "$BACK/"
    done
}
pids=()
for k in 1 2 3 4 5 6 7; do share $k & pids+=($!); done
log "control on card 0"
bash "$P5384/run_unit.sh" "$P5384/units/c128_r1_prefill_s0.tar" "${U[0]}" > "$WORK/logs/control.log" 2>&1
log "control rc=$? $(tail -1 "$WORK/logs/control.log")"
$RUNTIME run --rm -v "$P5384:/p" -v "$WORK:/work" --entrypoint python3 "$IMG" /p/check_control.py \
    /p/control_ref_ops.jsonl.gz /work/c128_r1_prefill_s0.points.tar > "$WORK/logs/control_check.txt" 2>&1
verdict=$?
cat "$WORK/logs/control_check.txt"
cp "$WORK/logs/control_check.txt" "$BACK/"
[ -e "$WORK/c128_r1_prefill_s0.points.tar" ] && cp "$WORK/c128_r1_prefill_s0.points.tar" "$BACK/"
if [ $verdict != 0 ]; then
    log "control FAILED (check exit $verdict): stopping every unit, discarding their points"
    touch "$WORK/STOP"
    for c in $($RUNTIME ps --format '{{.Names}}' | grep '^p5384_'); do $RUNTIME kill "$c" > /dev/null; done
    wait "${pids[@]}"
    rm -f "$BACK"/*.points.tar "$WORK"/*.points.tar
    [ -e "$WORK/c128_r1_prefill_s0.points.tar" ] || true
    echo "DISCARD: control check exit $verdict" > "$BACK/VERDICT"
    cp "$WORK/logs/"*.log "$BACK/" 2> /dev/null
    exit 1
fi
log "control PASSED: card 0 takes its share"
share 0
wait "${pids[@]}"
echo "KEEP: control passed; $(ls "$BACK"/*.points.tar | wc -l) points tars" > "$BACK/VERDICT"
cp "$WORK/logs/"*.log "$BACK/" 2> /dev/null
log "done: $(cat "$BACK/VERDICT")"
