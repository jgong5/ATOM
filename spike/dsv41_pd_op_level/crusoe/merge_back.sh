#!/bin/bash
# merge_back.sh STORE UNITS BACK...: on AAC, inside a lease on STORE's node, the Crusoe P units' points of each BACK
# directory into STORE and each unit's out/ into UNITS/<unit> (a `compass fit ops` input). A BACK is one Crusoe job's
# packs as the owner syncs them to AAC, read in place: ~/agent_team/scratch/crusoe/p5384/back/<job>/, its
# <unit>.points.tar (about 350 MB each), control_check.txt and VERDICT. A BACK is merged once its control unit's
# times matched AAC's: its VERDICT reads KEEP, or, before run_job.sh writes VERDICT at the job's end, its
# control_check.txt ends PASS (the job's outcome is fixed once its control passed). One with neither, or whose
# VERDICT reads DISCARD, is left as it is. The control
# unit's own tar (CONTROL) is never merged, as AAC holds its points. A unit is merged once its run.json states the AAC
# units' platform (MI355X gfx950, PTL disabled, the image's stack, the pin's atom digest): a point under another key
# is not merged, and one STORE already holds is left as it is. Each merged tar is noted in UNITS/merged.txt and
# skipped after, so the script runs again as packs arrive. Prints each unit's count.
set -u
S=$1 UNITS=$2
shift 2
CONTROL=c128_r1_prefill_s0
LEDGER=$UNITS/merged.txt
CHECK='import json, sys
r = json.load(open(sys.argv[1]))
got = {"device": sorted({(x["name"], x["arch"]) for x in r["device"]}), "ptl": r["ptl"], "stack": r["stack"],
       "atom": r["host_key"]["atom"]}
want = {"device": [("MI355X", "gfx950")], "ptl": "disabled",
        "stack": {"rocm": "7.2.4", "aiter": "22d5c7a45", "rccl": "2.27.7", "torch": "2.10.0+rocm7.2.4.git3d3aa833"},
        "atom": "60f13bf5c876e4e4c5ededb621b65a3c3208bf7fc5d8547f1a42d6ca21187d9a"}
sys.exit(0 if got == want else f"platform {got} is not the AAC units {want}")'
mkdir -p "$UNITS" && touch "$LEDGER"
for b in "$@"; do
    verdict=$(head -1 "$b/VERDICT" 2> /dev/null)
    control=$(tail -1 "$b/control_check.txt" 2> /dev/null)
    case $verdict in
        KEEP*) echo "$b: $verdict" ;;
        DISCARD*) echo "$b: $verdict; nothing merged" && continue ;;
        "")
            if [ "$control" != PASS ]; then
                echo "$b: no VERDICT yet and control_check.txt ends '${control:-(none)}', not PASS; nothing merged"
                continue
            fi
            echo "$b: no VERDICT yet; control_check.txt ends PASS"
            ;;
        *) echo "$b: VERDICT reads '$verdict', neither KEEP nor DISCARD; nothing merged" && continue ;;
    esac
    for t in "$b"/*.points.tar; do
        [ -e "$t" ] || continue
        name=$(basename "$t" .points.tar)
        [ "$name" = "$CONTROL" ] && continue
        grep -q "^$name " "$LEDGER" && continue
        # a pack still syncing: written in the last 2 minutes, or short of unit.log, the member unit_in.sh packs last
        if [ -n "$(find "$t" -mmin -2)" ] || [ "$(tar -tf "$t" 2> /dev/null | tail -1)" != unit.log ]; then
            echo "$name: tar incomplete (still syncing?); not merged"
            continue
        fi
        d=$(mktemp -d -p "$(dirname "$S")")
        if ! tar --no-same-owner -C "$d" -xf "$t" 2> /dev/null; then
            echo "$name: tar unreadable (still syncing?); not merged"
            rm -rf "$d"
            continue
        fi
        if ! python3 -c "$CHECK" "$d/out/run.json"; then
            echo "$name: not merged"
            rm -rf "$d"
            continue
        fi
        n=0 held=0
        for e in "$d"/store/op_measurement/*; do
            [ -e "$e" ] || continue
            if [ -e "$S/op_measurement/${e##*/}" ]; then
                held=$((held + 1))
            else
                echo "${e##*/}"
                n=$((n + 1))
            fi
        done > "$d/new"
        if ! (cd "$d/store/op_measurement" && xargs -r -a "$d/new" cp -a -t "$S/op_measurement/"); then
            echo "$name: copy into $S failed; not noted as merged"
            rm -rf "$d"
            continue
        fi
        rm -rf "${UNITS:?}/$name" && mv "$d/out" "$UNITS/$name"
        echo "$name $n merged, $held already held, from $t" >> "$LEDGER"
        echo "$name: $n points merged, $held already held, out -> $UNITS/$name"
        rm -rf "$d"
    done
done
