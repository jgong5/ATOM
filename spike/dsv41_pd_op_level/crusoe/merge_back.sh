#!/bin/bash
# merge_back.sh STORE UNITS BACK...: on AAC, inside a lease on STORE's node, the Crusoe P units' points of each BACK
# directory into STORE and each unit's out/ into UNITS/<unit> (a `compass fit ops` input). A BACK is one Crusoe job's
# packs as the owner syncs them to AAC, read in place: ~/agent_team/scratch/crusoe/p5384/back/<job>/, its
# <unit>.points.tar (about 350 MB each), control_check.txt and VERDICT. Only a BACK whose VERDICT reads KEEP (its
# control unit's times matched AAC's) is merged; one with no VERDICT yet, or DISCARD, is left as it is. The control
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
    case $verdict in
        KEEP*) echo "$b: $verdict" ;;
        DISCARD*) echo "$b: $verdict; nothing merged" && continue ;;
        "") echo "$b: no VERDICT yet; nothing merged" && continue ;;
        *) echo "$b: VERDICT reads '$verdict', neither KEEP nor DISCARD; nothing merged" && continue ;;
    esac
    for t in "$b"/*.points.tar; do
        [ -e "$t" ] || continue
        name=$(basename "$t" .points.tar)
        [ "$name" = "$CONTROL" ] && continue
        grep -q "^$name " "$LEDGER" && continue
        d=$(mktemp -d -p "$(dirname "$S")")
        if ! tar -C "$d" -xf "$t" 2> /dev/null; then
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
            if [ -e "$S/op_measurement/$(basename "$e")" ]; then
                held=$((held + 1))
                continue
            fi
            cp -a "$e" "$S/op_measurement/" && n=$((n + 1))
        done
        rm -rf "${UNITS:?}/$name" && mv "$d/out" "$UNITS/$name"
        echo "$name $n merged, $held already held, from $t" >> "$LEDGER"
        echo "$name: $n points merged, $held already held, out -> $UNITS/$name"
        rm -rf "$d"
    done
done
