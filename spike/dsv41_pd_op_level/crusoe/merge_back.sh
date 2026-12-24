#!/bin/bash
# merge_back.sh STORE UNITS POINTS_TAR...: on AAC, inside a lease on the store's node, each Crusoe unit's points into
# STORE (SD0 on 43, or SPU on 40) and its out/ into UNITS/<unit> (a `compass fit ops` input), once its run.json
# states the AAC units' platform (MI355X gfx950, PTL disabled, the image's stack, the pin's atom digest): a point
# under another key is not merged. An entry STORE already holds is left as it is. Prints each unit's count.
set -u
S=$1 UNITS=$2
shift 2
CHECK='import json, sys
r = json.load(open(sys.argv[1]))
got = {"device": sorted({(x["name"], x["arch"]) for x in r["device"]}), "ptl": r["ptl"], "stack": r["stack"],
       "atom": r["host_key"]["atom"]}
want = {"device": [("MI355X", "gfx950")], "ptl": "disabled",
        "stack": {"rocm": "7.2.4", "aiter": "22d5c7a45", "rccl": "2.27.7", "torch": "2.10.0+rocm7.2.4.git3d3aa833"},
        "atom": "60f13bf5c876e4e4c5ededb621b65a3c3208bf7fc5d8547f1a42d6ca21187d9a"}
sys.exit(0 if got == want else f"platform {got} is not the AAC units {want}")'
for t in "$@"; do
    name=$(basename "$t" .points.tar) d=$(mktemp -d)
    tar -C "$d" -xf "$t"
    if ! python3 -c "$CHECK" "$d/out/run.json"; then
        echo "$name: not merged"
        rm -rf "$d"
        continue
    fi
    n=0
    for e in "$d"/store/op_measurement/*; do
        [ -e "$S/op_measurement/$(basename "$e")" ] && continue
        cp -a "$e" "$S/op_measurement/" && n=$((n + 1))
    done
    rm -rf "${UNITS:?}/$name" && mkdir -p "$UNITS" && mv "$d/out" "$UNITS/$name"
    echo "$name: $n points merged, out -> $UNITS/$name"
    rm -rf "$d"
done
