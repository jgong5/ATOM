#!/bin/bash
# refitd.sh CPUS: on mi355-gpu-43 inside a CPU-only agp lease of ours, D's price list refit at the tree T,
# whose ports (#5213, #5276) differ from fit C's tree: the store SD0, hard links of #5075's fit C store SC
# less its price list (a fit at the price list's key refuses one held there), then `compass fit ops` over
# fit C's units, every #5075 r1/units/* holding a round (#5075's fit_C.log lists the same 121), in a
# GPU-less container pinned to CPUS. Out: M/r0/fitD and its log; last line "refitd done rc=<rc>".
set -u
CPUS=$1
: "${T:?T, the tree}"
B=$(cd "$(dirname "$0")" && pwd)
N5=/media/NVME/var/tmp/$USER/5075 M=/media/NVME/var/tmp/$USER/5384
mkdir -p "$M/r0" "$M/logs"
exec >> "$M/logs/refitd.log" 2>&1
echo "$(date -u +%FT%TZ) refitd start, tree $T"
if [ ! -d "$M/SD0" ]; then
    cp -al "$N5/SC" "$M/SD0.part" && rm -rf "${M:?}/SD0.part/price_list" && mv "$M/SD0.part" "$M/SD0" ||
        { echo "refitd done rc=90"; exit 90; }
fi
units=()
for d in "$N5"/r1/units/*/; do
    ls "$d" | grep -q '^round' && units+=("${d%/}")
done
echo "${#units[@]} units; SD0 price lists: $(ls "$M/SD0/price_list" 2> /dev/null | wc -l)"
RO=$N5/r1/units bash "$B/ctr.sh" xingjche_5384_fit "$CPUS" > "$M/logs/ctr_fit.log" 2>&1 || { echo "refitd done rc=91"; exit 91; }
podman exec -w / -e PYTHONPATH="$T" -e N5="$N5" xingjche_5384_fit nice -n 10 "$T/scripts/compass/compass" fit ops \
    --store "$M/SD0" --out "$M/r0/fitD" "${units[@]}" > "$M/r0/fitD.log" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) fit ops rc=$rc: $(tail -2 "$M/r0/fitD.log" | tr '\n' ' ')"
podman rm -f xingjche_5384_fit > /dev/null
echo "$(date -u +%FT%TZ) refitd done rc=$rc"
