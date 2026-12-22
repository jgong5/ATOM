#!/bin/bash
# unit.sh NODE GPU NAME SIDE STORE OUT SPEC...: from g27, on pit2-p03-NODE inside a gpool lease of its
# rocm-smi card GPU, one measure-ops unit: for each SPEC, `prefill:T:B:C` or `decode:W:C`, `compass measure
# ops` at that shape and context (specs of one phase and context in one run) under SIDE's arguments
# (args.sh) with --enforce-eager --level 0 and EXTRA after them, on that card alone, selected by its UUID
# (ROCR_VISIBLE_DEVICES), in a docker container NAME from the pinned image (pulled at its digest when the
# node lacks it), into the store STORE, each run's out OUT/<phase>_c<C>; then the container is removed.
# T: the tree, a snapshot under /share_nfs; the weights: pit2's copy, at /models/dsv41.
# Log OUT/unit.log; its last line "unit done rc=<rc>".
set -u
NODE=$1 GPU=$2 NAME=$3 SIDE=$4 STORE=$5 OUT=$6; shift 6
B=$(cd "$(dirname "$0")/.." && pwd)
. "$B/args.sh"
side_args "$SIDE" || exit 2
: "${T:?T, the tree}"
IMG=rocm/atom-dev@sha256:b1dba76e168983ee538bb6aecd7275efdc020dc33638750b3f577c64321bd788
W=/share_nfs/fanxingran/models/DeepSeek-V4.1-Flash
H=pit2-p03-$NODE
mkdir -p "$OUT"
exec >> "$OUT/unit.log" 2>&1
on() { ssh -o BatchMode=yes "$H" "$@"; }
echo "$(date -u +%FT%TZ) unit start $NAME on $H GPU $GPU side $SIDE specs: $*"
on docker image inspect "$IMG" > /dev/null 2>&1 || on docker pull -q "$IMG" || { echo "unit done rc=90"; exit 90; }
# rocm-smi drops a unique id's leading zeros; ROCm matches its 16 hex digits
U=$(on rocm-smi --showuniqueid | awk -F'0x' -v g="GPU\\\\[$GPU\\\\]" '$0 ~ g && /Unique ID/ {u = $2; while (length(u) < 16) u = "0" u; print "GPU-" u}')
[ -n "$U" ] || { echo "no UUID for GPU $GPU"; echo "unit done rc=91"; exit 91; }
echo "card $GPU is $U"
E=()
for e in "${ENGINE_ENV[@]}"; do E+=(-e "$e"); done
on docker rm -f "$NAME" > /dev/null 2>&1
on docker run -d --name "$NAME" --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
    --security-opt seccomp=unconfined --shm-size 64g -e ROCR_VISIBLE_DEVICES="$U" -v /share_nfs:/share_nfs \
    -v "$W:/models/dsv41:ro" --entrypoint sleep "$IMG" infinity > /dev/null || { echo "unit done rc=92"; exit 92; }
declare -A runs
for spec in "$@"; do
    IFS=: read -r phase a b c <<< "$spec"
    case $phase in
    prefill) runs[prefill_c$c]+=" --prefill $a $b" ;;
    decode) runs[decode_c$b]+=" --width $a" ;;
    *) echo "unknown spec $spec"; on docker rm -f "$NAME"; echo "unit done rc=2"; exit 2 ;;
    esac
done
rc=0
for tag in "${!runs[@]}"; do
    echo "$(date -u +%FT%TZ) run $tag:${runs[$tag]}"
    # shellcheck disable=SC2086  # the shape flags are words
    on docker exec -w / -e PYTHONPATH="$T" "${E[@]}" "$NAME" "$T/scripts/compass/compass" measure ops ${runs[$tag]} \
        --context "${tag##*_c}" --llc-mib 256 --gpu "$GPU" --store "$STORE" --out "$OUT/$tag" -- --model /models/dsv41 \
        "$(printf '%q ' "${ARGS[@]}")" --enforce-eager --level 0 ${EXTRA:-} > "$OUT/$tag.log" 2>&1
    r=$?
    echo "$(date -u +%FT%TZ) run $tag rc=$r: $(tail -1 "$OUT/$tag.log")"
    ((r == 0)) || rc=$r
done
on docker rm -f "$NAME" > /dev/null
echo "$(date -u +%FT%TZ) unit done rc=$rc"
