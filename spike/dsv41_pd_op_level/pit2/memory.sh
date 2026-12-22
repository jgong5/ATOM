#!/bin/bash
# memory.sh NODE GPUS NAME STORE OUT: from g27, on pit2-p03-NODE inside a gpool lease of its rocm-smi cards
# GPUS (P's two), P's `compass measure memory` for step 0.3's smoke: in a docker container NAME from the
# pinned image, the cards by UUID, P's variables (pair.sh) and Mooncake's producer connector over TCP,
# twice into STORE: OUT/nostore without the Store (#5383's smoke), then OUT/store with the Store's offload
# on a Mooncake master on loopback in the container, the graded key's. Neither makes the RDMA
# registration a real P makes: step 1 takes them again on AAC. PORT: the lease's GPOOL_PORT_BASE.
# Log OUT.log; its last line "memory done rc=<rc>".
set -u
NODE=$1 GPUS=$2 NAME=$3 STORE=$4 OUT=$5
B=$(cd "$(dirname "$0")/.." && pwd)
: "${T:?T, the tree}" "${PORT:?PORT, the port base the lease prints}"
set -f
. "$B/aac/pair.sh"
set +f
IMG=rocm/atom-dev@sha256:b1dba76e168983ee538bb6aecd7275efdc020dc33638750b3f577c64321bd788
W=/share_nfs/fanxingran/models/DeepSeek-V4.1-Flash
H=pit2-p03-$NODE
mkdir -p "$(dirname "$OUT")"
exec >> "$OUT.log" 2>&1
on() { ssh -o BatchMode=yes "$H" "$@"; }
echo "$(date -u +%FT%TZ) memory start $NAME on $H GPUs $GPUS"
on docker image inspect "$IMG" > /dev/null 2>&1 || on docker pull -q "$IMG" || { echo "memory done rc=90"; exit 90; }
U=$(on rocm-smi --showuniqueid | awk -F'0x' -v want="$GPUS" 'BEGIN { n = split(want, w, ",") }
    /Unique ID/ { match($0, /GPU\[[0-9]+\]/); i = substr($0, RSTART + 4, RLENGTH - 5)
                  id = $2; while (length(id) < 16) id = "0" id
                  for (k = 1; k <= n; k++) if (w[k] == i) u[k] = "GPU-" id }
    END { for (k = 1; k <= n; k++) printf "%s%s", (k > 1 ? "," : ""), u[k]; print "" }')
[ "$(tr ',' '\n' <<< "$U" | grep -c GPU-)" = "$(tr ',' '\n' <<< "$GPUS" | wc -l)" ] || { echo "UUIDs $U for $GPUS"; echo "memory done rc=91"; exit 91; }
echo "cards $GPUS are $U"
on docker rm -f "$NAME" > /dev/null 2>&1
on docker run -d --name "$NAME" --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
    --security-opt seccomp=unconfined -e ROCR_VISIBLE_DEVICES="$U" -v /share_nfs:/share_nfs -v "$W:/models/dsv41:ro" \
    --entrypoint sleep "$IMG" infinity > /dev/null || { echo "memory done rc=92"; exit 92; }
MP=$PORT MD=$((PORT + 1)) MM=$((PORT + 2))
read -ra PE <<< "$PREFILL_ENV"
read -ra PA <<< "$PREFILL_ARGS"
q() { printf '%q ' "$@"; }
# measure VARIANT ENV...: P's readings under P's variables less the Store's, and ENV, into OUT/VARIANT
measure() {
    local variant=$1 E=(-e PYTHONPATH="$T") e
    shift
    # over TCP, less the rail matching ATOM takes only under RDMA
    for e in "${PE[@]}"; do
        [[ $e == ATOM_KV_OFFLOAD=* || $e == OFFLOAD_PROFILE=* || $e == ATOM_MOONCAKE_MATCHED_RAILS=* ]] || E+=(-e "$e")
    done
    for e; do E+=(-e "$e"); done
    echo "$(date -u +%FT%TZ) $variant: env ${E[*]}"
    # shellcheck disable=SC2046  # each word quoted for the far shell
    on docker exec -w / $(q "${E[@]}") "$NAME" "$T/scripts/compass/compass" measure memory --gpu "$GPUS" --store "$STORE" \
        --out "$OUT/$variant" -- --model /models/dsv41 $(q "${PA[@]}") \
        --kv-transfer-config "$(q '{"kv_role": "kv_producer", "kv_connector": "mooncake", "protocol": "tcp"}')" > "$OUT/$variant.log" 2>&1
    local r=$?
    echo "$(date -u +%FT%TZ) $variant: measure memory rc=$r: $(tail -1 "$OUT/$variant.log")"
    return $r
}
mkdir -p "$OUT"
# no Store: P on Mooncake's KV connector alone (#5383's smoke)
measure nostore
rc=$?
# the Store: a master on loopback that the Store's config names, as the graded P offloads
on docker exec -d "$NAME" bash -c "exec mooncake_master --rpc_port=$MP --enable_http_metadata_server=true \
    --http_metadata_server_host=127.0.0.1 --http_metadata_server_port=$MD --metrics_port=$MM > $OUT/master.log 2>&1"
sleep 10
X="{\"mooncake_store.local_hostname\":\"127.0.0.1\",\"mooncake_store.protocol\":\"tcp\",\"mooncake_store.master\":\"127.0.0.1:$MP\",\"mooncake_store.metadata\":\"http://127.0.0.1:$MD/metadata\"}"
measure store ATOM_KV_OFFLOAD=mooncake_store OFFLOAD_PROFILE=1 ATOM_KV_OFFLOAD_EXTRA_CONFIG="$X" MC_TCP_BIND_ADDRESS=127.0.0.1
r=$?
((rc)) || rc=$r
on docker rm -f "$NAME" > /dev/null
echo "$(date -u +%FT%TZ) memory done rc=$rc"
