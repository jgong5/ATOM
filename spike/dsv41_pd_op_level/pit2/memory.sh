#!/bin/bash
# memory.sh NODE GPUS NAME STORE OUT: from g27, on pit2-p03-NODE inside a gpool lease of its rocm-smi cards
# GPUS (P's two), P's `compass measure memory` for step 0.3's smoke: in a docker container NAME from the
# pinned image, the cards by UUID, a Mooncake master on loopback in the container, P's variables
# (pair.sh) with the Store's config pointing at that master, and Mooncake's producer connector, both over
# TCP; the readings into STORE, the run's out OUT. These readings carry the graded key (the Store's
# offload among it) but not the RDMA registration a real P makes: step 1 takes them again on AAC.
# PORT: the lease's GPOOL_PORT_BASE. Log OUT.log; its last line "memory done rc=<rc>".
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
                  for (k = 1; k <= n; k++) if (w[k] == i) u[k] = "GPU-" $2 }
    END { for (k = 1; k <= n; k++) printf "%s%s", (k > 1 ? "," : ""), u[k]; print "" }')
[ "$(tr ',' '\n' <<< "$U" | grep -c GPU-)" = "$(tr ',' '\n' <<< "$GPUS" | wc -l)" ] || { echo "UUIDs $U for $GPUS"; echo "memory done rc=91"; exit 91; }
echo "cards $GPUS are $U"
on docker rm -f "$NAME" > /dev/null 2>&1
on docker run -d --name "$NAME" --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
    --security-opt seccomp=unconfined -e ROCR_VISIBLE_DEVICES="$U" -v /share_nfs:/share_nfs -v "$W:/models/dsv41:ro" \
    --entrypoint sleep "$IMG" infinity > /dev/null || { echo "memory done rc=92"; exit 92; }
MP=$PORT MD=$((PORT + 1)) MM=$((PORT + 2))
on docker exec -d "$NAME" bash -c "exec mooncake_master --rpc_port=$MP --enable_http_metadata_server=true \
    --http_metadata_server_host=127.0.0.1 --http_metadata_server_port=$MD --metrics_port=$MM > $OUT.master.log 2>&1"
sleep 10
X="{\"mooncake_store.local_hostname\":\"127.0.0.1\",\"mooncake_store.protocol\":\"tcp\",\"mooncake_store.master\":\"127.0.0.1:$MP\",\"mooncake_store.metadata\":\"http://127.0.0.1:$MD/metadata\"}"
read -ra PE <<< "$PREFILL_ENV"
read -ra PA <<< "$PREFILL_ARGS"
E=(-e PYTHONPATH="$T" -e ATOM_KV_OFFLOAD_EXTRA_CONFIG="$X" -e MC_TCP_BIND_ADDRESS=127.0.0.1)
for e in "${PE[@]}"; do E+=(-e "$e"); done
q() { printf '%q ' "$@"; }
# shellcheck disable=SC2046  # each word quoted for the far shell
on docker exec -w / $(q "${E[@]}") "$NAME" "$T/scripts/compass/compass" measure memory --gpu "$GPUS" --store "$STORE" \
    --out "$OUT" -- --model /models/dsv41 $(q "${PA[@]}") \
    --kv-transfer-config "$(q '{"kv_role": "kv_producer", "kv_connector": "mooncake", "protocol": "tcp"}')" > "$OUT.measure.log" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) measure memory rc=$rc: $(tail -1 "$OUT.measure.log")"
on docker rm -f "$NAME" > /dev/null
echo "$(date -u +%FT%TZ) memory done rc=$rc"
