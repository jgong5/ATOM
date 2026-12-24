#!/bin/bash
# store.sh (#5333's, for #5384): the Mooncake Store of one record, in a GPU-less container xingjche_5384_store (ctr.sh, the
# node's RDMA devices) on a node's host. The master runs on the P node; the owner on the D node: on AAC
# two NICs of one node reach each other over RDMA only through the fabric, which does not route a node's
# traffic back to itself, so an owner beside the P ranks serves only the requester on its own NIC.
# Flags as the complete case's c512opt/store/store.sh (CI's start_mooncake_store), less pit2's MC_IB_TC:
# AAC's traffic class is the default, as arm A's real run left it. Ports from PB.
#   store.sh master                       mooncake_master here
#   store.sh owner NUMA NIC BYTES         one owner of BYTES here, on that NUMA node, on RDMA device NIC,
#                                         mounted on the master at MASTER_IP (default here)
#   store.sh capacity                     the master's mounted capacity and key count
#   store.sh clear NIC                    every object removed, then checked empty (store_check.py)
#   store.sh reset ONODE NUMA NIC BYTES   record.sh's STORE_RESET: the master here and an owner of BYTES on
#                                         mi355-gpu-ONODE mounted when down or at another capacity (record.sh
#                                         refuses a Store growing within a record, so this is a record's start),
#                                         then cleared
#   store.sh down                         this node's Store container removed
set -u
: "${PB:?PB, the port base of the record}"
K=$(cd "$(dirname "$0")" && pwd) C=xingjche_5384_store
# STORE_CPUS: the OS CPUs (a lease's) this script, its container and its processes are pinned to, in place of a NUMA
# node's; reset takes STORE_P_CPUS here and hands STORE_D_CPUS to the owner's node
[ "${1:-}" = reset ] && [ -n "${STORE_P_CPUS:-}" ] && export STORE_CPUS=$STORE_P_CPUS
[ -z "${STORE_CPUS:-}" ] || taskset -cp "$STORE_CPUS" $$ > /dev/null
cpus() { echo "${STORE_CPUS:-$(cat /sys/devices/system/node/node${1:-0}/cpulist)}"; }
IP=$(ip -4 route get 1.1.1.1 | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}')
M=${MASTER_IP:-$IP}
export STORE_IP=$M STORE_MASTER_PORT=$((PB + 151)) STORE_METADATA_PORT=$((PB + 180)) STORE_METRICS_PORT=$((PB + 190))
export STORE_MASTER=$M:$STORE_MASTER_PORT STORE_METADATA=http://$M:$STORE_METADATA_PORT/metadata
LOGS=$HOME/agent_team/5384/logs
mkdir -p "$LOGS"
BASE="HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 MC_NUM_QP_PER_EP=1 MC_GID_INDEX=1"
say() { echo "$(date -u +%T) store $(hostname -s): $*"; }
up() { podman container exists $C || bash "$K/ctr.sh" $C "$(cpus "${1:-0}")" > /dev/null; }
metric() { curl -s --noproxy '*' --max-time 5 "http://$M:$STORE_METRICS_PORT/metrics" | awk -v m="$1" '$1 == m {printf "%.0f", $2}'; }
case ${1:-} in
master)
  up 0 || exit 1
  podman exec $C pgrep -f mooncake_master > /dev/null && { say "REFUSE: a master runs already"; exit 1; }
  podman exec -d $C bash -c "exec env $BASE mooncake_master --rpc_port=$STORE_MASTER_PORT --rpc_thread_num=32 \
    --enable_http_metadata_server=true --http_metadata_server_host=$IP --http_metadata_server_port=$STORE_METADATA_PORT \
    --metrics_port=$STORE_METRICS_PORT --default_kv_lease_ttl=10000 --eviction_high_watermark_ratio=0.90 \
    --eviction_ratio=0.05 --allocation_strategy=random --memory_allocator=offset --client_ttl=10 > $LOGS/store_master.log 2>&1"
  for i in $(seq 60); do [ -n "$(metric master_total_capacity_bytes)" ] && break; sleep 2; done
  [ "$i" -lt 60 ] || { say "REFUSE: the master did not answer in 120 s"; tail -5 "$LOGS/store_master.log"; exit 1; }
  say "master up at $STORE_MASTER, metadata $STORE_METADATA, metrics :$STORE_METRICS_PORT" ;;
owner)
  numa=$2 nic=$3 bytes=$4 port=$((PB + 152))
  up "$numa" || exit 1
  before=$(metric master_total_capacity_bytes)
  podman exec -d $C taskset -c "$(cpus "$numa")" bash -c "exec env $BASE \
    GLIBC_TUNABLES=glibc.malloc.hugetlb=1 MC_MAX_MR_SIZE=68719476736 MC_TCP_BIND_ADDRESS=$IP mooncake_client \
    --host=$IP --port=$port --master_server_address=$STORE_MASTER --metadata_server=$STORE_METADATA --protocol=rdma \
    --device_names=$nic --global_segment_size=$bytes --local_buffer_size=0 --threads=4 > $LOGS/store_owner.log 2>&1"
  want=$((${before:-0} + bytes)) t0=$SECONDS
  until [ "$(metric master_total_capacity_bytes)" -ge "$want" ] 2> /dev/null; do
    podman exec $C pgrep -f "mooncake_client.*--port=$port" > /dev/null || { say "REFUSE: the owner exited"; tail -5 "$LOGS/store_owner.log"; exit 1; }
    [ $((SECONDS - t0)) -lt 900 ] || { say "REFUSE: the owner did not mount in 900 s"; exit 1; }
    sleep 3
  done
  say "owner NUMA $numa on $nic mounted $bytes B in $((SECONDS - t0)) s; total $want B" ;;
capacity) echo "capacity $(metric master_total_capacity_bytes) keys $(metric master_key_count)" ;;
clear)
  for f in --clear --empty-only; do
    podman exec -e STORE_IP -e STORE_METRICS_PORT -e STORE_MASTER -e STORE_METADATA -e MC_LOG_LEVEL=WARNING \
      -e MC_TCP_BIND_ADDRESS=$IP -e MC_GID_INDEX=1 -e MC_NUM_QP_PER_EP=1 -e HIP_VISIBLE_DEVICES=-1 \
      -e STORE_CAP_BYTES="$(metric master_total_capacity_bytes)" $C python3 -I "$K/store_check.py" $f --requesters "$2" 2>&1 | tail -3
  done | tee /dev/stderr | grep -q "^RESULT ok" ;;
reset)
  onode=$2 numa=$3 nic=$4 bytes=$5 cap=$(metric master_total_capacity_bytes)
  if [ "$cap" != "$bytes" ]; then
    [ -z "$cap" ] || { say "the Store holds $cap B: remounted at $bytes B"; bash "$0" down; ssh -o BatchMode=yes "mi355-gpu-$onode" PB=$PB bash "$0" down; }
    bash "$0" master && ssh -o BatchMode=yes "mi355-gpu-$onode" PB=$PB MASTER_IP=$IP ${STORE_D_CPUS:+STORE_CPUS=$STORE_D_CPUS} bash "$0" owner "$numa" "$nic" "$bytes" || exit 1
  fi
  up 0 && bash "$0" clear "${CLEAR_NIC:-$nic}" ;;
down) podman rm -f $C > /dev/null 2>&1; say "removed $C" ;;
*) echo "usage: store.sh master | owner NUMA NIC BYTES | capacity | clear NIC | reset ONODE NUMA NIC BYTES | down" >&2; exit 2 ;;
esac
