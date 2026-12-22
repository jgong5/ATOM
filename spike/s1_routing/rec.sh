#!/bin/bash
# rec.sh STEP...: inside the P container (go.sh starts it), the lease's steps, in order:
#   memory    each side's `compass measure memory` into STORE at once (memory_prefill, memory_decode: one side), P here and D in DCONT on DNODE,
#             under its variables and Mooncake's connector, as pair/calibrate.sh's memory steps
#   <record>  pair/record.sh OUT s1.json <record> across the two nodes: the tree's record.sh with the
#             decode side's own flags (--on DNODE's container, its --host) and the prefill side's (its
#             --host, the Store's settings) added to its deploy.sh line, its warm client at WARM_C
#   device    `compass measure device` and `compass fit device` on two of D's cards into STORE
#   nodefits:R:PT  on the P node's host, record R's KV link from its writes and the P side's whole-group
#             idle dummy over point PT's window (tools/, the complete case's), into OUT/fits/R/
# Stops at the first step that fails. Inputs from go.sh: PNODE DNODE DCONT PB P_GPU D_GPU P_NICS OWNER_NUMA
# OWNER_NIC (the Store owner's, on DNODE: store.sh). Out: OUT (the AAC home), its records' logs beside them, OUT/<step>.log.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333@557e58f305/ATOM OUT=$H/agent_team/5333/pair STORE=$H/agent_team/5333/store
set -f; . "$K/arm_a.sh"; set +f
SSHO="-i /root/.ssh/id_ecdsa -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/kh -o ServerAliveInterval=30 -l xingjche_qle"
src() { ip -4 route get 1.1.1.1 | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}'; }
IP=$(ssh $SSHO "mi355-gpu-$PNODE" "$(declare -f src); src") DIP=$(ssh $SSHO "mi355-gpu-$DNODE" "$(declare -f src); src")
[ -n "$IP" ] && [ -n "$DIP" ] || { echo "rec: no node address (P $IP, D $DIP)"; exit 1; }
DON="ssh $SSHO mi355-gpu-$DNODE podman exec $DCONT"
export MODEL=/models/dsv41 TRACES=$H/agent_team/5075/in/traces.jsonl HARNESS_PYTHON=/opt/agentx-venv/bin/python
export ATOMESH=$H/agent_team/5333/bin/atomesh_557e58f305 WAIT_S=${WAIT_S:-1800}
export PYTHONPATH=$T STORE PREFILL_GPU=$P_GPU DECODE_GPU=$D_GPU RAILS=${RAILS:-14} WARM_C=${WARM_C:-32}
export KV_EXTRA='{"protocol": "rdma"}' PREFILL_KV_EXTRA="{\"proxy_ip\": \"$IP\"}" DECODE_KV_EXTRA="{\"proxy_ip\": \"$DIP\"}"
export "CLOCK_PAIR_PREFIX_${DIP//./_}=ssh $SSHO mi355-gpu-$DNODE"
export STORE_RESET="ssh $SSHO mi355-gpu-$PNODE PB=$PB bash $K/store.sh reset $DNODE $OWNER_NUMA $OWNER_NIC"
SM=$((PB + 151)) SD=$((PB + 180))
X=$(printf '{"mooncake_store.local_hostname":"%s","mooncake_store.protocol":"rdma","mooncake_store.master":"%s:%s","mooncake_store.metadata":"http://%s:%s/metadata","mooncake_store.rdma_devices":"%s"}' \
    "$IP" "$IP" $SM "$IP" $SD "$P_NICS")
P_VARS=("ATOM_KV_OFFLOAD_EXTRA_CONFIG=$X" "MC_TCP_BIND_ADDRESS=$IP" "ATOM_HOST_IP=$IP")
export PREFILL_OWN="$(printf '%q ' --host "$IP"; printf -- '--env %q ' "${P_VARS[@]}")"
export DECODE_OWN="$(printf '%q ' --host "$DIP" --on "$DON" --env "ATOM_HOST_IP=$DIP")"
mkdir -p "$OUT" "$STORE"
cd /
log() { echo "$(date -u +%FT%TZ) rec: $*" | tee -a "$OUT/rec.log"; }
# The tree's record.sh across two nodes: each side's own flags on deploy.sh's line, no --kv-over-network
# (the decode side's --on makes the KV link inter_node), the warm client at WARM_C, and a point's files
# named with _ for its : (AAC's NFS refuses a : in a name).
R2=$T/scripts/compass/pair/record_2node.sh
sed -e 's/^flags=(--kv-over-network) /eval "PO=($PREFILL_OWN)"; eval "DO=($DECODE_OWN)"\nflags=() /' \
    -e 's/--prefill --gpu "\$PREFILL_GPU" \\/--prefill --gpu "$PREFILL_GPU" "${PO[@]}" \\/' \
    -e 's/--decode --gpu "\$DECODE_GPU" --/--decode --gpu "$DECODE_GPU" "${DO[@]}" --/' \
    -e 's/--agentx --concurrency 8 --duration 1800/--agentx --concurrency $WARM_C --duration 1800/' \
    -e 's/\$D\/\$point/$D\/${point\/\/:\/_}/g; s/jit_\$point\.txt/jit_${point\/\/:\/_}.txt/g' \
    -e 's/pts+=("\$point")/pts+=("${point\/\/:\/_}")/' "$T/scripts/compass/pair/record.sh" > "$R2"
for w in 'eval "PO=' '"${PO[@]}" \' '"${DO[@]}" --' 'concurrency $WARM_C' '$D/${point//:/_}/dataset_mmap' 'jit_${point//:/_}.txt' 'pts+=("${point//:/_}")'; do
    grep -qF "$w" "$R2" || { log "record_2node.sh: the patch did not apply ($w)"; exit 1; }
done
memory() {  # SIDE GPUS ROLE PREFIX...: the command as a script in OUT, so a prefix's shell parses no JSON
    local side=$1 gpus=$2 role=$3 words args vars
    shift 3
    words=${side^^}_ENV args=${side^^}_ARGS
    read -ra vars <<< "${!words}"
    [ "$side" = prefill ] && vars+=("${P_VARS[@]}")
    # A failed reading's directory is kept aside: compass takes one run a directory.
    [ ! -d "$OUT/memory_$side" ] || compgen -G "$OUT/memory_$side/readings/*.json" > /dev/null ||
        mv "$OUT/memory_$side" "$OUT/memory_$side.failed.$(date +%s)"
    { printf 'cd / && '; printf '%q ' env "${vars[@]}" "PYTHONPATH=$T" "$T/scripts/compass/compass" measure memory --gpu "$gpus" \
        --store "$STORE" --out "$OUT/memory_$side" -- --model "$MODEL"
      set -f; printf '%q ' ${!args}; set +f
      printf '%q ' --kv-transfer-config "{\"kv_role\": \"$role\", \"kv_connector\": \"mooncake\"}"; echo
    } > "$OUT/memory_$side.sh"
    "$@" bash "$OUT/memory_$side.sh"
}
for step in "$@"; do
    log "$step: start"
    case $step in
    memory | memory_prefill | memory_decode)
        ssh $SSHO "mi355-gpu-$PNODE" PB=$PB bash "$K/store.sh" reset "$DNODE" "$OWNER_NUMA" "$OWNER_NIC" $((64 << 29)) >> "$OUT/memory.log" 2>&1
        a=0 b=0 pa= pb=
        [ $step = memory_decode ] || { memory prefill "$P_GPU" kv_producer > "$OUT/memory_prefill.log" 2>&1 & pa=$!; }
        [ $step = memory_prefill ] || { memory decode "$D_GPU" kv_consumer $DON > "$OUT/memory_decode.log" 2>&1 & pb=$!; }
        [ -z "$pa" ] || { wait $pa; a=$?; }
        [ -z "$pb" ] || { wait $pb; b=$?; }
        rc=$((a || b)); log "memory: prefill rc=$a, decode rc=$b" ;;
    device)
        g=${D_GPU%%,*},$(echo "$D_GPU" | cut -d, -f2)
        $DON env PYTHONPATH=$T "$T/scripts/compass/compass" measure device --gpu "$g" --store "$STORE" --out "$OUT/device" > "$OUT/device.log" 2>&1 &&
            $DON env PYTHONPATH=$T "$T/scripts/compass/compass" fit device "$OUT/device" --store "$STORE" --out "$OUT/readings" >> "$OUT/device.log" 2>&1
        rc=$? ;;
    nodefits:*)
        IFS=: read -r _ r pt <<< "$step"
        F=$OUT/fits/$r
        mkdir -p "$F"
        ssh $SSHO "mi355-gpu-$PNODE" "python3 -I $K/tools/idle.py $OUT/$r/real $OUT/$r/$pt > $F/idle.txt 2>&1;
            rm -rf $F/writes; python3 -I $K/tools/writes_clean.py $OUT/$r/real $F/writes > $F/writes_clean.txt 2>&1 &&
            python3 -I $K/tools/writes_fit.py $F/writes --out $F/link.json --name aac-$PNODE-$DNODE-1p1d-$r > $F/writes_fit.txt 2>&1"
        rc=$? ;;
    *) bash "$R2" "$OUT" "$K/s1.json" "$step"; rc=$? ;;
    esac
    log "$step: rc=$rc"
    [ $rc = 0 ] || exit $rc
done
log "DONE"
