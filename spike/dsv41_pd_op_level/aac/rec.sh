#!/bin/bash
# rec.sh STEP...: inside the P container (go.sh starts it), one `-g 2,4` lease's steps, in order:
#   design    pair/design.py of pd.json's designed segments under both sides' arguments (CPU), OUT/design
#   memory    P's `compass measure memory` (Mooncake producer, its variables) into STORE
#   smoke     the pair's start, outside any real: deploy.sh record of both sides, an agentx c8 client
#             for 300 s, then stopped, so the servers' JIT and Inductor caches hold their builds
#   real:NAME:C:SECS   one graded real into OUT/reals/NAME: the Store emptied at C units, the pair
#             deployed, client.sh's agentx client at concurrency C for SECS seconds, stopped
#   <record>  pair/record.sh OUT pd.json <record> across the two nodes (pd.json's cal and hi); warm
#             pd_warm.json's warm record, short windows, to fill the kept compile caches
#   probe:NAME:C:SECS  an ungraded real into OUT/probes/NAME with #5075's routing probe on P (PROBE)
#   trace:NAME:C:SECS:WAIT:WINDOW  an ungraded real into OUT/traces/NAME, P under ATOM's torch profiler for WINDOW s
#             from WAIT s after its client starts (trace5384.py); META, if set, written beside it
#   writes:R  on the P node, the KV link of record R from its solo writes (tools/writes_clean.py,
#             tools/writes_fit.py, #5333's) into OUT/fits/R/link.json
# Stops at the first step that fails. From go.sh: PNODE DNODE DCONT PB P_GPU D_GPU P_NICS OWNER_NUMA
# OWNER_NIC T; RAILS (default 14: the smoke on 55+40 logged 14 PD_RAIL_READY lines). Out: OUT on the AAC home, its steps' logs beside them, OUT/rec.log. From #5333's rec.sh,
# its sed patch rewritten for the pin's record.sh.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
: "${T:?T, the tree}"
OUT=$H/agent_team/5384/pair STORE=$H/agent_team/5384/store CONFIG=$(dirname "$K")/pd.json
set -f
. "$K/pair.sh"
set +f
SSHO="-i /root/.ssh/id_ecdsa -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/kh -o ServerAliveInterval=30 -l xingjche_qle"
src() { ip -4 route get 1.1.1.1 | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}'; }
IP=$(ssh $SSHO "mi355-gpu-$PNODE" "$(declare -f src); src") DIP=$(ssh $SSHO "mi355-gpu-$DNODE" "$(declare -f src); src")
[ -n "$IP" ] && [ -n "$DIP" ] || { echo "rec: no node address (P $IP, D $DIP)"; exit 1; }
# D_NICE: the nice level of D's processes, run by `podman exec` in its container (trace runs: 10)
# D_CPUS: the OS CPUs D's processes are pinned to (its lease's; trace runs), P_CPUS P's; both also pin the Store
DON="ssh $SSHO mi355-gpu-$DNODE podman exec $DCONT${D_CPUS:+ taskset -c $D_CPUS}${D_NICE:+ nice -n $D_NICE}"
SENV="PB=$PB${P_CPUS:+ STORE_P_CPUS=$P_CPUS}${D_CPUS:+ STORE_D_CPUS=$D_CPUS}"
export MODEL=/models/dsv41 TRACES=$H/agent_team/5075/in/traces.jsonl HARNESS_PYTHON=/opt/agentx-venv/bin/python
export WAIT_S=${WAIT_S:-1800} PYTHONPATH=${SERVE_T:-$T} STORE PREFILL_GPU=$P_GPU DECODE_GPU=$D_GPU RAILS=${RAILS:-14}
export PREFILL_KV_EXTRA="{\"proxy_ip\": \"$IP\"}" DECODE_KV_EXTRA="{\"proxy_ip\": \"$DIP\"}"
export "CLOCK_PAIR_PREFIX_${DIP//./_}=ssh $SSHO mi355-gpu-$DNODE"
UNIT=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["records"]["store_unit_bytes"])' "$CONFIG")
export STORE_RESET="ssh $SSHO mi355-gpu-$PNODE $SENV bash $K/store.sh reset $DNODE $OWNER_NUMA $OWNER_NIC"
SM=$((PB + 151)) SD=$((PB + 180))
X=$(printf '{"mooncake_store.local_hostname":"%s","mooncake_store.protocol":"rdma","mooncake_store.master":"%s:%s","mooncake_store.metadata":"http://%s:%s/metadata","mooncake_store.rdma_devices":"%s"}' \
    "$IP" "$IP" $SM "$IP" $SD "$P_NICS")
P_VARS=("ATOM_KV_OFFLOAD_EXTRA_CONFIG=$X" "MC_TCP_BIND_ADDRESS=$IP" "ATOM_HOST_IP=$IP")
PO=(--host "$IP")
for v in "${P_VARS[@]}"; do PO+=(--env "$v"); done
DO=(--host "$DIP" --on "$DON" --env "ATOM_HOST_IP=$DIP")
export PREFILL_OWN="$(printf '%q ' "${PO[@]}")" DECODE_OWN="$(printf '%q ' "${DO[@]}")"
mkdir -p "$OUT" "$STORE"
cd /
log() { echo "$(date -u +%FT%TZ) rec: $*" | tee -a "$OUT/rec.log"; }
# The pin's record.sh across two nodes: each side's own flags on deploy.sh's line, no
# --kv-over-network (the decode side's --on makes the KV link inter_node), and a point's files named
# with _ for its : (AAC's NFS refuses a : in a name).
# beside the tree's record.sh, whose _lib.sh and helpers it reads by its own directory (#5333's rec.sh)
# ST, the tree the servers run: SERVE_T, else T. Triton keys a kernel's cache by its source's path, so
# servers of one tree path find the kernels an earlier start of that path compiled; a record or real
# run from another tree's copy compiles them again while it serves (#5384, 12-23: 52 on P's first c128
# real). The spike commits change no file a server runs, so one path serves every record and real.
ST=${SERVE_T:-$T}
R2=$ST/scripts/compass/pair/record_2node.sh
sed -e 's/^flags=(--kv-over-network)$/eval "PO=($PREFILL_OWN)"; eval "DO=($DECODE_OWN)"\nflags=()/' \
    -e 's/--prefill --gpu "\$PREFILL_GPU" -- --model/--prefill --gpu "$PREFILL_GPU" "${PO[@]}" -- --model/' \
    -e 's/--decode --gpu "\$DECODE_GPU" -- --model/--decode --gpu "$DECODE_GPU" "${DO[@]}" -- --model/' \
    -e 's/\$D\/\$point/$D\/${point\/\/:\/_}/g; s/jit_\$point\.txt/jit_${point\/\/:\/_}.txt/g' \
    -e 's/pts+=("\$point")/pts+=("${point\/\/:\/_}")/' "$ST/scripts/compass/pair/record.sh" > "$R2"
for w in 'eval "PO=' '"${PO[@]}" -- --model' '"${DO[@]}" -- --model' '$D/${point//:/_}/dataset_mmap' 'jit_${point//:/_}.txt' 'pts+=("${point//:/_}")'; do
    grep -qF "$w" "$R2" || { log "record_2node.sh: the patch did not apply ($w)"; exit 1; }
done
# deploy DIR: the pair's deploy.sh record into DIR, a job; DEPLOY its pid once DIR/server.json is written
deploy() {
    read -ra PA <<< "$PREFILL_ARGS"
    read -ra DA <<< "$DECODE_ARGS"
    read -ra RA <<< "$ROUTER_ARGS"
    "$ST/scripts/compass/deploy.sh" "$1" record --store "$STORE" --prefill --gpu "$P_GPU" "${PO[@]}" -- --model "$MODEL" \
        "${PA[@]}" --decode --gpu "$D_GPU" "${DO[@]}" -- --model "$MODEL" "${DA[@]}" --router -- "${RA[@]}" > "$1.deploy.log" 2>&1 &
    DEPLOY=$!
    until [ -s "$1/server.json" ]; do
        kill -0 $DEPLOY 2> /dev/null || { log "deploy.sh exited before its router answered; see $1.deploy.log"; return 1; }
        sleep 5
    done
}
for step in "$@"; do
    log "$step: start"
    case $step in
    design)
        read -ra PA <<< "$PREFILL_ARGS"
        read -ra DA <<< "$DECODE_ARGS"
        python3 "$T/scripts/compass/pair/design.py" "$OUT/design" "$CONFIG" --prefill "${PA[@]}" \
            --decode "${DA[@]}" > "$OUT/design.log" 2>&1
        rc=$? ;;
    memory)
        ssh $SSHO "mi355-gpu-$PNODE" $SENV bash "$K/store.sh" reset "$DNODE" "$OWNER_NUMA" "$OWNER_NIC" $((64 * UNIT)) >> "$OUT/memory.log" 2>&1
        [ ! -d "$OUT/memory_prefill" ] || compgen -G "$OUT/memory_prefill/readings/*.json" > /dev/null ||
            mv "$OUT/memory_prefill" "$OUT/memory_prefill.failed.$(date +%s)"
        read -ra PA <<< "$PREFILL_ARGS"
        read -ra PE <<< "$PREFILL_ENV"
        env "${PE[@]}" "${P_VARS[@]}" "$T/scripts/compass/compass" measure memory --gpu "$P_GPU" --store "$STORE" \
            --out "$OUT/memory_prefill" -- --model "$MODEL" "${PA[@]}" \
            --kv-transfer-config '{"kv_role": "kv_producer", "kv_connector": "mooncake"}' > "$OUT/memory_prefill.log" 2>&1
        rc=$? ;;
    smoke)
        ssh $SSHO "mi355-gpu-$PNODE" $SENV bash "$K/store.sh" reset "$DNODE" "$OWNER_NUMA" "$OWNER_NIC" $((8 * UNIT)) >> "$OUT/smoke.store.log" 2>&1
        rm -rf "$OUT/smoke"
        if deploy "$OUT/smoke"; then
            "$ST/scripts/compass/client.sh" "$OUT/smoke" --agentx --concurrency 8 --duration 300 --stop > "$OUT/smoke.client.log" 2>&1
            rc=$?
            kill -TERM $DEPLOY 2> /dev/null
            wait $DEPLOY
        else
            rc=1
        fi ;;
    real:*)
        IFS=: read -r _ name c secs <<< "$step"
        R=$OUT/reals/$name
        [ ! -e "$R" ] || { log "$R exists"; exit 2; }
        mkdir -p "${R%/*}"
        ssh $SSHO "mi355-gpu-$PNODE" $SENV bash "$K/store.sh" reset "$DNODE" "$OWNER_NUMA" "$OWNER_NIC" $((c * UNIT)) >> "$R.store.log" 2>&1
        if deploy "$R"; then
            "$ST/scripts/compass/client.sh" "$R" --agentx --concurrency "$c" --duration "$secs" --stop > "$R.client.log" 2>&1
            rc=$?
            ((rc == 0)) || kill -TERM $DEPLOY 2> /dev/null
            wait $DEPLOY || ((rc)) || rc=$?
        else
            rc=1
        fi ;;
    probe:*)
        # an ungraded real as real:* runs it, P's server under #5075's routing probe (probe4,
        # reach_probe5075.py in PROBE, loaded by a .pth line in this container's Python where
        # REACH5075_PROBE is set): each P DP rank's MoE calls' routed experts beside its step
        # record (steps/dp<r>.ids). Under MoRI each rank is handed only its own rows, before the
        # dispatch, on global expert ids. The probe syncs the device every step: no time it gives is graded.
        IFS=: read -r _ name c secs <<< "$step"
        R=$OUT/probes/$name PROBE=${PROBE:-$H/agent_team/5384/probe4}
        [ ! -e "$R" ] || { log "$R exists"; exit 2; }
        [ -f "$PROBE/reach_probe5075.py" ] || { log "no probe in $PROBE"; exit 2; }
        mkdir -p "${R%/*}"
        site=$(python3 -c 'import site; print(site.getsitepackages()[0])')
        echo 'import os, sys; os.environ.get("REACH5075_PROBE") and (sys.path.append(os.environ["REACH5075_PROBE"]), __import__("reach_probe5075"))' > "$site/reach5075.pth"
        ssh $SSHO "mi355-gpu-$PNODE" $SENV bash "$K/store.sh" reset "$DNODE" "$OWNER_NUMA" "$OWNER_NIC" $((c * UNIT)) >> "$R.store.log" 2>&1
        PE0=$PREFILL_ENV
        export PREFILL_ENV="$PREFILL_ENV REACH5075_PROBE=$PROBE"
        if deploy "$R"; then
            "$ST/scripts/compass/client.sh" "$R" --agentx --concurrency "$c" --duration "$secs" --stop > "$R.client.log" 2>&1
            rc=$?
            ((rc == 0)) || kill -TERM $DEPLOY 2> /dev/null
            wait $DEPLOY || ((rc)) || rc=$?
        else
            rc=1
        fi
        export PREFILL_ENV=$PE0
        rm -f "$site/reach5075.pth"
        log "$step: probe files in P's steps: $(ls "$R/prefill/steps" 2> /dev/null | grep -c -E 'ids|slots')" ;;
    trace:*)
        # trace:NAME:C:SECS:WAIT:WINDOW, #5384 (a): an ungraded real as real:* runs it, P's `compass record` under
        # ATOM's torch profiler (trace5384.py beside this script, loaded by a .pth line in this container's Python
        # where TRACE5384 is set, on P's side alone): WAIT s after the client starts, /start_profile to P's server,
        # WINDOW s later /stop_profile, every P rank's trace written under P's record. Attribution only, never
        # graded nor fitted. NOTE (META, written beside it) states how the run departs from the graded reals.
        IFS=: read -r _ name c secs wait window <<< "$step"
        R=$OUT/traces/$name
        [ ! -e "$R" ] || { log "$R exists"; exit 2; }
        mkdir -p "${R%/*}"
        [ -z "${META:-}" ] || printf '%s\n' "$META" > "$R.meta.txt"
        site=$(python3 -c 'import site; print(site.getsitepackages()[0])')
        echo 'import os, sys; os.environ.get("TRACE5384") and (sys.path.append(os.environ["TRACE5384"]), __import__("trace5384"))' > "$site/trace5384.pth"
        ssh $SSHO "mi355-gpu-$PNODE" $SENV bash "$K/store.sh" reset "$DNODE" "$OWNER_NUMA" "$OWNER_NIC" $((c * UNIT)) >> "$R.store.log" 2>&1
        PE0=$PREFILL_ENV
        export PREFILL_ENV="$PREFILL_ENV TRACE5384=$K"
        if deploy "$R"; then
            "$ST/scripts/compass/client.sh" "$R" --agentx --concurrency "$c" --duration "$secs" --stop > "$R.client.log" 2>&1 &
            client=$!
            url=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["url"])' "$R/prefill/server.json")
            sleep "$wait"
            log "$step: start_profile at $url: $(curl -s -m 120 -X POST "$url/start_profile" -o /dev/null -w '%{http_code}')"
            sleep "$window"
            log "$step: stop_profile: $(curl -s -m 900 -X POST "$url/stop_profile" -o /dev/null -w '%{http_code}')"
            wait $client
            rc=$?
            ((rc == 0)) || kill -TERM $DEPLOY 2> /dev/null
            wait $DEPLOY || ((rc)) || rc=$?
        else
            rc=1
        fi
        export PREFILL_ENV=$PE0
        rm -f "$site/trace5384.pth"
        log "$step: trace files under P's record: $(find "$R/prefill" -name '*.json*' -path '*trace*' 2> /dev/null | wc -l)" ;;
    writes:*)
        r=${step#writes:} F=$OUT/fits/${step#writes:}
        mkdir -p "$F"
        python3 -I "$(dirname "$K")/tools/writes_clean.py" "$OUT/$r/real" "$F/writes" > "$F/writes_clean.txt" 2>&1 &&
            python3 -I "$(dirname "$K")/tools/writes_fit.py" "$F/writes" --out "$F/link.json" \
                --name "aac-$PNODE-$DNODE-pd-$r" > "$F/writes_fit.txt" 2>&1
        rc=$? ;;
    # warm: pd_warm.json's record, every calibration point at short windows and c128 too, which fills
    # the kept compile caches (COMPASS_KEEP_COMPILED) so the records after it compile nothing
    warm) bash "$R2" "$OUT" "$(dirname "$K")/pd_warm.json" warm; rc=$? ;;
    *) bash "$R2" "$OUT" "$CONFIG" "$step"; rc=$? ;;
    esac
    log "$step: rc=$rc"
    [ $rc = 0 ] || exit $rc
done
log "DONE"
