#!/bin/bash
# alr_after.sh: from g27, arm Alr again if its wave-1 lease Af3e95d on node 43 ends with a non-zero rc (as when
# the owner's guard43.sh stops it to keep 43 out of memory). Once that has happened and waves.sh has fanned out
# every wave, Alr's dead points go to search_admit/stopped/alr_<UTC>/ and Alr is fanned out alone (fan.sh,
# FAN_SKIP_PAIR=1) onto the first of 43, 44, 55 and 40 that takes it. Never 45; 40 and 55 only once PD's lease
# A834bdf has ended. A node takes it when it runs at most two of this spike's arms and its available memory
# covers their remaining growth (900 GB each, less what they hold now), Alr's 900 GB and 100 GB of headroom; a
# node the pool lists free takes it. Exits without starting anything when Alr's lease ends with rc 0. Log:
# LOGS/alr_after.out; stop it with `kill $(cat LOGS/alr_after.pid)`.
set -u
K=$(cd "$(dirname "$0")" && pwd) LOGS=/share_nfs/xingjche/agent_team/scratch/5333/logs
ON=/share_nfs/xingjche/agent_team/setup/onaac.sh LEASE=Af3e95d
exec >> "$LOGS/alr_after.out" 2>&1
echo $$ > "$LOGS/alr_after.pid"
log() { echo "$(date -u +%FT%TZ) alr_after: $*" >&2; }
# On a node: its available GB, the GB this spike's running containers hold, and how many they are.
read -r -d '' PROBE << 'R'
a=$(free -g | awk 'NR==2{print $7}')
podman stats --no-stream --format '{{.Name}} {{.MemUsage}}' 2> /dev/null | awk -v a="$a" '
    /^xingjche_5333_/ { x = $2 + 0; u = $2; gsub(/[0-9.]/, "", u); if (u == "TB") x *= 1000; else if (u == "MB") x /= 1000; s += x; k++ }
    END { print a, int(s), k + 0 }'
R
status() { $ON agp status 2> /dev/null; }
lease_gone() {
    local st
    st=$(status)
    [ -n "$st" ] && ! grep -q " $1 " <<< "$st"
}
fits() {  # fits NODE: whether NODE takes Alr
    local n=$1 have held k need
    read -r have held k <<< "$($ON "$n" bash -c "$PROBE" 2> /dev/null)"
    if ! [[ $have =~ ^[0-9]+$ ]]; then
        status | grep -Eq "^mi355-gpu-$n +IDLE.* free *$" && return 0
        log "node $n: memory unreadable (no lease of this account there)"
        return 1
    fi
    need=$((900 * (k + 1) + 100 - held))
    [ "$k" -le 2 ] && [ "$have" -ge "$need" ] && return 0
    log "node $n: ${have} GB available, this spike's $k arms hold ${held} GB: needs ${need} GB and at most 2 arms"
    return 1
}

log "start: waiting for Alr's lease $LEASE to end"
while :; do
    rc=$(sed -n "/gocpu Alr: GRANTED $LEASE /,\$p" "$LOGS/go_Alr.log" | sed -nE 's/.*gocpu Alr: search\.sh rc=([0-9]+)$/\1/p' | tail -1)
    [ -n "$rc" ] && break
    sleep 60
done
[ "$rc" = 0 ] && { log "Alr ended rc=0: nothing to do"; exit 0; }
log "Alr ended rc=$rc: waiting for waves.sh to fan out every wave"
until grep -q "waves: every wave fanned out" "$LOGS/waves.out"; do sleep 60; done
stamp=$(date -u +%m%d%H%M)
$ON login bash -c "cd /shared/amdgpu/home/xingjche_qle/agent_team/5333/search_admit && mkdir -p stopped/alr_$stamp &&
    for f in points/Alr-s[0-3] points/Alr-s[0-3].log points/Alr-s[0-3].space.json; do [ -e \"\$f\" ] && mv \"\$f\" stopped/alr_$stamp/; done;
    ls stopped/alr_$stamp | wc -l" || { log "could not move Alr's points"; exit 1; }
while :; do
    for n in 43 44 55 40; do
        if [ "$n" = 40 ] || [ "$n" = 55 ]; then lease_gone A834bdf || continue; fi
        fits "$n" || continue
        log "Alr onto node $n"
        FAN_NODES=$n FAN_SKIP_PAIR=1 bash "$K/fan.sh" 7h Alr
        log "fan.sh rc=$?"
        exit 0
    done
    sleep 120
done
