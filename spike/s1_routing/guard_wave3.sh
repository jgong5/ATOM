#!/bin/bash
# guard_wave3.sh: from g27, node 43's guard while S1's wave 3 (BRR DS B4096, fanned out there by waves2.sh) runs
# beside 43's other tenants. Every 5 min it reads 43's available memory (`free -g`); under 200 GB it stops the
# wave-3 arm granted there last that still runs (`podman stop xingjche_5333_<arm>`, this spike's own container
# only; gocpu.sh then removes it and releases its lease) and logs it. Each arm it stopped runs again alone once
# its lease is released and waves2.sh has fanned out wave 4: its dead points go to
# search_admit/stopped/<arm>_<UTC>/, and it is fanned out (fan.sh, FAN_SKIP_PAIR=1) onto the first of 43, 44, 55
# and 40 that takes it, by waves2.sh's Alr gate: at most two of this spike's arms there, available memory covering
# their remaining growth (900 GB each, less what they hold now), its 900 GB, 100 GB of headroom and, on 44, 840 GB
# for #5075's four sims; 40 and 55 only once PD's lease A752901 has ended and no jgong5/ATOM#5384 lease runs there.
# Never node 45. Exits once every wave-3 arm has ended and every stopped one is fanned out again. Stop it with
# `kill $(cat LOGS/guard_wave3.pid)`. Log: LOGS/guard_wave3.out.
set -u
K=$(cd "$(dirname "$0")" && pwd) LOGS=/share_nfs/xingjche/agent_team/scratch/5333/logs
ON=/share_nfs/xingjche/agent_team/setup/onaac.sh PD=A752901
# Wave 3's leases are those granted on 43 after waves2.sh started.
SINCE=2026-12-23T09:43:59Z ARMS="BRR DS B4096" FLOOR_GB=200
exec >> "$LOGS/guard_wave3.out" 2>&1
echo $$ > "$LOGS/guard_wave3.pid"
log() { echo "$(date -u +%FT%TZ) guard_wave3: $*" >&2; }
declare -A RESERVE=([44]=840) STOPPED=() REDONE=() MOVED=()
read -r -d '' PROBE << 'R'
a=$(free -g | awk 'NR==2{print $7}')
podman stats --no-stream --format '{{.Name}} {{.MemUsage}}' 2> /dev/null | awk -v a="$a" '
    /^xingjche_5333_/ { x = $2 + 0; u = $2; gsub(/[0-9.]/, "", u); if (u == "TB") x *= 1000; else if (u == "MB") x /= 1000; s += x; k++ }
    END { print a, int(s), k + 0 }'
R
status() { $ON agp status 2> /dev/null; }
pd_clear() {
    local st
    st=$(status)
    [ -n "$st" ] && ! grep -q " $PD " <<< "$st" && ! grep -E "(^| )$1\[" <<< "$st" | grep -q "jgong5/ATOM#5384"
}
probe() {
    local out
    out=$($ON "$1" bash -c "$PROBE" 2> /dev/null)
    [[ ${out%% *} =~ ^[0-9]+$ ]] && { echo "$out"; return 0; }
    status | grep -Eq "^mi355-gpu-$1 +IDLE.* free *$" && { echo "3000 0 0"; return 0; }
    return 1
}
fits() {  # fits NODE: whether NODE takes one arm beside this spike's arms there
    local n=$1 have held k need
    if [ "$n" = 40 ] || [ "$n" = 55 ]; then pd_clear "$n" || return 1; fi
    read -r have held k <<< "$(probe "$n")" || true
    [[ ${have-} =~ ^[0-9]+$ ]] || return 1
    need=$((900 * (k + 1) + 100 - held + ${RESERVE[$n]-0}))
    [ "$k" -le 2 ] && [ "$have" -ge "$need" ] && return 0
    log "re-run: node $n has ${have} GB available, this spike's $k arms hold ${held} GB: needs ${need} GB and at most 2 arms"
    return 1
}
# ARM's wave-3 lease on 43 and when it was granted ("<time> <lease>"), if it has one.
wave3() { grep -E "gocpu $1: GRANTED A[0-9a-f]+ on mi355-gpu-43$" "$LOGS/go_$1.log" 2> /dev/null | awk -v s="$SINCE" '$1 > s {print $1, $5}' | head -1; }
released() { grep -q "gocpu $1: released $2" "$LOGS/go_$1.log"; }

log "start: 43's floor ${FLOOR_GB} GB, wave 3 = $ARMS"
while :; do
    # The wave-3 arms that run on 43 now, the one granted last first.
    running=$(for a in $ARMS; do read -r t l <<< "$(wave3 "$a")"; [ -n "${l-}" ] && ! released "$a" "$l" && echo "$t $a"; t= l=; done | sort -r | awk '{print $2}')
    have=$($ON 43 bash -c "free -g | awk 'NR==2{print \$7}'" 2> /dev/null)
    if [[ $have =~ ^[0-9]+$ ]] && [ "$have" -lt "$FLOOR_GB" ] && [ -n "$running" ]; then
        a=$(head -1 <<< "$running")
        log "43 has ${have} GB available, under ${FLOOR_GB}: stopping $a"
        $ON 43 podman stop -t 30 "xingjche_5333_$a"
        log "stop $a rc=$?"
        STOPPED[$a]=1
    fi
    # A stopped arm runs again once its lease is released and waves2.sh has fanned out wave 4.
    for a in "${!STOPPED[@]}"; do
        [ -n "${REDONE[$a]-}" ] && continue
        read -r _ l <<< "$(wave3 "$a")"
        released "$a" "$l" || continue
        grep -q "waves2: wave 4: .* onto node" "$LOGS/waves2.out" || continue
        if [ -z "${MOVED[$a]-}" ]; then
            stamp=$(date -u +%m%d%H%M)
            $ON login bash -c "cd /shared/amdgpu/home/xingjche_qle/agent_team/5333/search_admit && mkdir -p stopped/${a}_$stamp &&
                for f in points/$a-s[0-3] points/$a-s[0-3].log points/$a-s[0-3].space.json; do [ -e \"\$f\" ] && mv \"\$f\" stopped/${a}_$stamp/; done" ||
                { log "could not move $a's points"; continue; }
            MOVED[$a]=1
        fi
        for n in 43 44 55 40; do
            fits "$n" || continue
            log "$a runs again on node $n"
            FAN_NODES=$n FAN_SKIP_PAIR=1 bash "$K/fan.sh" 7h "$a"
            REDONE[$a]=1
            break
        done
    done
    # Done once every wave-3 arm had its lease and ended, and every stopped arm runs again.
    done_all=1
    for a in $ARMS; do
        read -r _ l <<< "$(wave3 "$a")"
        { [ -n "${l-}" ] && released "$a" "$l"; } || done_all=
        l=
    done
    for a in "${!STOPPED[@]}"; do [ -n "${REDONE[$a]-}" ] || done_all=; done
    [ -n "$done_all" ] && break
    sleep 300
done
log "wave 3 ended on 43; every stopped arm runs again"
