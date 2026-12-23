#!/bin/bash
# waves3.sh: from g27, S1's last arms after waves2.sh and guard_wave3.sh were stopped (12-23 14:25Z: waves2.sh
# had fanned wave 4 out onto 55, where PD's next lease, jgong5/ATOM#5384's graded reals, was queued). It
#   - fans wave 4's arms, A B C, out onto node 44 (fan.sh, FAN_SKIP_PAIR=1), each once 44 takes it;
#   - guards nodes 43 and 44 while this spike's arms run there: every 2 min it reads the node's available
#     memory, and under 200 GB it stops the arm of this spike granted there last that still runs (`podman stop
#     xingjche_5333_<arm>`, this spike's own container only; gocpu.sh then removes it and releases its lease);
#   - runs each arm it stopped again alone, once its lease is released and its dead points are moved to
#     search_admit/stopped/<arm>_<UTC>/, onto the first of 43, 44, 55 and 40 that takes it.
# A node takes an arm when this spike runs at most two arms there (those fanned out there and not yet ended count)
# and its available memory covers their remaining growth (900 GB each, less what they hold now), the arm's 900 GB
# and 100 GB of headroom. Never node 45; no node a jgong5/ATOM#5384 (PD) lease runs on or a queued #5384 request
# names; and neither 40 nor 55 while any #5384 lease runs or request waits. Exits once every arm it placed or
# guards has ended and none waits. Stop it with `kill $(cat LOGS/waves3.pid)`: arms already fanned out keep
# running. Log: LOGS/waves3.out.
set -u
K=$(cd "$(dirname "$0")" && pwd) LOGS=/share_nfs/xingjche/agent_team/scratch/5333/logs
ON=/share_nfs/xingjche/agent_team/setup/onaac.sh FLOOR_GB=200
exec >> "$LOGS/waves3.out" 2>&1
echo $$ > "$LOGS/waves3.pid"
log() { echo "$(date -u +%FT%TZ) waves3: $*" >&2; }
START=$(date -u +%FT%TZ)
# Arms waiting to be placed, each with the nodes it may go to.
declare -A WAIT=([A]="44" [B]="44" [C]="44")
ORDER="A B C"
# Arms this script fanned out (arm -> node), and those it guards: wave 3's BRR, still on 43.
declare -A FANNED=() GUARD=([BRR]=43) STOPPED=()
read -r -d '' PROBE << 'R'
a=$(free -g | awk 'NR==2{print $7}')
podman stats --no-stream --format '{{.Name}} {{.MemUsage}}' 2> /dev/null | awk -v a="$a" '
    /^xingjche_5333_/ { x = $2 + 0; u = $2; gsub(/[0-9.]/, "", u); if (u == "TB") x *= 1000; else if (u == "MB") x /= 1000; s += x; k++ }
    END { print a, int(s), k + 0 }'
R
status() { $ON agp status 2> /dev/null; }
# Whether NODE is clear of PD: no #5384 lease or request names it, and for 40 and 55 none runs or waits at all.
pd_free() {
    local n=$1 st pd
    st=$(status)
    [ -n "$st" ] || return 1
    pd=$(grep "jgong5/ATOM#5384" <<< "$st")
    [ -z "$pd" ] && return 0
    { [ "$n" = 40 ] || [ "$n" = 55 ]; } && return 1
    ! grep -Eq "(^| )$n\[|only ([0-9,]*,)?$n(,|[[:space:]])" <<< "$pd"
}
probe() {
    local out
    out=$($ON "$1" bash -c "$PROBE" 2> /dev/null)
    [[ ${out%% *} =~ ^[0-9]+$ ]] && { echo "$out"; return 0; }
    status | grep -Eq "^mi355-gpu-$1 +IDLE.* free *$" && { echo "3000 0 0"; return 0; }
    return 1
}
# ARM's lease granted on NODE since this script started ("<time> <lease>"), the last one, if any.
lease_on() { grep -E "gocpu $1: GRANTED A[0-9a-f]+ on mi355-gpu-$2$" "$LOGS/go_$1.log" 2> /dev/null | awk -v s="${3:-$START}" '$1 > s {print $1, $5}' | tail -1; }
released() { grep -q "gocpu $1: released $2" "$LOGS/go_$1.log"; }
# Whether ARM, fanned out onto NODE (or guarded there since SINCE), has ended: granted there and released.
ended() {
    local t l
    read -r t l <<< "$(lease_on "$1" "$2" "${3:-$START}")"
    [ -n "${l-}" ] && released "$1" "$l"
}
fits() {  # fits NODE: whether NODE takes one more arm
    local n=$1 have held k mine need a
    [ "$n" = 45 ] && return 1
    pd_free "$n" || { log "node $n: PD (#5384) holds or waits for it"; return 1; }
    read -r have held k <<< "$(probe "$n")" || true
    [[ ${have-} =~ ^[0-9]+$ ]] || { log "node $n: memory unreadable (no lease of this account there)"; return 1; }
    mine=0
    for a in "${!FANNED[@]}"; do [ "${FANNED[$a]}" = "$n" ] && ! ended "$a" "$n" && mine=$((mine + 1)); done
    [ "$mine" -gt "$k" ] && k=$mine
    need=$((900 * (k + 1) + 100 - held))
    [ "$k" -le 2 ] && [ "$have" -ge "$need" ] && return 0
    log "node $n: ${have} GB available, this spike's $k arms hold ${held} GB: needs ${need} GB and at most 2 arms"
    return 1
}

log "start: wave 4 (A B C) onto 44; guarding 43 and 44"
while :; do
    # Guard: on each node this spike's arms run on, the arm granted there last goes first under the floor.
    for n in 43 44; do
        newest=$(for a in "${!GUARD[@]}" "${!FANNED[@]}"; do
            node=${FANNED[$a]-${GUARD[$a]-}}
            [ "$node" = "$n" ] || continue
            since=$START
            [ -n "${GUARD[$a]-}" ] && since=2026-12-23T09:43:59Z
            read -r t l <<< "$(lease_on "$a" "$n" "$since")"
            [ -n "${l-}" ] && ! released "$a" "$l" && echo "$t $a"
            t= l=
        done | sort -r | awk 'NR == 1 {print $2}')
        [ -n "$newest" ] || continue
        have=$($ON "$n" bash -c "free -g | awk 'NR==2{print \$7}'" 2> /dev/null)
        [[ $have =~ ^[0-9]+$ ]] && [ "$have" -lt "$FLOOR_GB" ] || continue
        log "node $n has ${have} GB available, under ${FLOOR_GB}: stopping $newest"
        $ON "$n" podman stop -t 30 "xingjche_5333_$newest"
        log "stop $newest rc=$?"
        STOPPED[$newest]=$n
    done
    # A stopped arm waits to run again once its lease is released; its dead points go aside first.
    for a in "${!STOPPED[@]}"; do
        n=${STOPPED[$a]}
        since=$START
        [ -n "${GUARD[$a]-}" ] && since=2026-12-23T09:43:59Z
        ended "$a" "$n" "$since" || continue
        stamp=$(date -u +%m%d%H%M)
        $ON login bash -c "cd /shared/amdgpu/home/xingjche_qle/agent_team/5333/search_admit && mkdir -p stopped/${a}_$stamp &&
            for f in points/$a-s[0-3] points/$a-s[0-3].log points/$a-s[0-3].space.json; do [ -e \"\$f\" ] && mv \"\$f\" stopped/${a}_$stamp/; done" ||
            { log "could not move $a's points"; continue; }
        log "$a's points moved to stopped/${a}_$stamp; it waits to run again"
        unset "STOPPED[$a]" "GUARD[$a]" "FANNED[$a]"
        WAIT[$a]="43 44 55 40"
        ORDER="$ORDER $a"
    done
    # Place the waiting arms, in order, each onto the first node that takes it.
    left=
    for a in $ORDER; do
        [ -n "${WAIT[$a]-}" ] || continue
        placed=
        for n in ${WAIT[$a]}; do
            fits "$n" || continue
            log "$a onto node $n"
            FAN_NODES=$n FAN_SKIP_PAIR=1 bash "$K/fan.sh" 7h "$a"
            FANNED[$a]=$n
            unset "WAIT[$a]"
            placed=1
            break
        done
        [ -n "$placed" ] || left="$left $a"
    done
    ORDER=$(xargs <<< "$left")
    # Done once nothing waits and every arm placed or guarded has ended.
    busy=$ORDER
    for a in "${!FANNED[@]}"; do ended "$a" "${FANNED[$a]}" || busy="$busy $a"; done
    for a in "${!GUARD[@]}"; do ended "$a" "${GUARD[$a]}" 2026-12-23T09:43:59Z || busy="$busy $a"; done
    [ -n "${!STOPPED[*]}" ] && busy="$busy stopped"
    [ -z "$(xargs <<< "$busy")" ] && break
    sleep 120
done
log "every arm ended"
