#!/bin/bash
# waves2.sh: from g27, S1's waves that waves.sh left pending when it was stopped (12-23 09:42Z: its wave 4 waited
# only for PD's lease A834bdf, and PD's next lease then ran graded reals on 40 and 55), and Alr again if its wave-1
# run fails. Waves 1 (I88a Aps Alr on 43) and 2 (B1125 Alt on 44) run already. Each wave below is fanned out
# (fan.sh, FAN_SKIP_PAIR=1, FAN_NODES its node) once its conditions hold:
#   3. 43: BRR DS B4096, once wave 1's three leases (A4daa61 A7096e3 Af3e95d) have ended
#   4. 40 or 55, whichever first: A B C, once PD's lease A752901 has ended and no lease for jgong5/ATOM#5384 runs
#      on the node
# and the node's available memory (`free -g`, read over ssh while any lease of this account runs there; a node
# the pool lists free counts as 3000 GB) is at least 900 GB an arm plus 100 GB. Then, if Alr's wave-1 lease
# Af3e95d ended with a non-zero rc (as when the owner's guard43.sh stops it), Alr's dead points go to
# search_admit/stopped/alr_<UTC>/ and Alr is fanned out alone onto the first of 43, 44, 55 and 40 that takes it: at
# most two of this spike's arms there and available memory covering their remaining growth (900 GB each, less
# what they hold now), Alr's 900 GB, 100 GB of headroom and, on 44, 840 GB for #5075's four sims from about
# 12:00Z; 40 and 55 under wave 4's PD condition. Never node 45. Once a wave holds a lease on its node, it
# removes this spike's dead containers left there (not running, not one of its own arms). Exits once every wave
# is fanned out and Alr is settled; each arm's lease ends with its arm (gocpu.sh). Stop it with
# `kill $(cat LOGS/waves2.pid)`: arms already fanned out keep running. Log: LOGS/waves2.out.
set -u
K=$(cd "$(dirname "$0")" && pwd) LOGS=/share_nfs/xingjche/agent_team/scratch/5333/logs
ON=/share_nfs/xingjche/agent_team/setup/onaac.sh ALR_LEASE=Af3e95d PD=A752901
exec >> "$LOGS/waves2.out" 2>&1
echo $$ > "$LOGS/waves2.pid"
# On stderr, so a log line inside $(ready ...) is not taken as its node.
log() { echo "$(date -u +%FT%TZ) waves2: $*" >&2; }
# The dead containers each node holds: 43's four arms (podman stopped them as it lost its pause process), and 55's.
declare -A DEAD=([43]="A B C B1125" [55]="Alt BRR DS B4096")
declare -A ARMS=([3]="BRR DS B4096" [4]="A B C")
declare -A NODES=([3]="43" [4]="40 55")
declare -A AFTER=([3]="A4daa61 A7096e3 Af3e95d" [4]="$PD")
# Memory held back on a node beyond this spike's arms: 44 takes #5075's four sims (about 210 GB each).
declare -A RESERVE=([44]=840)
declare -A OLD LAUNCHED
# On a node: its available GB, the GB this spike's running containers hold, and how many they are.
read -r -d '' PROBE << 'R'
a=$(free -g | awk 'NR==2{print $7}')
podman stats --no-stream --format '{{.Name}} {{.MemUsage}}' 2> /dev/null | awk -v a="$a" '
    /^xingjche_5333_/ { x = $2 + 0; u = $2; gsub(/[0-9.]/, "", u); if (u == "TB") x *= 1000; else if (u == "MB") x /= 1000; s += x; k++ }
    END { print a, int(s), k + 0 }'
R

# The lease gocpu.sh last logged granted to ARM.
granted() { grep -E "gocpu $1: GRANTED A[0-9a-f]+ on mi355-gpu-[0-9]+$" "$LOGS/go_$1.log" 2> /dev/null | tail -1 | awk '{print $5}'; }
status() { $ON agp status 2> /dev/null; }
# A lease has ended once a status that could be read no longer lists it.
lease_gone() {
    local st
    st=$(status)
    [ -n "$st" ] && ! grep -q " $1 " <<< "$st"
}
# Whether PD (jgong5/ATOM#5384) holds no lease on NODE, its lease $PD ended: a status that could be read lists
# none on the node. A lease line names its cards as <node>[...], one per node it spans.
pd_clear() {
    local st
    st=$(status)
    [ -n "$st" ] && ! grep -q " $PD " <<< "$st" && ! grep -E "(^| )$1\[" <<< "$st" | grep -q "jgong5/ATOM#5384"
}
# NODE's probe: available GB, GB this spike's arms hold, their count; a node the pool lists free: 3000 0 0.
probe() {
    local out
    out=$($ON "$1" bash -c "$PROBE" 2> /dev/null)
    [[ ${out%% *} =~ ^[0-9]+$ ]] && { echo "$out"; return 0; }
    status | grep -Eq "^mi355-gpu-$1 +IDLE.* free *$" && { echo "3000 0 0"; return 0; }
    return 1
}

ready() {  # ready WAVE: the node its conditions hold on, if any
    local w=$1 n need have held k l arms
    for l in ${AFTER[$w]}; do lease_gone "$l" || return 1; done
    read -ra arms <<< "${ARMS[$w]}"
    need=$((${#arms[@]} * 900 + 100))
    for n in ${NODES[$w]}; do
        [ "$n" = 45 ] && continue
        [ "$w" = 4 ] && ! pd_clear "$n" && { log "wave 4: node $n holds a #5384 lease"; continue; }
        read -r have held k <<< "$(probe "$n")" || true
        [[ ${have-} =~ ^[0-9]+$ ]] || { log "wave $w: node $n's memory unreadable (no lease of this account there)"; continue; }
        [ "$have" -ge "$need" ] && { echo "$n"; return 0; }
        log "wave $w: node $n has ${have} GB available, needs ${need}"
    done
    return 1
}

alr_fits() {  # alr_fits NODE: whether NODE takes Alr beside this spike's arms there
    local n=$1 have held k need
    if [ "$n" = 40 ] || [ "$n" = 55 ]; then pd_clear "$n" || return 1; fi
    read -r have held k <<< "$(probe "$n")" || true
    [[ ${have-} =~ ^[0-9]+$ ]] || { log "Alr: node $n's memory unreadable"; return 1; }
    need=$((900 * (k + 1) + 100 - held + ${RESERVE[$n]-0}))
    [ "$k" -le 2 ] && [ "$have" -ge "$need" ] && return 0
    log "Alr: node $n has ${have} GB available, this spike's $k arms hold ${held} GB: needs ${need} GB and at most 2 arms"
    return 1
}

clean() {  # clean NODE: this spike's dead containers there, once a lease of this account runs there
    local n=$1 a s
    for a in ${DEAD[$n]-}; do
        [[ " ${LAUNCHED[$n]-} " == *" $a "* ]] && continue
        s=$($ON "$n" podman inspect -f '{{.State.Status}}' "xingjche_5333_$a" 2> /dev/null)
        [ -z "$s" ] || [ "$s" = running ] && continue
        $ON "$n" podman rm -f "xingjche_5333_$a" > /dev/null 2>&1 && log "node $n: removed dead container xingjche_5333_$a ($s)"
    done
}

fan() {  # fan NODE ARM...: fan the arms out onto NODE, then clean NODE once one of them holds a lease there
    local n=$1 a
    shift
    LAUNCHED[$n]="${LAUNCHED[$n]-} $*"
    FAN_NODES=$n FAN_SKIP_PAIR=1 bash "$K/fan.sh" 7h "$@"
    for _ in $(seq 60); do
        for a in "$@"; do [ -n "$(granted "$a")" ] && [ "$(granted "$a")" != "${OLD[$a]-}" ] && break 2; done
        sleep 30
    done
    clean "$n"
}

for a in BRR DS B4096 A B C Alr; do OLD[$a]=$(granted "$a"); done
log "start: waves 3 and 4 pending, Alr's lease $ALR_LEASE watched"
pending="3 4" alr=watch
while [ -n "$pending" ] || [ "$alr" != done ]; do
    for w in $pending; do
        n=$(ready "$w") || continue
        log "wave $w: ${ARMS[$w]} onto node $n"
        fan "$n" ${ARMS[$w]}
        pending=$(tr ' ' '\n' <<< "$pending" | grep -vx "$w" | tr '\n' ' ' | xargs)
    done
    if [ "$alr" = watch ]; then
        rc=$(sed -n "/gocpu Alr: GRANTED $ALR_LEASE /,\$p" "$LOGS/go_Alr.log" | sed -nE 's/.*gocpu Alr: search\.sh rc=([0-9]+)$/\1/p' | tail -1)
        if [ "$rc" = 0 ]; then
            log "Alr ended rc=0: no re-run"
            alr=done
        elif [ -n "$rc" ]; then
            log "Alr ended rc=$rc: it runs again once waves 3 and 4 are fanned out"
            alr=rerun
        fi
    fi
    if [ "$alr" = rerun ] && [ -z "$pending" ]; then
        if [ -z "${moved-}" ]; then
            stamp=$(date -u +%m%d%H%M)
            $ON login bash -c "cd /shared/amdgpu/home/xingjche_qle/agent_team/5333/search_admit && mkdir -p stopped/alr_$stamp &&
                for f in points/Alr-s[0-3] points/Alr-s[0-3].log points/Alr-s[0-3].space.json; do [ -e \"\$f\" ] && mv \"\$f\" stopped/alr_$stamp/; done;
                ls stopped/alr_$stamp | wc -l" || { log "could not move Alr's points"; exit 1; }
            moved=1
        fi
        for n in 43 44 55 40; do
            alr_fits "$n" || continue
            log "Alr onto node $n"
            fan "$n" Alr
            alr=done
            break
        done
    fi
    { [ -n "$pending" ] || [ "$alr" != done ]; } && sleep 120
done
log "every wave fanned out; Alr settled"
