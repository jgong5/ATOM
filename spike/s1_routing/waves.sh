#!/bin/bash
# waves.sh: from g27, S1's 44 points again after nodes 55 and 43 ran out of memory (12-23 05:06Z and 05:12Z), in
# four waves of at most three arms a node (about 850 GB an arm at its peak), each fanned out (fan.sh,
# FAN_SKIP_PAIR=1, FAN_NODES its node) once its conditions hold:
#   1. 43: A B C
#   2. 44: B1125 Alt, once perzhang's lease A93b489 has ended
#   3. 43: BRR DS B4096, once wave 1's arms have ended
#   4. 40 or 55, whichever first: I88a Aps Alr, once PD's lease A834bdf (P on 55, D on 40) has ended
# and the node's available memory (`free -g`, read over ssh while any lease of this account runs there; a node
# the pool lists free counts as 3000 GB) is at least 900 GB an arm plus HEADROOM_GB (default 100: three arms need
# 2800 of a node's 3023). Never node 45. First it moves the 32 points the two kills left into
# search_admit/stopped/oom_1223/; once a wave holds a lease on its node, it removes this spike's dead containers
# left there (not running, not one of its own arms). Exits once every wave is fanned out; each arm's lease ends
# with its arm (gocpu.sh). Stop it with `kill $(cat LOGS/waves.pid)`: arms already fanned out keep running.
# Log: LOGS/waves.out.
set -u
K=$(cd "$(dirname "$0")" && pwd) LOGS=/share_nfs/xingjche/agent_team/scratch/5333/logs
ON=/share_nfs/xingjche/agent_team/setup/onaac.sh
HEADROOM_GB=${HEADROOM_GB:-100}
exec >> "$LOGS/waves.out" 2>&1
echo $$ > "$LOGS/waves.pid"
# On stderr, so a log line inside $(ready ...) is not taken as its node.
log() { echo "$(date -u +%FT%TZ) waves: $*" >&2; }
# The dead containers each node holds: 43's four arms (podman stopped them as it lost its pause process), and 55's.
declare -A DEAD=([43]="A B C B1125" [55]="Alt BRR DS B4096")
declare -A ARMS=([1]="A B C" [2]="B1125 Alt" [3]="BRR DS B4096" [4]="I88a Aps Alr")
declare -A NODES=([1]="43" [2]="44" [3]="43" [4]="40 55")
declare -A AFTER=([2]="A93b489" [4]="A834bdf")
declare -A OLD LAUNCHED

# The lease gocpu.sh last logged granted to ARM, and whether it has released it.
granted() { grep -E "gocpu $1: GRANTED A[0-9a-f]+ on mi355-gpu-[0-9]+$" "$LOGS/go_$1.log" 2> /dev/null | tail -1 | awk '{print $5}'; }
ended() {
    local l
    l=$(granted "$1")
    [ -n "$l" ] && [ "$l" != "${OLD[$1]-}" ] && grep -q "gocpu $1: released $l" "$LOGS/go_$1.log"
}
avail() { $ON "$1" bash -c "free -g | awk 'NR==2{print \$7}'" 2> /dev/null; }
status() { $ON agp status 2> /dev/null; }
# A lease has ended once a status that could be read no longer lists it.
lease_gone() {
    local st
    st=$(status)
    [ -n "$st" ] && ! grep -q " $1 " <<< "$st"
}

for a in ${ARMS[*]}; do OLD[$a]=$(granted "$a"); done
log "start; moving the killed points aside"
$ON login bash -c 'cd /shared/amdgpu/home/xingjche_qle/agent_team/5333/search_admit && mkdir -p stopped/oom_1223 &&
    for a in A B C B1125 Alt BRR DS B4096; do for f in points/$a-s[0-3] points/$a-s[0-3].log points/$a-s[0-3].space.json; do
        [ -e "$f" ] && mv "$f" stopped/oom_1223/; done; done; ls stopped/oom_1223 | wc -l' || { log "could not move the points"; exit 1; }

ready() {  # ready WAVE: the node its conditions hold on, if any
    local w=$1 n need have a arms
    [ -n "${AFTER[$w]-}" ] && ! lease_gone "${AFTER[$w]}" && return 1
    if [ "$w" = 3 ]; then
        for a in ${ARMS[1]}; do ended "$a" || return 1; done
    fi
    read -ra arms <<< "${ARMS[$w]}"
    need=$((${#arms[@]} * 900 + HEADROOM_GB))
    for n in ${NODES[$w]}; do
        [ "$n" = 45 ] && continue
        have=$(avail "$n")
        # No lease of this account there to read it through: a node the pool lists free holds nothing else.
        [[ $have =~ ^[0-9]+$ ]] || { status | grep -Eq "^mi355-gpu-$n +IDLE.* free *$" && have=3000; }
        [[ $have =~ ^[0-9]+$ ]] || { log "wave $w: node $n's memory unreadable (no lease of this account there)"; continue; }
        [ "$have" -ge "$need" ] && { echo "$n"; return 0; }
        log "wave $w: node $n has ${have} GB available, needs ${need}"
    done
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

pending="1 2 3 4"
while [ -n "$pending" ]; do
    for w in $pending; do
        n=$(ready "$w") || continue
        log "wave $w: ${ARMS[$w]} onto node $n"
        LAUNCHED[$n]="${LAUNCHED[$n]-} ${ARMS[$w]}"
        FAN_NODES=$n FAN_SKIP_PAIR=1 bash "$K/fan.sh" 7h ${ARMS[$w]}
        # Once one of its arms holds a lease there, the node's dead containers can be reached.
        for _ in $(seq 60); do
            for a in ${ARMS[$w]}; do [ -n "$(granted "$a")" ] && [ "$(granted "$a")" != "${OLD[$a]-}" ] && break 2; done
            sleep 30
        done
        clean "$n"
        pending=$(tr ' ' '\n' <<< "$pending" | grep -vx "$w" | tr '\n' ' ' | xargs)
    done
    [ -n "$pending" ] && sleep 120
done
log "every wave fanned out"
