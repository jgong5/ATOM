#!/bin/bash
# store_pack.sh NAME CPUS [TAR...]: on an AAC node under ctrix's lease (pinned to CPUS, nice 10, untimed), jgong5/ATOM#6597's
# merged token-ids store: node/store_merge.py over this node's lane stores (B/tok_6597_T<job> of the timing lanes and
# B/tok_6597_I<job> of the repeat lanes, every one there) and each TAR given (another node's pack, or the store a run
# started from), into B/NAME; then its tar, ~/agent_team/s6597/prep/pathA/NAME.tar, and NAME.txt beside it
# ("STORE_N=... STORE_DIGEST=..." and "CONFLICTS=0"). A run takes it by STORE=NAME STORE_TAR=<the tar> STORE_N STORE_DIGEST
# and, its points warm from the start, TASK_TRIES=1 (claim_lane.sh's gate: one try's estimate; a try rules.py still
# judges cold is run again as before). Refuses a NAME not tokM*, one that exists here or on AAC, any conflict (a name
# whose bytes differ between two sources), and a node where a lane, claim lane or ident job of ours runs (pgrep). Merge
# a second node by passing the first node's tar.
set -euo pipefail
NAME=${1:?NAME (tokM...)} CPUS=${2:?CPUS}; shift 2
[[ $NAME =~ ^tokM[A-Za-z0-9_]*$ ]] || { echo "store_pack: NAME $NAME is not tokM..." >&2; exit 2; }
B=/media/NVME/var/tmp/$USER/spk/4921 H=$HOME/agent_team/s6597 V=$(cd "$(dirname "$0")/.." && pwd)
P=$H/prep/pathA
[ ! -e "$B/$NAME" ] && [ ! -e "$P/$NAME.tar" ] || { echo "store_pack: $B/$NAME or $P/$NAME.tar exists" >&2; exit 2; }
live=$(pgrep -u "$USER" -fa '[n]ode/(lane|claim_lane|ident)\.sh' || true)  # their stores are written or emptied while they run
[ -z "$live" ] || { echo "store_pack: a lane or ident job runs on this node, refused: $(echo "$live" | tr '\n' '|' | cut -c1-400)" >&2; exit 2; }
mkdir -p "$P"
srcs=(); for d in "$B"/tok_6597_T* "$B"/tok_6597_I*; do [ -d "$d/cc.token_ids" ] && srcs+=("$d"); done
srcs+=("$@")
[ ${#srcs[@]} -gt 0 ] || { echo "store_pack: no lane store here and no tar given" >&2; exit 2; }
echo "store_pack $NAME on $(hostname -s): ${srcs[*]}"
taskset -c "$CPUS" nice -n 10 python3 -B -I "$V/node/store_merge.py" "$B/$NAME" "${srcs[@]}" | tee "$B/$NAME.merge.txt"
taskset -c "$CPUS" nice -n 10 tar -C "$B/$NAME" -cf "$P/$NAME.tar.part" cc.token_ids warmed.txt
mv "$P/$NAME.tar.part" "$P/$NAME.tar"
{ grep -E '^STORE_N=' "$B/$NAME.merge.txt"; grep -E '^CONFLICTS=' "$B/$NAME.merge.txt"; md5sum < "$P/$NAME.tar" | sed 's/ .*//;s/^/TAR_MD5=/'; } > "$P/$NAME.txt"
echo "packed: $P/$NAME.tar"; cat "$P/$NAME.txt"
