#!/bin/bash
# put.sh VER: on g27, this spike's committed scripts at HEAD and the files reuse.md5 pins, as AAC's
# ~/agent_team/s6597/VER/ (the node scripts' source; drive.sh copies it to the node). Refuses uncommitted changes, a
# pinned file whose md5 differs, and a VER that exists on AAC: a running step's scripts are never rewritten.
set -euo pipefail
VER=${1:?version, e.g. v1}
W=$(git rev-parse --show-toplevel) H=$(cd "$(dirname "$0")" && pwd) O=/share_nfs/xingjche/agent_team/setup/onaac.sh
SRC=/share_nfs/xingjche/agent_team/scratch/orch/batch_s_t0
[ -z "$(git -C "$W" status --porcelain -- spike/s6597)" ] || { echo "put: spike/s6597 has uncommitted changes" >&2; exit 1; }
$O login test ! -e "agent_team/s6597/$VER" || { echo "put: ~/agent_team/s6597/$VER exists on AAC" >&2; exit 1; }
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
git -C "$W" archive HEAD spike/s6597 | tar -x -C "$D"; mv "$D/spike/s6597" "$D/$VER"
while read -r md5 src dest; do
  [[ -z $md5 || $md5 == \#* ]] && continue
  [ "$(md5sum < "$SRC/$src" | cut -c1-32)" = "$md5" ] || { echo "put: $SRC/$src is not md5 $md5" >&2; exit 1; }
  cp "$SRC/$src" "$D/$VER/$dest"
done < "$H/reuse.md5"
git -C "$W" rev-parse HEAD > "$D/$VER/spike_head"
(cd "$D/$VER" && find . -type f ! -name MD5SUMS -print0 | sort -z | xargs -0 md5sum > MD5SUMS)
$O put "$D/$VER" "agent_team/s6597/$VER"
echo "put ~/agent_team/s6597/$VER at $(cat "$D/$VER/spike_head"): $(wc -l < "$D/$VER/MD5SUMS") files"
