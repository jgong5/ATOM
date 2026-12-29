#!/bin/bash
# SPDX-License-Identifier: MIT
# stage.sh OUT [SHA]: on g27 (git and tar only), what node.sh setup lays out, into the absent directory OUT; then
# `onaac.sh put OUT ~/agent_team/x6596/stage`. OUT/tree.tar: ATOM/, a depth-1 clone of SHA (a full sha; default
# origin/feature/atomcompass_new as last fetched: the integration tip, pinned here for all eight runs) with this
# branch's committed spike/ laid over it untracked, so its HEAD stays SHA; OUT/commit, OUT/spike_head (this branch's
# HEAD); OUT/x6596, the node scripts launch.sh copies to the node, with the pinned commit (x6596/commit) and the
# md5 of each in-tree spike/ file (x6596/intree.md5), so node.sh round can take a tree staged at another spike head.
set -euo pipefail
OUT=${1:?out} W=$(git rev-parse --show-toplevel)
SHA=$(git -C "$W" rev-parse "${2:-origin/feature/atomcompass_new}")
REPO=$(git -C "$W" rev-parse --path-format=absolute --git-common-dir)
[ -e "$OUT" ] && { echo "stage: $OUT exists" >&2; exit 1; }
[ -z "$(git -C "$W" status --porcelain -- spike)" ] || { echo "stage: spike/ has uncommitted changes" >&2; exit 1; }
mkdir -p "$OUT/src/ATOM"
C=$OUT/src/ATOM
git -C "$C" init -q
git -C "$C" fetch -q --depth 1 --upload-pack='git -c uploadpack.allowAnySHA1InWant=true upload-pack' "file://$REPO" "$SHA"
git -C "$C" checkout -q --detach FETCH_HEAD
git -C "$W" archive HEAD spike | tar -x -C "$C"
echo "$SHA" > "$OUT/commit"
git -C "$W" rev-parse HEAD > "$OUT/spike_head"
cp -r "$C/spike/x6596" "$OUT/x6596"
echo "$SHA" > "$OUT/x6596/commit"
# the overlay's files that run in the tree (all of spike/ but x6596/, which runs from the node's W/bin/<head>)
git -C "$W" ls-tree -r --name-only HEAD -- spike | grep -v "^spike/x6596/" | (cd "$C" && xargs md5sum) > "$OUT/x6596/intree.md5"
echo "tree $(git -C "$C" rev-parse HEAD), untracked: $(git -C "$C" status --porcelain | tr '\n' ' ')"
tar -C "$OUT/src" -cf "$OUT/tree.tar" ATOM && rm -rf "$OUT/src"
echo "stage $OUT: commit $SHA, spike $(cat "$OUT/spike_head"), tree.tar md5 $(md5sum < "$OUT/tree.tar" | cut -c1-32)"
