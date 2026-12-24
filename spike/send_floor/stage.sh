#!/bin/bash
# stage.sh OUT [SHA]: on g27 (git and tar only), what setup.sh lays out on an AAC node, into the absent directory OUT;
# then `onaac.sh put OUT <AAC dir>`. OUT/tree.tar: ATOM/, a depth-1 clone of SHA (a full sha; default this worktree's merge base
# with origin/feature/atomcompass_new, the commit measured) with #4921's spike/ (task-4921 at 91d6f339b, the cells and
# timed.sh) and this branch's committed spike/ (its HEAD, named in OUT/spike_head) laid over it, untracked, so its HEAD
# stays SHA. OUT/m31pd: pit2/m31pd's step-linear
# store (store_xpyd), Store entry and network file, which cell M31PD reads.
set -euo pipefail
OUT=${1:?out} W=$(git rev-parse --show-toplevel) M=/share_nfs/xingjche/m31pd
SHA=${2:-$(git -C "$W" merge-base HEAD origin/feature/atomcompass_new)}
REPO=$(git -C "$W" rev-parse --path-format=absolute --git-common-dir)
[ -e "$OUT" ] && { echo "stage: $OUT exists" >&2; exit 1; }
mkdir -p "$OUT/src/ATOM" "$OUT/m31pd"
C=$OUT/src/ATOM
git -C "$C" init -q
git -C "$C" fetch -q --depth 1 --upload-pack='git -c uploadpack.allowAnySHA1InWant=true upload-pack' "file://$REPO" "$SHA"
git -C "$C" checkout -q --detach FETCH_HEAD
git -C "$W" archive 91d6f339bd spike | tar -x -C "$C"
git -C "$W" archive HEAD spike | tar -x -C "$C"
git -C "$W" rev-parse HEAD > "$OUT/spike_head"
echo "tree $(git -C "$C" rev-parse HEAD), untracked: $(git -C "$C" status --porcelain | tr '\n' ' ')"
tar -C "$OUT/src" -cf "$OUT/tree.tar" ATOM && rm -rf "$OUT/src"
cp -a "$M/store_xpyd" "$OUT/m31pd/" && cp "$M/store_entry/mooncake_store.json" "$M/net/pit2-link.json" "$OUT/m31pd/"
ls -la "$OUT" "$OUT/m31pd"
