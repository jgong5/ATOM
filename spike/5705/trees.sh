#!/bin/bash
# trees.sh: #5705's two arms as git checkouts, put to AAC ~/agent_team/trees/5705@<head>/{H,B}/ATOM. Run on
# pit2-p03-g27 from this tree's root once the head is committed. H is this head. B is H plus `git revert` of #5703's
# 9527c3c3b, committed under a fixed name, address and date, so every run at one head makes the same B sha.
set -u
REV=9527c3c3b084dd8627d7c0654e28b7f46c482c1e ONAAC=/share_nfs/xingjche/agent_team/setup/onaac.sh
MAIN=$(git rev-parse --path-format=absolute --git-common-dir) && H=$(git rev-parse HEAD) || exit 1
[ -z "$(git status --porcelain)" ] || { echo "trees: commit the head first"; exit 1; }
W=${TMPDIR:-/tmp}/xingjche_5705/${H:0:10}
rm -rf "$W"
for a in H B; do
  git init -q "$W/$a/ATOM" && git -C "$W/$a/ATOM" fetch -q --depth 1 "file://$MAIN" "$H" \
    && git -C "$W/$a/ATOM" checkout -q FETCH_HEAD || exit 1
done
export GIT_AUTHOR_NAME=spike-5705 GIT_AUTHOR_EMAIL=spike-5705@invalid GIT_AUTHOR_DATE=2026-12-27T00:00:00Z
export GIT_COMMITTER_NAME=spike-5705 GIT_COMMITTER_EMAIL=spike-5705@invalid GIT_COMMITTER_DATE=2026-12-27T00:00:00Z
git -C "$W/B/ATOM" fetch -q --depth 2 "file://$MAIN" $REV && git -C "$W/B/ATOM" revert --no-edit $REV > /dev/null || exit 1
git -C "$W/B/ATOM" show --stat --format='H %P%nB %H %s' HEAD
$ONAAC put "$W" "agent_team/trees/5705@${H:0:10}" && rm -rf "$W"
