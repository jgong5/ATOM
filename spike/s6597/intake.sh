#!/bin/bash
# intake.sh PKG [LAUNCHER=..] [TOKENS="a b c d"] [DIGEST=..] [MANIFEST=..]: on g27, the second landing's package checked
# and imported in one command. PKG is a g27 directory, or aac:<path under AAC home>, first fetched (onaac.sh get) to
# /share_nfs/xingjche/agent_team/scratch/6597/intake/<name>.
#   1. intake.py's checks (manifest, layout, law keys, the launcher's words for the eight points); the report goes to
#      scratch/6597/intake/<name>.check.txt. Any refusing check: nothing is imported, exit 1, the refusing lines printed.
#   2. AAC: the package as ~/agent_team/s6597/hppkg, beside it hppkg.env (HP_LAUNCHER, HP_TOKENS, HP_MANIFEST_SHA256:
#      what the cell and laws.sh read where the package does not hold it at the default place). A hppkg already there
#      with the same manifest is kept (exit 0, "already imported"); one with another manifest refuses (exit 2): the old
#      one is moved aside only by hand, between steps. Then `sha256sum -c` of the manifest on AAC.
# The node layout follows from setup.sh: it copies hppkg and hppkg.env into each tree's in_N, checks the manifest there,
# and keys the laws (node/laws.sh). Exit 0 only when the package is imported and verified on AAC.
set -uo pipefail
PKG=${1:?package dir or aac:path}; shift
H=$(cd "$(dirname "$0")" && pwd) O=/share_nfs/xingjche/agent_team/setup/onaac.sh I=/share_nfs/xingjche/agent_team/scratch/6597/intake
mkdir -p "$I"
if [[ $PKG == aac:* ]]; then
  n=$(basename "${PKG#aac:}"); [ -e "$I/$n" ] && { echo "intake: $I/$n exists: use it as PKG, or move it"; exit 1; }
  $O get "${PKG#aac:}" "$I/$n" || { echo "intake: fetching ${PKG#aac:} failed"; exit 1; }
  PKG=$I/$n
fi
PKG=$(cd "$PKG" && pwd) n=$(basename "$PKG")
python3 -I "$H/intake.py" "$PKG" "$@" > "$I/$n.check.txt" 2>&1; rc=$?
cat "$I/$n.check.txt"
[ $rc = 0 ] || { echo "intake: refused, nothing imported (report $I/$n.check.txt)"; exit 1; }
declare -A A; for a in "$@"; do A[${a%%=*}]=${a#*=}; done
M=$PKG/${A[MANIFEST]:-MANIFEST.sha256}
ms=$(sha256sum < "$M" | cut -c1-64)
tok=${A[TOKENS]:-$(cat "$PKG/cmds/tokens.txt" 2> /dev/null)}
there=$($O login bash -c 'f=~/agent_team/s6597/hppkg.env; [ -s "$f" ] && sed -n "s/^HP_MANIFEST_SHA256=//p" "$f" || { [ -e ~/agent_team/s6597/hppkg ] && echo unknown; }')
if [ "$there" = "$ms" ]; then echo "intake: already imported (manifest sha256 $ms)"; exit 0; fi
[ -z "$there" ] || { echo "intake: ~/agent_team/s6597/hppkg holds another package (manifest $there): refused; move it aside by hand between steps"; exit 2; }
E=$(mktemp -d); trap 'rm -rf "$E"' EXIT
{ echo "HP_LAUNCHER=${A[LAUNCHER]:-cmds/run_hp_point.sh}"; echo "HP_TOKENS=\"$(echo $tok)\""; echo "HP_MANIFEST=$(basename "$M")"
  echo "HP_MANIFEST_SHA256=$ms"; echo "HP_SOURCE=$n"; } > "$E/hppkg.env"
$O put "$PKG" agent_team/s6597/hppkg.part && $O login bash -c 'cd ~/agent_team/s6597 && mv hppkg.part hppkg' &&
  $O put "$E" agent_team/s6597/hppkg_env.part && $O login bash -c 'cd ~/agent_team/s6597 && mv hppkg_env.part/hppkg.env hppkg.env && rmdir hppkg_env.part' ||
  { echo "intake: copying to AAC failed"; exit 1; }
v=$($O login bash -c "cd ~/agent_team/s6597/hppkg && sha256sum --quiet -c '$(basename "$M")' && echo VERIFIED")
[ "$(echo "$v" | tail -1)" = VERIFIED ] || { echo "intake: the AAC copy fails its manifest: $v"; exit 1; }
cat "$E/hppkg.env"
echo "intake: IMPORTED as ~/agent_team/s6597/hppkg, verified on AAC (manifest sha256 $ms)"
