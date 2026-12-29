#!/bin/bash
# intake.sh VER aac:PKG [LAUNCHER=..] [TOKENS="a b c d"] [DIGEST=..] [MANIFEST=..]: on g27, the second landing's package
# checked and imported in one command, without the package leaving AAC (it is for #6597 alone: never copied to another
# cluster or committed). PKG is a path under AAC home; VER the scripts' version on AAC (put.sh) whose intake.py runs.
#   1. intake.py's checks, on AAC's login node over the package in place (manifest, layout, law keys, the launcher's
#      words for the eight points); the report goes to ~/agent_team/s6597/intake/<name>.check.txt and is printed. Any
#      refusing check: nothing is imported, exit 1.
#   2. On AAC: the package copied as ~/agent_team/s6597/hppkg, beside it hppkg.env (HP_LAUNCHER, HP_TOKENS,
#      HP_MANIFEST, HP_MANIFEST_SHA256, HP_SOURCE: what the cell and laws.sh read where the package does not hold it at
#      the default place); the copy is checked by `sha256sum -c` of its manifest. A hppkg already there with the same
#      manifest is kept (exit 0, "already imported"); one with another refuses (exit 2): it is moved aside only by hand,
#      between steps.
# The node layout follows from setup.sh: it copies hppkg and hppkg.env into each tree's in_N, checks the manifest
# there, and checks the laws' key (node/laws.sh). Exit 0 only when the package is imported and verified on AAC.
set -uo pipefail
VER=${1:?scripts version on AAC} PKG=${2:?aac:path}; shift 2
[[ $PKG == aac:* ]] || { echo "intake: the package stays on AAC: give aac:<path under AAC home>"; exit 1; }
O=/share_nfs/xingjche/agent_team/setup/onaac.sh R=agent_team/s6597
P=${PKG#aac:} n=$(basename "${PKG#aac:}")
declare -A A; for a in "$@"; do A[${a%%=*}]=${a#*=}; done
q=; for a in "$@"; do q="$q $(printf '%q' "$a")"; done
$O login bash -c "mkdir -p $R/intake && python3 -B -I $R/$VER/intake.py $P $q > $R/intake/$n.check.txt 2>&1; rc=\$?; cat $R/intake/$n.check.txt; exit \$rc"
rc=$?
[ $rc = 0 ] || { echo "intake: refused, nothing imported (report ~/$R/intake/$n.check.txt on AAC)"; exit 1; }
M=${A[MANIFEST]:-MANIFEST.sha256}
L=${A[LAUNCHER]:-cmds/run_hp_point.sh} T=${A[TOKENS]:-}
out=$($O login bash -c "cd $R || exit 1
  ms=\$(sha256sum < ~/$P/$M | cut -c1-64)
  if [ -e hppkg ]; then
    have=\$(sed -n 's/^HP_MANIFEST_SHA256=//p' hppkg.env 2> /dev/null)
    [ \"\$have\" = \"\$ms\" ] && { echo \"ALREADY \$ms\"; exit 0; }
    echo \"OTHER \${have:-unknown}\"; exit 2
  fi
  [ ! -e hppkg.part ] && [ ! -e hppkg.env.part ] || { echo PARTLEFT; exit 1; }
  cp -a ~/$P hppkg.part && (cd hppkg.part && sha256sum --quiet -c $M) || { echo COPYFAIL; exit 1; }
  { echo \"HP_LAUNCHER='$L'\"; echo \"HP_TOKENS='$T'\"; echo \"HP_MANIFEST='$M'\"
    echo HP_MANIFEST_SHA256=\$ms; echo \"HP_SOURCE='$n'\"; } > hppkg.env.part
  mv hppkg.part hppkg && mv hppkg.env.part hppkg.env && echo \"IMPORTED \$ms\" && cat hppkg.env && md5sum hppkg.env")
rc=$?
echo "$out"
case $out in
  ALREADY*) echo "intake: already imported"; exit 0 ;;
  OTHER*) echo "intake: ~/$R/hppkg holds another package: refused; move it aside by hand between steps"; exit 2 ;;
  IMPORTED*) echo "intake: IMPORTED as ~/$R/hppkg, verified on AAC"; exit 0 ;;
  *) echo "intake: the copy on AAC failed (rc $rc)"; exit 1 ;;
esac
