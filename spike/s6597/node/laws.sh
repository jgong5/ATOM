#!/bin/bash
# laws.sh: in an untimed setup container, from /, the second landing's law store for tree T (inputs IN = in_N), into
# IN/laws/HP with its four tokens in IN/laws/HP.tokens and the tree's ATOM digest in IN/atom_digest.txt. The source
# is IN/hppkg/law_store with the tokens IN/hppkg/cmds/tokens.txt ("P-step D-step P-host D-host"), read only.
#   layout tip   (the stack): re-keyed without a refit to T's ATOM digest by T's own scripts/compass/pair/rekey.py,
#                its software stack kept, as #5758's k2laws.sh re-keys K2's store; the new tokens replace the old;
#   layout atom  (the snapshot, which has no rekey.py): copied as delivered; refused unless some entry names T's digest,
#                so a store keyed to another tree stops here, not in the run.
# The side laws stay in IN/hppkg where the launcher names them.
set -euo pipefail
T=${T:?tree} IN=${IN:?inputs}
. "$T/../tree.env"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T
cd /
case $LAYOUT in
  tip) D=$(python3 -c 'from compass.engines.atom.run import atom_digest; print(atom_digest())') ;;
  atom) D=$(python3 -c 'from atom.compass.run import atom_digest; print(atom_digest())') ;;
  *) echo "laws: layout $LAYOUT"; exit 1 ;;
esac
echo "$D" > "$IN/atom_digest.txt"
SRC=$IN/hppkg/law_store
[ -s "$IN/hppkg.env" ] && . "$IN/hppkg.env"  # intake.sh's HP_TOKENS, where the package has no cmds/tokens.txt
read -r SP SD HP HD <<< "${HP_TOKENS:-$(cat "$IN/hppkg/cmds/tokens.txt")}"
[ -n "${HD:-}" ] || { echo "laws: no four tokens (hppkg.env HP_TOKENS or hppkg/cmds/tokens.txt)"; exit 1; }
echo "tree $T ($SHA, layout $LAYOUT), ATOM digest $D, store $SRC, step $SP $SD, host $HP $HD"
rm -rf "$IN/laws/HP" "$IN/laws/HP.tokens"; mkdir -p "$IN/laws"
if [ "$LAYOUT" = tip ]; then
  STACK=$(python3 -I -c 'import glob, json, sys
s = {json.load(open(e))["key"].get("software_stack") for e in glob.glob(sys.argv[1] + "/*/*/entry.json")} - {None}
sys.exit(f"laws: stacks {s}") if len(s) != 1 else print(s.pop())' "$SRC")
  rm -rf /tmp/rekey_HP; cp -a "$SRC" /tmp/rekey_HP
  find /tmp/rekey_HP -xtype l -print -delete | sed 's/^/dropped dangling link: /'
  python3 "$T/scripts/compass/pair/rekey.py" /tmp/rekey_HP "$IN/laws/HP" "$D" "$STACK" "$SP" "$SD" -- "$HP" "$HD" |
    tee "$IN/laws/HP.rekey.log"
  rm -rf /tmp/rekey_HP
  grep '^TOKENS' "$IN/laws/HP.rekey.log" | cut -d' ' -f2- > "$IN/laws/HP.tokens"
else
  cp -a "$SRC" "$IN/laws/HP"
  n=$(grep -rl --include=entry.json -F "$D" "$IN/laws/HP" | wc -l)
  [ "$n" -gt 0 ] || { echo "laws: no entry of $SRC names this tree's digest $D: refused (a store keyed to another tree)"; exit 1; }
  echo "$SP $SD $HP $HD" > "$IN/laws/HP.tokens"
  echo "store copied as delivered: $n entries name digest $D"
fi
[ "$(wc -w < "$IN/laws/HP.tokens")" = 4 ] || { echo "laws: HP.tokens does not hold four tokens"; exit 1; }
echo "laws of $T: HP tokens $(cat "$IN/laws/HP.tokens")"
