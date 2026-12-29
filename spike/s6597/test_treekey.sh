#!/bin/bash
# test_treekey.sh: node/treekey.sh's tree_diff on stub node trees (bash only, g27): a tree with this head's cell and
# layers is usable; a changed cell, other layers, a traced tree missing #5855's layer or another stage.sh is listed.
set -u
H=$(cd "$(dirname "$0")" && pwd) T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
. "$H/node/treekey.sh"
ok=0 n=0
mk() {  # DIR TRACED LAYERS
  mkdir -p "$1/ATOM/spike/cells" "$1/ATOM/spike/s6597"; cp "$H/cells/HPP.sh" "$1/ATOM/spike/cells/HPP.sh"; cp "$H/stage.sh" "$1/ATOM/spike/s6597/stage.sh"
  printf 'TRACED=%s\nLAYERS="%s"\n' "$2" "$3" > "$1/tree.env"
}
case_() { n=$((n + 1)); if [ "$1" = "$2" ]; then ok=$((ok + 1)); echo "PASS $3"; else echo "FAIL $3: '$2'"; fi; }
mk "$T/a" 0 "2890659183 e021701d28"; case_ "" "$(tree_diff "$T/a" "$H")" "a tree with this head's cell and layers is usable"
mk "$T/b" 1 "2890659183 e021701d28 39025cc330"; case_ "" "$(tree_diff "$T/b" "$H")" "a traced tree with #5855's layer is usable"
mk "$T/c" 1 "2890659183 e021701d28"; case_ 1 "$(tree_diff "$T/c" "$H" | grep -c 'spike layers')" "a traced tree without #5855's layer is listed"
mk "$T/d" 0 "2890659183 e021701d28"; echo '# changed' >> "$T/d/ATOM/spike/cells/HPP.sh"
case_ 1 "$(tree_diff "$T/d" "$H" | grep -c 'HPP.sh md5')" "a changed cell is listed"
mk "$T/e" 0 "2890659183 e021701d28"; echo '# changed' >> "$T/e/ATOM/spike/s6597/stage.sh"
case_ 1 "$(tree_diff "$T/e" "$H" | grep -c 'stage.sh md5')" "a tree built by another stage.sh is listed"
echo "$ok/$n pass"; [ $ok = $n ]
