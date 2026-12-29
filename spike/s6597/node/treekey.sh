# treekey.sh, sourced by setup.sh and drive.sh: tree_diff TREE_DIR SCRIPTS prints what in a node tree differs from what
# these scripts expect inside the container, nothing when it is usable. A tree is kept across spike heads (a head that
# changes only the host-side scripts, such as table.py, post6597.py or lane.sh) when what runs inside the container is
# the same: the spike layers (tree.env's LAYERS, against stage.sh's L4921, L5758 and, for a traced tree, L5855) and
# the cell spike/cells/HPP.sh (its md5 against the scripts' cells/HPP.sh), and the stage.sh that built the tree (its
# copy in the tree's spike/s6597, against the scripts'): its edits inside the tree (the trace shim, the phase match,
# the module renames, the HAS_* facts). The ATOM commit is checked against the stage
# by setup.sh. Stdlib tools only.
tree_diff() {
  local d=$1 v=$2 want have a b
  [ -s "$d/tree.env" ] || { echo "no tree.env"; return; }
  want=$(sed -n 's/^L4921=\([0-9a-f]*\) L5758=\([0-9a-f]*\) L5855=\([0-9a-f]*\)$/\1 \2 \3/p' "$v/stage.sh")
  [ "$(sed -n 's/^TRACED=//p' "$d/tree.env")" = 1 ] || want=${want% *}
  have=$(sed -n 's/^LAYERS="\(.*\)"$/\1/p' "$d/tree.env")
  [ "$have" = "$want" ] || echo "spike layers $have, the scripts' $want"
  a=$(md5sum < "$d/ATOM/spike/cells/HPP.sh" 2> /dev/null | cut -c1-32) b=$(md5sum < "$v/cells/HPP.sh" | cut -c1-32)
  [ "$a" = "$b" ] || echo "spike/cells/HPP.sh md5 ${a:-missing}, the scripts' $b"
  a=$(md5sum < "$d/ATOM/spike/s6597/stage.sh" 2> /dev/null | cut -c1-32) b=$(md5sum < "$v/stage.sh" | cut -c1-32)
  [ "$a" = "$b" ] || echo "stage.sh md5 ${a:-missing} (its edits inside the tree), the scripts' $b"
}
