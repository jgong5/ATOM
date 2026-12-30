# profile.sh (sourced by node/lane.sh and node/claim_lane.sh): P's OFFLOAD_PROFILE a tree's run has (owner 12-30 15:22:
# timing runs drop it from P's words, cells/HPP.sh from v12b on), so a post of the other state is never taken as done.
# KEEP_PROFILE_TREES, tree names: their runs keep it on, timed ones too (lane.sh hands them HPP_KEEP_OFFLOAD_PROFILE=1,
# which HPP.sh honours); unset, the VER's keep_profile_trees.txt (every tree timed or checked with it on before v12b),
# set empty, none.
keeps_profile() {  # TREE: in the keep list
  local list=${KEEP_PROFILE_TREES-$(grep -v '^#' "$V/keep_profile_trees.txt" 2> /dev/null | tr '\n' ' ')}
  [[ " $list " == *" $1 "* ]]
}
want_profile() {  # TREE KIND: on / off (rules.offload_profile's), as this run has it: on with a cell from before v12b
  # (it kept the package's OFFLOAD_PROFILE=1), for a tree of the keep list, or an untimed run whose RUN_ENV keeps it;
  # off otherwise
  local b=${B:-/media/NVME/var/tmp/$USER/spk/4921}
  if ! grep -q HPP_KEEP_OFFLOAD_PROFILE "$b/tree/$1/ATOM/spike/cells/${CELL:-HPP}.sh" 2> /dev/null; then echo on
  elif keeps_profile "$1"; then echo on
  elif [ "$2" != timed ] && [[ " ${RUN_ENV:-} " =~ \ HPP_KEEP_OFFLOAD_PROFILE=[^\ ] ]]; then echo on
  else echo off; fi
}
post_profile() {  # POST: its state (rules.offload_profile: a post from before the field, on; None when not recorded)
  python3 -B -I -c 'import json, sys
sys.path.insert(0, sys.argv[2])
import rules
print(rules.offload_profile(json.load(open(sys.argv[1]))))' "$1" "$V" 2> /dev/null || echo unreadable
}
