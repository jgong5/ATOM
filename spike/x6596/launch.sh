#!/bin/bash
# SPDX-License-Identifier: MIT
# launch.sh NODE MODE ARG...: on g27, node.sh MODE ARG... on mi355-gpu-NODE (under its lease), detached, from a
# node-local copy of the stage's scripts: ~/agent_team/x6596/stage/x6596 copied to the node's W/bin/<spike head>
# (an existing copy must match, file for file). Prints node.sh's pid. ONAAC names onaac.sh.
set -euo pipefail
NODE=${1:?node} MODE=${2:?mode}
shift 2
ONAAC=${ONAAC:-/share_nfs/xingjche/agent_team/setup/onaac.sh}
"$ONAAC" "$NODE" bash -c 'set -eu
H=$HOME/agent_team/x6596/stage W=/media/NVME/var/tmp/$USER/spk/4922/x6596
D=$W/bin/$(cat $H/spike_head)
if [ -d $D ]; then diff -r $H/x6596 $D > /dev/null || { echo "launch: $D differs from the stage" >&2; exit 1; }
else mkdir -p $W/bin && cp -r $H/x6596 $D.part && mv $D.part $D; fi
m=$1; shift
cd /tmp; setsid nohup bash $D/node.sh $m "$@" > $W/$m.nohup 2>&1 < /dev/null &
echo "node.sh $m pid $! from $D"' launch "$MODE" "$@"
