#!/bin/bash
# post5855.sh CPU TAG...: on the node, after node5855.sh's lanes end: crit.py over each traced run RUNS/TAG (one CPU of
# the lease, the host's python3), then its small files to AAC home RES/TAG (RES default ~/agent_team/s5855/results): crit.txt and
# crit.json, result.json, timed.log, env.txt, the client's wall, aiperf.log, the authority's summary of the graded
# client run (grants and requests by LP), and the frames' sizes. The frames stay on
# the node's NVMe (B/runs_5855/TAG/frames). jgong5/ATOM#5855.
set -u
CPU=$1; shift
B=/media/NVME/var/tmp/$USER/spk/4921 R=/media/NVME/var/tmp/$USER/spk/4921/runs_5855 T=$B/tree/${N:-s5855}/ATOM
for tag in "$@"; do
  r=$R/$tag o=${RES:-$HOME/agent_team/s5855/results}/$tag
  mkdir -p $o
  taskset -c $CPU python3 -I $T/spike/crit_k2/crit.py $r --json $r/crit.json > $r/crit.txt 2>&1
  echo "$(date -u +%FT%TZ) $tag crit rc=$?"
  cp $r/crit.txt $r/crit.json $r/result.json $r/timed.log $r/env.txt $r/sim/client_wall.json $o/ 2>/dev/null
  find $r/sim -name aiperf.log -exec cp {} $o/ \; -quit
  last=$(ls -d $r/sim/client-* 2>/dev/null | sort -t- -k2 -n | tail -1)
  [ -n "$last" ] && cp $last/summary.json $o/client_summary.json 2>/dev/null
  du -sh $r/frames > $o/frames_size.txt
  ls $r/frames | wc -l >> $o/frames_size.txt
done
