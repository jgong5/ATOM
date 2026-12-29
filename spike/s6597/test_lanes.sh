#!/bin/bash
# test_lanes.sh: lanes.py on the grants watch.sh can meet (python3 -I, g27): a whole node, a 3-card and a 1-card grant,
# a non-contiguous one, and the refusals. "N/N pass".
set -u
H=$(cd "$(dirname "$0")" && pwd) ok=0 n=0
case_() {  # WANT DESCRIPTION ARGS...: WANT a substring of the output
  local want=$1 what=$2; shift 2; local out; out=$(python3 -I "$H/lanes.py" "$@" | tr '\n' ' ')
  n=$((n + 1)); if [[ $out == *"$want"* ]]; then ok=$((ok + 1)); echo "PASS $what"; else echo "FAIL $what: $out"; fi
}
case_ "SHARED=1 A_CPUS=0-15 A_SIBS=128-143 B_CPUS=32-47 B_SIBS=160-175 OURS=63,191 MEMNODE=0 SOCKCPUS=0-63,128-191" \
  "whole node, socket 0, timed" 0-127 128-255 timed 0
case_ "A_CPUS=64-79 A_SIBS=192-207 B_CPUS= B_SIBS= OURS=127,255 MEMNODE=1 SOCKCPUS=64-127,192-255" "whole node, socket 1, prep" 0-127 128-255 prep 1
case_ "SHARED=0 A_CPUS=16-31 A_SIBS=144-159 B_CPUS=32-47 B_SIBS=160-175 OURS=191 MEMNODE=0 SOCKCPUS=0-63,128-191" \
  "3 cards 16-63, timed" 16-63 144-191 timed
case_ "A_CPUS=0-15 A_SIBS=128-143 B_CPUS=32-47 B_SIBS=160-175 OURS=191" "3 cards 0-15,32-63 (not contiguous)" 0-15,32-63 128-143,160-191 timed
case_ "A_CPUS=112-127 A_SIBS=240-254 B_CPUS= B_SIBS= OURS=255 MEMNODE=1 SOCKCPUS=64-127,192-255" "1 card 112-127, prep" 112-127 240-255 prep
case_ "REFUSE: the lease holds 16 cores (48-63); step timed needs 32" "1 card cannot time two lanes" 48-63 176-191 timed
case_ "REFUSE: the lease's cores 48-79 span both sockets" "a grant across sockets" 48-79 176-207 timed
case_ "REFUSE: a whole-node lease is shared" "whole node without a socket" 0-127 128-255 timed
case_ "REFUSE: the siblings 191 of our cores" "housekeeping sibling not the lease's" 16-63 144-175 timed
# a 7-card lease shared with #6596 (ctrix, 12-29), card 5's 16 cores (80-95) missing: SOCK=0 takes the shared branch
case_ "SHARED=1 A_CPUS=0-15 A_SIBS=128-143 B_CPUS=32-47 B_SIBS=160-175 OURS=63,191 MEMNODE=0 SOCKCPUS=0-63,128-191" \
  "7 cards shared, socket 0" 0-79,96-127 128-207,224-255 timed 0
case_ "REFUSE: a shared lease: our CPUs 32-47,160-175 on socket 0" "shared, our lane B's cores not granted" 0-31,48-127 128-159,176-255 timed 0
case_ "REFUSE: the lease's cores 0-79,96-127 span both sockets" "7 cards without SOCK" 0-79,96-127 128-207,224-255 timed
echo "$ok/$n pass"; [ $ok = $n ]
