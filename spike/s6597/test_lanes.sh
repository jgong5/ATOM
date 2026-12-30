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
# a Slurm grant across both sockets (ctrix, 12-30: 0-31,112-127): an untimed step takes the socket holding more of its
# cores, lane A staying 0-15; a timed one refuses, as before
case_ "SHARED=0 A_CPUS=0-15 A_SIBS=128-143 B_CPUS=16-31 B_SIBS=144-158 OURS=159 MEMNODE=0 SOCKCPUS=0-63,128-191" \
  "prep on 0-31,112-127 (both sockets): socket 0's 32 cores" 0-31,112-127 128-159,240-255 prep
case_ "A_CPUS=0-15 A_SIBS=128-143 B_CPUS=16-31" "setup on the same grant: the same" 0-31,112-127 128-159,240-255 setup
case_ "REFUSE: the lease's cores 0-31,112-127 span both sockets" "timed on that grant: refused, unchanged" 0-31,112-127 128-159,240-255 timed
case_ "A_CPUS=64-79 A_SIBS=192-207 B_CPUS=80-95 B_SIBS=208-223 OURS=255 MEMNODE=1 SOCKCPUS=64-127,192-255" \
  "prep on 48-63,64-127: socket 1, the larger part" 48-63,64-127 176-191,192-255 prep
# the YIELD flag (lease_flags.sh): agp mine's flag column only, never the purpose
. "$H/lease_flags.sh"
flag_() {  # WANT(yes|no) DESCRIPTION LINE
  local got=no; yield_flag "$3" && got=yes
  n=$((n + 1)); if [ "$got" = "$1" ]; then ok=$((ok + 1)); echo "PASS $2"; else echo "FAIL $2: $got ($(lease_flags "$3"))"; fi
}
flag_ yes "flags YIELD,CPU" "Ad10ae5  xingjche_qle       44[4,5,6]   4h04m / -t 11h00m  ends 12-30 04:34Z  [YIELD,CPU] GPU unused: #6596"
flag_ no "flags CPU, the purpose naming YIELD (21:55Z)" "Ae2e893  xingjche_qle  44[1,2,3,7]   49m / -t 3h00m  ends 12-29 23:49Z  [CPU] [CPU] CPU only: stops between runs on YIELD"
flag_ no "no flags, the purpose bracketing YIELD" "A6666bb  xingjche_qle  45[0]   10m  ends 12-30 06:00Z  GPU test, its purpose names [YIELD]"
flag_ yes "no end time, flags YIELD" "A5555aa  xingjche_qle  45[0]   10m  ends ?  [YIELD] a purpose"
flag_ yes "flags YIELD,CPU,adopted" "A7777cc  xingjche_qle  44[4]   3h01m  ends 12-30 06:00Z  [YIELD,CPU,adopted] an adopted job"
nl=$'\n'
mine="Ad10ae5  xingjche_qle  44[4,5,6]   4h04m / -t 11h00m  ends 12-30 04:34Z  [YIELD,NEWFLAG] GPU unused: #6596${nl}    YIELD: running 3h00m, over 3h -> release at the next safe point${nl}    mi355-gpu-44: GPU4 0GB 0%${nl}Ae2e893  xingjche_qle  44[1,2,3,7]   49m / -t 3h00m  ends 12-29 23:49Z  [CPU] [CPU] CPU only: stops between runs on YIELD${nl}    mi355-gpu-44: GPU1 0GB 0%${nl}waiting R0bbd2e: 1 GPU, 1h33m  only 43, [CPU] something"
flag_ yes "a flag word agp adds later: its YIELD line under the lease" "$(lease_block "$mine" Ad10ae5)"
flag_ no "a lease beside a yielding one, its purpose naming YIELD" "$(lease_block "$mine" Ae2e893)"
flag_ no "a lease not in agp mine" "$(lease_block "$mine" A0000ff)"
echo "$ok/$n pass"; [ $ok = $n ]
