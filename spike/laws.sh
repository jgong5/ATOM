#!/bin/bash
# laws.sh SET...: in the untimed container, each named law set's graded store re-keyed, without a refit, by the measured
# tree's own scripts/compass/pair/rekey.py to its ATOM digest (each store's software stack kept), into IN/laws/SET/,
# and IN/laws/SET.env naming STORE and the new tokens. The sources are read only (a copy is re-keyed). Terms rekey.py
# adds where the tree keys a field the old laws lack are named per set below, as the refusals that asked for them did.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); T=${T:-$(cd "$HERE/.." && pwd)}; IN=${IN:-/tmp/xingjche_spk/4921/in}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T
D=$(cd / && python3 -c 'from atom.compass.run import atom_digest; print(atom_digest())')
echo "tree $T ($(git -C "$T" rev-parse HEAD)), ATOM digest $D"
MONO='{"mono": {"poll_sleep_units": 16}}'
rekey() {  # SET SRC STACK STEP... -- HOST...: SRC re-keyed into IN/laws/SET; ENGINE_TERMS etc. from the caller's env
  local set=$1 src=$2 stack=$3; shift 3
  rm -rf "$IN/laws/$set" "/tmp/rekey_$set"; mkdir -p "$IN/laws"; cp -a "$src" "/tmp/rekey_$set"
  # a link the copy cannot follow here (#4682's store links its JIT library, real servers' kernel cache, off the node)
  find "/tmp/rekey_$set" -xtype l -print -delete | sed 's/^/dropped dangling link: /'
  local g x; for g in ${LEAVE_OUT:-}; do for x in "/tmp/rekey_$set"/$g; do
    [ -e "$x" ] && echo "left out: ${x#/tmp/rekey_$set/}" && rm -rf "$x"; done; done
  [ -z "${NO_BUCKETS:-}" ] || python3 -I "$HERE/nobuckets.py" "/tmp/rekey_$set"
  (cd / && python3 "$T/scripts/compass/pair/rekey.py" "/tmp/rekey_$set" "$IN/laws/$set" "$D" "$stack" "$@") | tee "$IN/laws/$set.rekey.log"
  rm -rf "/tmp/rekey_$set"
}
single() {  # SET STACK STEP HOST: a one-server cell's store IN/src/SET re-keyed; IN/laws/SET.env names STORE, STEP, HOST
  rekey "$1" "$IN/src/$1" "$2" "$3" -- "$4"
  read -r _ a b < <(grep '^TOKENS' "$IN/laws/$1.rekey.log")
  echo "STORE=$IN/laws/$1 STEP=$a HOST=$b" > "$IN/laws/$1.env"
}
for set in "$@"; do case $set in
  R)  # #4315's P and X: store R (IRSW4 laws v2gA_h0bsq_r3kpsC as #4571 re-keyed them), prefill DP2 EP + Store: mono 16
    rm -rf /tmp/storeR && mkdir /tmp/storeR && tar -xzf "$IN/m3/storeR.tgz" -C /tmp/storeR
    ENGINE_TERMS="{\"bdac7a7b2224\": $MONO, \"4f21f709f5f7\": $MONO, \"dfe54062f24b\": $MONO}" \
      rekey R /tmp/storeR/R 'rocm 7.2.4 / aiter 82b6b4f19 / rccl 2.27.7' bdac7a7b2224 625d28a96c4d -- 4f21f709f5f7 edd307f548bb
    rm -rf /tmp/storeR
    read -r _ a b c d < <(grep '^TOKENS' "$IN/laws/R.rekey.log")
    echo "STORE=$IN/laws/R STEP_P=$a STEP_D=$b HOST_P=$c HOST_D=$d" > "$IN/laws/R.env" ;;
  T)  # #4315's T: #4682's store (step 63b842157841, host 13aeb318eb1c)
    rekey T "$IN/t/store" 'rocm 7.2.4 / aiter 82b6b4f19 / rccl 2.27.7' 63b842157841 -- 13aeb318eb1c
    read -r _ a b < <(grep '^TOKENS' "$IN/laws/T.rekey.log")
    echo "STORE=$IN/laws/T STEP=$a HOST=$b" > "$IN/laws/T.env" ;;
  X8)  # 8P16D C1228: the sim-speed canonical c1's laws_c1 (r8's laws re-keyed for 78f4d0922, prefill mono 16 added)
    rekey X8 "$IN/x8/laws_c1" 'rocm 7.2.4 / aiter 183a6ce66 / rccl 2.27.7' d54e0aa12bf1 3d2794c2e165 -- 0fd0df787d2b e2293fab1387
    read -r _ a b c d < <(grep '^TOKENS' "$IN/laws/X8.rekey.log")
    echo "STORE=$IN/laws/X8 STEP_P=$a STEP_D=$b HOST_P=$c HOST_D=$d" > "$IN/laws/X8.env" ;;
  GLM)  # GLM-5.3_TP4: Perry's calv2a12345_dmM0tqS2k (step dd1b1cb6c138, host 1e5329554a01) as this script's rekey.py
        # re-keyed it for the 2026-12-11 tip run (step 395cd2754d0f, host cb465e90afd5), its JIT library left out
    rekey GLM "$IN/src/GLM" 'rocm 7.2.4 / aiter 95d211284 / rccl 2.27.7' 395cd2754d0f -- cb465e90afd5
    read -r _ a b < <(grep '^TOKENS' "$IN/laws/GLM.rekey.log")
    echo "STORE=$IN/laws/GLM STEP=$a HOST=$b" > "$IN/laws/GLM.env" ;;
  # Perry's Cell A stores as their graded sims read them, copied from g08 with the owner's authorization (JIT library
  # left out, md5 checked) to /share_nfs/xingjche/agent_team/perry_stores/SET, then to IN/src/SET
  DPA4) single DPA4 'rocm 7.2.4 / aiter 95d211284 / rccl 2.27.7' dcef599e3ea7 480610071d0b ;;  # hcT6PF_hkbc
  DEPA2)  # de2PbPMf1_hkb. The tree keys mono decode's plan, which serves this config at poll_sleep_units 4 (its
          # refusal: "mono None in the law and {'poll_sleep_units': 4} here"): step, host and memory readings take it
    ENGINE_TERMS='{"1ef15307edea": {"mono": {"poll_sleep_units": 4}}, "a5c20afd8f67": {"mono": {"poll_sleep_units": 4}},
      "4ab0e55a2c1d": {"mono": {"poll_sleep_units": 4}}}' \
      single DEPA2 'rocm 7.2.4 / aiter 95d211284 / rccl 2.27.7' 1ef15307edea a5c20afd8f67 ;;
  M31)  # v2MFS_hkbx. Its store also holds g08's aiter 95d211284 platform readings and probe record, which its graded
        # runs did not read (their run.json: stack aiter c2f06e016, machine "mi355x at 094ac3d2784b") and which re-keyed
        # to one stack would take the same key as the ones they read: left out of the copy. Its runs predate the
        # prefill token-graph buckets (#2904): spike/nobuckets.py states them empty in the copy's engine configs, as
        # the cell runs (the Ruling on #4921, 2026-12-17 03:44 UTC)
    NO_BUCKETS=1 LEAVE_OUT='platform_readings/*-aiter-95d211284-* probe_record/*-aiter-95d211284-*' \
      single M31 'rocm 7.2.4 / aiter c2f06e016 / rccl 2.27.7' a1b0b95d1bb2 26c996789c36 ;;
  Q38) single Q38 'rocm 7.2.4 / aiter 95d211284 / rccl 2.27.7' 4a28b3f1de5b 186996e32206 ;;  # q38a1r_sldsrpt
  *) echo "laws.sh: no set $set"; exit 2 ;;
esac; cat "$IN/laws/$set.env"; done
