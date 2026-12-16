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
  (cd / && python3 "$T/scripts/compass/pair/rekey.py" "/tmp/rekey_$set" "$IN/laws/$set" "$D" "$stack" "$@") | tee "$IN/laws/$set.rekey.log"
  rm -rf "/tmp/rekey_$set"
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
  *) echo "laws.sh: no set $set"; exit 2 ;;
esac; cat "$IN/laws/$set.env"; done
