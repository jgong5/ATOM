#!/bin/bash
# laws.sh SET...: (from task-4921's spike/laws.sh) in the untimed container, each named law set's graded store re-keyed, without a refit, by the measured
# tree's own scripts/compass/pair/rekey.py to its ATOM digest (each store's software stack kept), into IN/laws/SET/,
# and IN/laws/SET.env naming STORE and the new tokens. The sources are read only (a copy is re-keyed). Terms rekey.py
# adds where the tree keys a field the old laws lack are named per set below, as the refusals that asked for them did.
# HOSTS_FROM, spike/refit.sh's OUT (#5228): each named host token's additive refit, HOSTS_FROM/<token>/additive/store's
# entry, takes its graded entry's place in the copy, and its token the old one's in the arguments and ENGINE_TERMS; cell
# B's refit entries then take #4291's host terms (HOST_TERMS), which the graded ones already hold.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); T=${T:-$(cd "$HERE/.." && pwd)}; IN=${IN:?inputs}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T
D=$(cd / && python3 -c 'from atom.compass.run import atom_digest; print(atom_digest())')
echo "tree $T ($(git -C "$T" rev-parse HEAD)), ATOM digest $D"
MONO='{"mono": {"poll_sleep_units": 16}}'
rekey() {  # SET SRC STACK STEP... -- HOST...: SRC re-keyed into IN/laws/SET; ENGINE_TERMS etc. from the caller's env
  local set=$1 src=$2 stack=$3; shift 3
  rm -rf "$IN/laws/$set" "/tmp/rekey_$set"; mkdir -p "$IN/laws"; cp -a "$src" "/tmp/rekey_$set"
  # a link the copy cannot follow here (#4682's store links its JIT library, real servers' kernel cache, off the node)
  find "/tmp/rekey_$set" -xtype l -print -delete | sed 's/^/dropped dangling link: /'
  # entries the caller names in OTHER (paths under the store): of another stack, which the set's laws do not key
  for o in ${OTHER-}; do rm -r "/tmp/rekey_$set/$o"; echo "left out: $o"; done
  # a spike/ script the caller names in PREP, run on the copy before the re-key
  if [ -n "${PREP-}" ]; then python3 -I "$HERE/$PREP" "/tmp/rekey_$set"; fi
  local args=() a host=0 new
  for a in "$@"; do
    if ((host)) && [ -n "${HOSTS_FROM-}" ]; then
      new=$(echo "$HOSTS_FROM/$a"/additive/store/host_laws/*); rm -r "/tmp/rekey_$set"/host_laws/*-"$a"
      cp -a "$new" "/tmp/rekey_$set/host_laws/"; ENGINE_TERMS=${ENGINE_TERMS-}; ENGINE_TERMS=${ENGINE_TERMS//$a/${new##*-}}; a=${new##*-}
    fi
    [ "$a" = -- ] && host=1; args+=("$a")
  done
  (cd / && python3 "$T/scripts/compass/pair/rekey.py" "/tmp/rekey_$set" "$IN/laws/$set" "$D" "$stack" "${args[@]}") | tee "$IN/laws/$set.rekey.log"
  rm -rf "/tmp/rekey_$set"
}
for set in "$@"; do case $set in
  R)  # DSv4.1_1P1D: store R (IRSW4 laws v2gA_h0bsq_r3kpsC as #4571 re-keyed them), prefill DP2 EP + Store: mono 16
    rm -rf /tmp/storeR && mkdir /tmp/storeR && tar -xzf "$IN/m3/storeR.tgz" -C /tmp/storeR
    ENGINE_TERMS="{\"bdac7a7b2224\": $MONO, \"4f21f709f5f7\": $MONO, \"dfe54062f24b\": $MONO}" \
      HOST_TERMS=${HOSTS_FROM:+'{"idle_group_period_s": 0.00542, "dp_wake_s": 0.00134}'} rekey R /tmp/storeR/R 'rocm 7.2.4 / aiter 82b6b4f19 / rccl 2.27.7' bdac7a7b2224 625d28a96c4d -- 4f21f709f5f7 edd307f548bb
    rm -rf /tmp/storeR
    read -r _ a b c d < <(grep '^TOKENS' "$IN/laws/R.rekey.log")
    echo "STORE=$IN/laws/R STEP_P=$a STEP_D=$b HOST_P=$c HOST_D=$d" > "$IN/laws/R.env" ;;
  DPA4)  # DPA4: Perry's Cell A v2 law hcT6PF_hkbc (step dcef599e3ea7, host 480610071d0b), its JIT library left out
    rekey DPA4 "$IN/src/DPA4" 'rocm 7.2.4 / aiter 95d211284 / rccl 2.27.7' dcef599e3ea7 -- 480610071d0b
    read -r _ a b < <(grep '^TOKENS' "$IN/laws/DPA4.rekey.log")
    echo "STORE=$IN/laws/DPA4 STEP=$a HOST=$b" > "$IN/laws/DPA4.env" ;;
  M31)  # M3.1_TP4: Perry's law v2MFS_hkbx (step a1b0b95d1bb2, host 26c996789c36), its JIT library left out
    # The store also holds DSv4.1's aiter 95d211284 device fit and its g08 probe, which M3.1's laws (all at c2f06e016)
    # do not key: rekey.py would move them onto c2f06e016, where that fit meets M3.1's own and the publish refuses.
    # Its runs run with ATOM_TOKEN_GRAPH_SIZES empty, as graded (their runner recorded no prefill token graphs), and
    # every entry keyed by an engine config states it (spike/nobuckets.py; the Ruling on #4923): no refit.
    PREP=nobuckets.py OTHER="platform_readings/MI355X-gfx950-rocm-7-2-4-aiter-95d211284-rccl-2-27-7-disabled-2-985e66dc3873
      probe_record/pit2-p03-g08-MI355X-gfx950-rocm-7-2-4-aiter-95d211284-rccl-2-27-bf15784f949d" \
      rekey M31 "$IN/src/M31" 'rocm 7.2.4 / aiter c2f06e016 / rccl 2.27.7' a1b0b95d1bb2 -- 26c996789c36
    read -r _ a b < <(grep '^TOKENS' "$IN/laws/M31.rekey.log")
    echo "STORE=$IN/laws/M31 STEP=$a HOST=$b" > "$IN/laws/M31.env" ;;
  Q38)  # Qwen3.8_TP1: Perry's store_q38a1r_sldsrpt (step 4a28b3f1de5b, the law file the graded runs named; host
        # 186996e32206), its JIT library left out
    rekey Q38 "$IN/src/Q38" 'rocm 7.2.4 / aiter 95d211284 / rccl 2.27.7' 4a28b3f1de5b -- 186996e32206
    read -r _ a b < <(grep '^TOKENS' "$IN/laws/Q38.rekey.log")
    echo "STORE=$IN/laws/Q38 STEP=$a HOST=$b" > "$IN/laws/Q38.env" ;;
  *) echo "laws.sh: no set $set"; exit 2 ;;
esac; cat "$IN/laws/$set.env"; done
