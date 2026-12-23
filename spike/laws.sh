#!/bin/bash
# laws.sh SET...: (from task-4921's spike/laws.sh) in the untimed container, each named law set's graded store re-keyed, without a refit, by the measured
# tree's own scripts/compass/pair/rekey.py to its ATOM digest (each store's software stack kept), into IN/laws/SET/,
# and IN/laws/SET.env naming STORE and the new tokens. The sources are read only (a copy is re-keyed). Terms rekey.py
# adds where the tree keys a field the old laws lack are named per set below, as the refusals that asked for them did.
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
  (cd / && python3 "$T/scripts/compass/pair/rekey.py" "/tmp/rekey_$set" "$IN/laws/$set" "$D" "$stack" "$@") | tee "$IN/laws/$set.rekey.log"
  rm -rf "/tmp/rekey_$set"
}
for set in "$@"; do case $set in
  R)  # DSv4.1_1P1D: store R (IRSW4 laws v2gA_h0bsq_r3kpsC as #4571 re-keyed them), prefill DP2 EP + Store: mono 16
    rm -rf /tmp/storeR && mkdir /tmp/storeR && tar -xzf "$IN/m3/storeR.tgz" -C /tmp/storeR
    ENGINE_TERMS="{\"bdac7a7b2224\": $MONO, \"4f21f709f5f7\": $MONO, \"dfe54062f24b\": $MONO}" \
      rekey R /tmp/storeR/R 'rocm 7.2.4 / aiter 82b6b4f19 / rccl 2.27.7' bdac7a7b2224 625d28a96c4d -- 4f21f709f5f7 edd307f548bb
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
  M31R)  # M3.1_TP4 with its host laws refit at this tree under #4682's labels, as cell T's were (the Ruling on #5377):
         # over v2MFS_hkbx's calibration record and client runs (g08 p752/m31v2/cal, here IN/cal/M31) as fitted there
         # (COMPASS_FIT_HOST_KIND_BLOCKS=1), into a copy of the M31 store in place of its host entry; then as M31
    C=$IN/cal/M31 F=/tmp/fit_M31R; rm -rf "$F" && mkdir -p "$F" "$IN/laws" && cp -a "$IN/src/M31" "$F/store" && chmod -R u+w "$F"
    rm -r "$F"/store/host_laws/*-26c996789c36
    runs=(); for r in "$C"/*/l0/artifacts/client_run.json; do runs+=(--client-run "$C/real" "$r"); done
    (cd / && COMPASS_FIT_HOST_KIND_BLOCKS=1 "$T/scripts/compass/compass" fit host "$C/real" "${runs[@]}" \
      --store "$F/store" --out "$F/host") | tee "$IN/laws/M31R.fit.log"
    host=$(sed -n 's/^published host_laws(.* as \([0-9a-f]*\)$/\1/p' "$IN/laws/M31R.fit.log")
    PREP=nobuckets.py OTHER="platform_readings/MI355X-gfx950-rocm-7-2-4-aiter-95d211284-rccl-2-27-7-disabled-2-985e66dc3873
      probe_record/pit2-p03-g08-MI355X-gfx950-rocm-7-2-4-aiter-95d211284-rccl-2-27-bf15784f949d" \
      rekey M31R "$F/store" 'rocm 7.2.4 / aiter c2f06e016 / rccl 2.27.7' a1b0b95d1bb2 -- "$host"
    rm -rf "$F"
    read -r _ a b < <(grep '^TOKENS' "$IN/laws/M31R.rekey.log")
    echo "STORE=$IN/laws/M31R STEP=$a HOST=$b" > "$IN/laws/M31R.env" ;;
  Q38)  # Qwen3.8_TP1: Perry's store_q38a1r_sldsrpt (step 4a28b3f1de5b, the law file the graded runs named; host
        # 186996e32206), its JIT library left out
    rekey Q38 "$IN/src/Q38" 'rocm 7.2.4 / aiter 95d211284 / rccl 2.27.7' 4a28b3f1de5b -- 186996e32206
    read -r _ a b < <(grep '^TOKENS' "$IN/laws/Q38.rekey.log")
    echo "STORE=$IN/laws/Q38 STEP=$a HOST=$b" > "$IN/laws/Q38.env" ;;
  *) echo "laws.sh: no set $set"; exit 2 ;;
esac; cat "$IN/laws/$set.env"; done
