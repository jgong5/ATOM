#!/bin/bash
# laws_k3.sh: in the container (untimed), Perry's two graded Kimi-K3 law stores copied read-only from
# /shared_nfs/perzhang/kimi/data/k3-cellA into IN/src (the sources are not changed; md5s recorded), then re-keyed,
# without a refit, by the measured tree's own scripts/compass/pair/rekey.py to its ATOM digest (each store's software
# stack kept) into IN/laws/SET/, and IN/laws/SET.env naming STORE and the new tokens.
#   K3A  store_fit_kmergeD-WL-mad8: steps a71c72f85f07 (c1) 27a7cbf43f57 (c8-c32) 194535de3b8b (c64/c128),
#        hosts f092b0fd2cf8 90278fa56ac7 3eb3da37c8e0
#   K3F  store_fit_kmergeWL-final: step a0e266020065, host 8ab2b7ad04dd (c72)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); T=${T:-$(cd "$HERE/.." && pwd)}; IN=${IN:?}
SRC=/shared_nfs/perzhang/kimi/data/k3-cellA
STACK='rocm 7.2.4 / aiter 95d211284 / rccl 2.27.7'
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T
D=$(cd / && python3 -c 'from atom.compass.run import atom_digest; print(atom_digest())')
echo "tree $T ($(git -C "$T" rev-parse HEAD)), ATOM digest $D"
mkdir -p "$IN/src" "$IN/laws"
rekey() {  # SET SRCSTORE STEP... -- HOST...
  local set=$1 src=$2; shift 2
  rm -rf "$IN/src/$set" "$IN/laws/$set" "/tmp/rekey_$set"
  cp -a "$SRC/$src" "$IN/src/$set"
  (cd "$IN/src/$set" && find . -type f -exec md5sum {} + | sort -k2) > "$IN/src/$set.md5"
  cp -a "$IN/src/$set" "/tmp/rekey_$set"
  find "/tmp/rekey_$set" -xtype l -print -delete | sed 's/^/dropped dangling link: /'
  (cd / && python3 "$T/scripts/compass/pair/rekey.py" "/tmp/rekey_$set" "$IN/laws/$set" "$D" "$STACK" "$@") | tee "$IN/laws/$set.rekey.log"
  rm -rf "/tmp/rekey_$set"
}
rekey K3A store_fit_kmergeD-WL-mad8 a71c72f85f07 27a7cbf43f57 194535de3b8b -- f092b0fd2cf8 90278fa56ac7 3eb3da37c8e0
read -r _ s1 s32 s128 h1 h32 h128 < <(grep '^TOKENS' "$IN/laws/K3A.rekey.log")
echo "STORE=$IN/laws/K3A STEP_1=$s1 STEP_32=$s32 STEP_128=$s128 HOST_1=$h1 HOST_32=$h32 HOST_128=$h128" > "$IN/laws/K3A.env"
rekey K3F store_fit_kmergeWL-final a0e266020065 -- 8ab2b7ad04dd
read -r _ a b < <(grep '^TOKENS' "$IN/laws/K3F.rekey.log")
echo "STORE=$IN/laws/K3F STEP=$a HOST=$b" > "$IN/laws/K3F.env"
cat "$IN/laws/K3A.env" "$IN/laws/K3F.env"
