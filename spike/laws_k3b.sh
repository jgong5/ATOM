#!/bin/bash
# laws_k3b.sh: in the container (untimed), after spike/laws_k3.sh: the same two graded stores, from laws_k3.sh's
# read-only copies IN/src/K3A and IN/src/K3F, re-keyed again without a refit, by spike/rekey_k3.py (the measured tree's
# rekey.py, its STEP_TERMS merged into nested objects), into IN/laws_b/SET/ and IN/laws_b/SET.env. Each step law's
# prefill vector states the buckets its records' runner recorded, [256 ... 7168]: ATOM_TOKEN_GRAPH_SIZES' default
# both at the graded tree c2ee1db10 and at the head, all under the cell's --max-num-batched-tokens 8192 at every point.
# The head refuses a step law that states none (#4957 smoke, job 431849, c1). Fits, stacks and every other term are
# as laws_k3.sh left them.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); T=${T:-$(cd "$HERE/.." && pwd)}; IN=${IN:?}
STACK='rocm 7.2.4 / aiter 95d211284 / rccl 2.27.7'
B='[256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168]'
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T
D=$(cd / && python3 -c 'from atom.compass.run import atom_digest; print(atom_digest())')
echo "tree $T ($(git -C "$T" rev-parse HEAD)), ATOM digest $D"
mkdir -p "$IN/laws_b"
rekey() {  # SET STEP... -- HOST...
  local set=$1 t terms="{"; shift
  for t in "$@"; do [ "$t" = -- ] && break; terms+="\"$t\": {\"prefill\": {\"buckets\": $B}}, "; done
  terms="${terms%, }}"
  rm -rf "$IN/laws_b/$set" "/tmp/rekey_$set"
  cp -a "$IN/src/$set" "/tmp/rekey_$set"
  find "/tmp/rekey_$set" -xtype l -print -delete | sed 's/^/dropped dangling link: /'
  echo "STEP_TERMS=$terms"
  (cd / && STEP_TERMS=$terms python3 "$HERE/rekey_k3.py" "/tmp/rekey_$set" "$IN/laws_b/$set" "$D" "$STACK" "$@") \
    | tee "$IN/laws_b/$set.rekey.log"
  rm -rf "/tmp/rekey_$set"
}
rekey K3A a71c72f85f07 27a7cbf43f57 194535de3b8b -- f092b0fd2cf8 90278fa56ac7 3eb3da37c8e0
read -r _ s1 s32 s128 h1 h32 h128 < <(grep '^TOKENS' "$IN/laws_b/K3A.rekey.log")
echo "STORE=$IN/laws_b/K3A STEP_1=$s1 STEP_32=$s32 STEP_128=$s128 HOST_1=$h1 HOST_32=$h32 HOST_128=$h128" > "$IN/laws_b/K3A.env"
rekey K3F a0e266020065 -- 8ab2b7ad04dd
read -r _ a b < <(grep '^TOKENS' "$IN/laws_b/K3F.rekey.log")
echo "STORE=$IN/laws_b/K3F STEP=$a HOST=$b" > "$IN/laws_b/K3F.env"
cat "$IN/laws_b/K3A.env" "$IN/laws_b/K3F.env"
for d in "$IN"/laws_b/K3?/step_linear_law/*/; do
  python3 -I -c 'import glob, json, sys; p = json.load(open(glob.glob(sys.argv[1] + "params.*.json")[0]))
print(sys.argv[1].rstrip("/").rsplit("-", 1)[1], "prefill.buckets", p["prefill"]["buckets"])' "$d"
done
