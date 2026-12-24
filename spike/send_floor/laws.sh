#!/bin/bash
# laws.sh: in the untimed container, the law sets this spike's cells read, re-keyed without a refit to the measured
# tree's ATOM digest by its own scripts/compass/pair/rekey.py (each store's software stack kept): #4921's spike/laws.sh
# R (P), Q38 (Qwen3.8_TP1) and X8 (8P16D), then M31PD, pit2/m31pd's store_xpyd (IN/m31pd/store_xpyd, read only: a copy
# is re-keyed), into IN/laws/M31PD/ with IN/laws/M31PD.env naming STORE and the new tokens.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); T=$(cd "$HERE/../.." && pwd); IN=${IN:?}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T IN
bash "$T/spike/laws.sh" R Q38 X8
D=$(cd / && python3 -c 'from atom.compass.run import atom_digest; print(atom_digest())')
rm -rf "$IN/laws/M31PD" /tmp/rekey_M31PD; cp -a "$IN/m31pd/store_xpyd" /tmp/rekey_M31PD
find /tmp/rekey_M31PD -xtype l -print -delete | sed 's/^/dropped dangling link: /'
(cd / && python3 "$T/scripts/compass/pair/rekey.py" /tmp/rekey_M31PD "$IN/laws/M31PD" "$D" \
  'rocm 7.2.4 / aiter 82b6b4f19 / rccl 2.27.7' 61eb9c870c2e a467bca8ecac -- 33e78b2c6c3d 74bf51f3f8bc) |
  tee "$IN/laws/M31PD.rekey.log"
rm -rf /tmp/rekey_M31PD
read -r _ a b c d < <(grep '^TOKENS' "$IN/laws/M31PD.rekey.log")
echo "STORE=$IN/laws/M31PD STEP_P=$a STEP_D=$b HOST_P=$c HOST_D=$d" | tee "$IN/laws/M31PD.env"
