#!/bin/bash
# aac_bound1223.sh ARM SIDE: `python -m atom.compass.validate.bound` on #4925's 12-23 configuration, as aac_bound791.sh does
# on #791's: at ARM's tree (c2old or c2new, aac_rl1223.sh's), with the IRSW4 package's v2gA_h0bsq_r3kpsC readings and
# the ATOM arguments of Perry's 12-23 run of the side's point (x1eg_w1c16_scanon, x1eg_p2c128_s0).
#   SIDE  1p1d_p | 1p1d_d (w1 c16) | 2p1d_p0 | 2p1d_p1 | 2p1d_d (r2p1d2 c128)
# On a node aac_rl1223.sh has prepared, the records unpacked from rl791_reals/reals_steps.tar. Out: $R/bound_c2/ARM/SIDE.txt.
set -u
ARM=${1:?c2old or c2new} SIDE=${2:?side}
R=/media/NVME/var/tmp/${USER:-root}/5372/rl791 H=${HOME:-/root}/agent_team/5372
IMAGE=docker.io/rocm/atom-dev@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37
case $SIDE in
  1p1d_p) RUN=x1eg_w1c16_scanon REC=perzhang_cellb2/runs/w1/real/prefill ;;
  1p1d_d) RUN=x1eg_w1c16_scanon REC=perzhang_cellb2/runs/w1/real/decode ;;
  2p1d_p0 | 2p1d_p1) RUN=x1eg_p2c128_s0 REC=perzhang_cellb2/runs/r2p1d2/real/prefill${SIDE#2p1d_p} ;;
  2p1d_d) RUN=x1eg_p2c128_s0 REC=perzhang_cellb2/runs/r2p1d2/real/decode ;;
  *) echo "bound1223: side $SIDE"; exit 2 ;;
esac
if [ "${3:-}" != inner ]; then
  mkdir -p "$R/bound_c2/$ARM" "$R/reals"
  (cd "$R" && flock prep.lock bash -c "[ -d reals/perzhang_cellb2 ] || tar -C reals -xf $H/rl791_reals/reals_steps.tar")
  exec podman run --rm --name "xingjche_5372_bound_${ARM}_$SIDE" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/t/$ARM/ATOM \
    -v "$R/c2/tree:/t:ro" -v "$R/c2/store:/c2store" -v "$R/c2/inputs/runs:/c2in:ro" -v "$R/reals:/reals:ro" \
    -v "$HOME/models/DeepSeek-V4.1-Flash:/models/dsv41:ro" -v "$(cd "$(dirname "$0")" && pwd):/spike:ro" \
    -v "$R/bound_c2:/bound" --entrypoint bash "$IMAGE" \
    -c "nice -n 19 bash /spike/aac_bound1223.sh $ARM $SIDE inner > /bound/$ARM/$SIDE.txt 2>&1"
fi
mapfile -t A < <(python3 /spike/args791.py "/c2in/$RUN/deploy/run.json" "$SIDE")
export AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1   # the records' engine environment, as their engine files state it
cd /
echo "bound1223 $ARM $SIDE: record $REC, store r3kpsC (run's ${A[0]}), tp ${A[1]}, ATOM ${A[*]:2}"
python3 -m atom.compass.validate.bound --model /models/dsv41 --tp "${A[1]}" --device mi355x --ptl disabled \
  --store /c2store/v2gA_h0bsq_r3kpsC "/reals/$REC" -- "${A[@]:2}"
echo "bound1223 rc=$?"
