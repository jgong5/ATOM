#!/bin/bash
# aac_bound791.sh ARM SIDE: `python -m atom.compass.validate.bound` at ARM's tree (3d18e7b51, #791's, or fb7ec3a15, that
# tree plus the data-parallel prefill fix) on one real record of a #791 deployment, priced as #791's run of it priced
# its steps: the run's store and ATOM arguments. Its report holds, per phase, measured over the step roofline's price.
#   SIDE  dpa4 | depa2 (Cell A c128 real1) | 1p1d_p | 1p1d_d (w1 c16) | 2p1d_p0 | 2p1d_p1 | 2p1d_d (r2p1d2 c128)
# On an AAC node with the trees and stores aac_rl791.sh reads, and the records under $R/reals. Out: $R/bound/ARM/SIDE.txt.
set -u
ARM=${1:?3d18e7b51 or fb7ec3a15} SIDE=${2:?side}
R=/media/NVME/var/tmp/${USER:-root}/5372/rl791 D=/var/tmp/perzhang_rl791/dsv41
IMAGE=docker.io/rocm/atom-dev@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37
case $SIDE in
  dpa4) RUN=back15/rl_dpa4_c128_roof_s0 REC=perzhang_compass/p752/cellA2/a_c128/real1 ;;
  depa2) RUN=back15/rl_depa2_c128_roof_s0 REC=perzhang_compass/p752/depa2/a_c128/real1 ;;
  1p1d_p) RUN=back15/cb_rl_w1c16_scanon/deploy REC=perzhang_cellb2/runs/w1/real/prefill ;;
  1p1d_d) RUN=back15/cb_rl_w1c16_scanon/deploy REC=perzhang_cellb2/runs/w1/real/decode ;;
  2p1d_p0 | 2p1d_p1) RUN=back15/cb_rl_p2c128_scanon/deploy REC=perzhang_cellb2/runs/r2p1d2/real/prefill${SIDE#2p1d_p} ;;
  2p1d_d) RUN=back15/cb_rl_p2c128_scanon/deploy REC=perzhang_cellb2/runs/r2p1d2/real/decode ;;
  *) echo "bound791: side $SIDE"; exit 2 ;;
esac
[ "${3:-}" = inner ] || mkdir -p "$R/bound/$ARM"
if [ "${3:-}" != inner ]; then
  exec podman run --rm --name "xingjche_5372_bound_${ARM}_$SIDE" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=$D/tree/$ARM/ATOM \
    -v "$HOME/agent_team/5372/rl791_in/perzhang_rl791/dsv41/back15:$D/back15:ro" -v "$R/tree:$D/tree:ro" \
    -v "$R/stores/$ARM/stores:$D/stores" -v "$R/reals:/reals:ro" -v "$HOME/models/DeepSeek-V4.1-Flash:/models/dsv41:ro" \
    -v "$(cd "$(dirname "$0")" && pwd):/spike:ro" -v "$R/bound:/bound" \
    --entrypoint bash "$IMAGE" -c "nice -n 19 bash /spike/aac_bound791.sh $ARM $SIDE inner > /bound/$ARM/$SIDE.txt 2>&1"
fi
mapfile -t A < <(python3 /spike/args791.py "$D/$RUN/run.json" "$SIDE")
export AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1   # the records engine environment, as their engine files state it
cd /
echo "bound791 $ARM $SIDE: record $REC, store ${A[0]}, tp ${A[1]}, ATOM ${A[*]:2}"
python3 -m atom.compass.validate.bound --model /models/dsv41 --tp "${A[1]}" --device mi355x --ptl disabled \
  --store "${A[0]}" "/reals/$REC" -- "${A[@]:2}"
echo "bound791 rc=$?"
