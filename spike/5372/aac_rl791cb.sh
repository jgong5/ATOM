#!/bin/bash
# aac_rl791cb.sh TAG ARM: one of wuhuikx/LLM-Booster#791's 1P1D/2P1D roofline runs (TAG cb_rl_<point>_scanon) rerun on an
# AAC node at ARM's tree (3d18e7b51 or fb7ec3a15) by Perry's own sim script, `sim_cellb.sh` (#791's copy of his Cell B
# kit's sim.sh with ROOF=1), sourcing his `env_cellb.sh`, with his client venv ($DATA/venv-sim). As #791's dispatcher
# ran it: NAME TAG, POINT and LAYOUT from #791's run (client run c<C>:<S>, sim.log), SEED canon, ROOF=1 with the run's
# two host laws, the v2gA store, T the arm's tree, ATOMESH the router built at 3d18e7b51, and SEED_K where #791's client
# seed is not the script's own (w1c64: 101). The kit's client_seq.sh, link and Store entry stand in for his 12-04 ones.
# env: CPUS (required). Out: $R/runs_pc/ARM/TAG (the script's OUT) and TAG.logs on the node's NVMe.
set -u
TAG=${1:?tag} ARM=${2:?3d18e7b51 or fb7ec3a15}
D=/var/tmp/perzhang_rl791/dsv41 KIT=/home/perzhang@amd.com/agent_scratch/cellb
if [ "${3:-}" != inner ]; then
  CPUS=${CPUS:?OS CPUs}
  IN=$HOME/agent_team/5372/rl791_in R=/media/NVME/var/tmp/$USER/5372/rl791
  IMAGE=docker.io/rocm/atom-dev@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37
  OUT=$R/runs_pc/$ARM
  [ -x "$R/build/atomesh_3d18e7b51" ] || { echo "rl791cb: no router $R/build/atomesh_3d18e7b51"; exit 2; }
  { [ -e "$OUT/$TAG" ] || [ -e "$OUT/$TAG.logs" ]; } && { echo "rl791cb: $ARM/$TAG exists"; exit 1; }
  mkdir -p "$OUT/$TAG.logs" "$R/stores/$ARM" "$R/back15" "$R/perry"
  (cd "$R" && flock prep.lock bash -c "[ -d stores/$ARM/stores/v2gA_h0bsq_r3k ] ||
    tar -C stores/$ARM -xf $HOME/agent_team/5372/rl791_stores/rl791_stores.tar
    [ -d back15/perzhang_rl791 ] || tar -C back15 -xf $IN/colon_paths.tar
    [ -d perry/venv-sim ] || tar -C perry -xf $HOME/agent_team/5372/perry_venv/venv-sim.tar")
  printf 'TAG=%s ARM=%s CPUS=%s HOST=%s\n' "$TAG" "$ARM" "$CPUS" "$(hostname -s)" > "$OUT/$TAG.logs/sim.env"
  taskset -cp "$CPUS" $$ > /dev/null
  exec podman run -d --rm --name "xingjche_5372_rl791_${ARM}_$TAG" --shm-size 64g --ulimit nofile=1048576:1048576 \
    -v "$IN/perzhang_rl791/dsv41/back15:$D/back15:ro" -v "$R/back15/perzhang_rl791/dsv41/back15:/colon:ro" \
    -v "$R/tree:$D/tree:ro" -v "$R/stores/$ARM/stores:$D/stores" -v "$OUT:$D/runs" \
    -v "$R/build/atomesh_3d18e7b51:/atomesh:ro" -v "$HOME/agent_team/5372/perry_kit:$KIT:ro" \
    -v "$R/perry/venv-sim:/var/tmp/perzhang_compass/venv-sim:ro" \
    -v "$HOME/agent_team/5372/in/share_nfs/models/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl:/cc/traces.jsonl:ro" \
    -v "$(cd "$(dirname "$0")" && pwd):/spike:ro" -v "$HOME/models/DeepSeek-V4.1-Flash:/models/dsv41:ro" \
    --entrypoint bash "$IMAGE" -c "bash /spike/aac_rl791cb.sh $TAG $ARM inner > $D/runs/$TAG.logs/sim.out 2>&1"
fi
L=$D/runs/$TAG.logs
PT=$(basename "$(ls -d /colon/$TAG/c*:* | grep -v '\.client\.log$' | head -1)")   # c<C>:<S>
LAYOUT=$(sed -n 's/.*, layout \([^,]*\),.*/\1/p' "$D/back15/$TAG/sim.log" | head -1)
SEEDC=$(sed -n 's/.*client seed \([0-9]*\) .*/\1/p' "$D/back15/$TAG/sim.log" | head -1)
read -r HP HD < <(sed -n 's/.*--host-laws \([0-9a-f]*\) --host-laws \([0-9a-f]*\).*/\1 \2/p' "$D/back15/$TAG/sim.log" | head -1)
case $PT in c64:*) [ "$SEEDC" = 101 ] && export SEED_K=0 ;; esac   # w1c64: #791 ran w1's c64 at seed 101
export T=$D/tree/$ARM/ATOM ATOMESH=/atomesh STORE=$D/stores/v2gA_h0bsq_r3k/store LAYOUT ROOF=1 \
  LAWS="- - $HP $HD" OUT=$D/runs/$TAG
echo "$(date -u +%FT%TZ) rl791cb $ARM/$TAG: sim_cellb.sh $TAG $PT canon, LAYOUT=$LAYOUT SEED_K=${SEED_K:-default} host laws $HP $HD, #791's client seed $SEEDC" | tee -a "$L/sim.log"
bash $KIT/sim_cellb.sh "$TAG" "$PT" canon
rc=$?
grep -h "" "$OUT/sim.log" >> "$L/sim.log" 2> /dev/null
echo "$(date -u +%FT%TZ) rl791cb $ARM/$TAG: sim_cellb.sh rc=$rc" >> "$L/sim.log"
