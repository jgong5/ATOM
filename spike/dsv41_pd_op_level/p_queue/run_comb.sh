#!/bin/bash
H=/shared/amdgpu/home/xingjche_qle; S=/media/NVME/var/tmp/xingjche_qle/5384/sims/c8_s20260707_comb; O=$H/agent_team/5384a2/comb
mkdir -p $O
ls -la $S $S/prefill/steps | head -60 > $O/ls.txt
python3 $H/agent_team/5384a2/work_parks/pside_parks.py $S $O && \
awk '$1 ~ /^engine-P|^mooncake_store/ || $5 ~ /->engine-P|->mooncake_store/' $S/step_table.txt > $O/st_P.txt && \
cp $S/run_file.json $O/ && head -c 2000000 $S/prefill/steps/dp0.cost.jsonl > $O/dp0.cost.head.jsonl
echo done
