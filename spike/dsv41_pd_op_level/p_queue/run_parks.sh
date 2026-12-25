#!/bin/bash
H=/shared/amdgpu/home/xingjche_qle; N=/media/NVME/var/tmp/xingjche_qle/5384/sims
python3 $H/agent_team/5384a2/work_parks/pside_parks.py $N/c128_s20260707_held_Pr2 $H/agent_team/5384a2/c128p2 && \
python3 $H/agent_team/5384a2/work_parks/pside_parks.py $N/c8_s20260707_Pr2 $H/agent_team/5384a2/c8p2
