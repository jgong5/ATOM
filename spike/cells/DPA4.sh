# DPA4: DeepSeek-V4.1-Flash, one node, -tp 4 attention DP4, MoE TP4; law hcT6PF_hkbc (g08
# /var/tmp/perzhang_compass/p752/cellA2/dsv41tune/laws/hcT6PF_hkbc: step dcef599e3ea7, host 480610071d0b, run_env
# COMPASS_PREFILL_PHASE_MAX=1); ARGS as its graded runs' run.json (a_c64/hcT6PF_hkbc_s0); draw s0.
LAWS=/var/tmp/xingjche_spk/4921/laws/DPA4.env
MODEL=${MODEL_DSV41:-/share_nfs/xingjche/x8p16d/models/dsv41} TRACES=${TRACES_CC:-/share_nfs/xingjche/agent_team/4248/inputs/cc/traces.jsonl} SEED=0
SWITCHES="COMPASS_PREFILL_PHASE_MAX=1 ATOM_MONO_ENABLE=1"
ARGS=(--trust-remote-code -tp 4 --enable-dp-attention --moe-backend standard --all2all-backend high-throughput
  --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization 0.85 --max-num-seqs 64
  --max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536 --enable_prefix_caching --block-size 16
  --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64]"
  --method dspark --num-speculative-tokens 5 --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}'
  --spec-decode-acceptance-length 3.51)
. "$(dirname "${BASH_SOURCE[0]}")/_single.sh"
