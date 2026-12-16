# GLM-5.3_TP4: GLM-5.3-Flash one node -tp 4, MTP 3, Perry's law calv2a12345_dmM0tqS2k (step dd1b1cb6c138, host
# 1e5329554a01; IN/laws/GLM.env), graded at 6ebf2a09a under COMPASS_PREFILL_WAITS_PREVIOUS=1. c256 ran 3 warmup requests a
# lane and c512 1 (with aiperf's agentic warmup grace at 3600 s, which this tree's client.sh does not take: 1800 s here),
# as their reals did. POINT: c1 ... c512.
LAWS=$IN/laws/GLM.env MODEL=$IN/models/glm53 RUN_SWITCHES="COMPASS_PREFILL_WAITS_PREVIOUS=1"
case $POINT in c256) WARMUP=3 ;; c512) WARMUP=1 ;; esac
ARGS=(--trust-remote-code -tp 4 --kv_cache_dtype fp8 --enable_prefix_caching --max-model-len 1048576 --max-num-seqs 64
  --max-num-batched-tokens 8192 --gpu-memory-utilization 0.85 --method mtp --num-speculative-tokens 3
  --spec-decode-acceptance-length 2.34)
. "$(dirname "${BASH_SOURCE[0]}")/_perry.sh"
