# Qwen3.8_TP1: Qwen3.8-Flash-Next-FP8 on one GPU (-tp 1), MTP 2, Perry's law q38a1r_sldsrpt (step 4a28b3f1de5b, the law
# file the graded runs named; host 186996e32206; IN/laws/Q38.env from spike/laws.sh), graded at b3f2bedf7 under the
# switches its host laws were fitted with (the graded runs' wall logs name them). c512 ran 2 warmup requests a lane with
# aiperf's agentic warmup grace at 3600 s, as its real did: GRACE, through spike/client_grace.sh (the Ruling on #4921).
# The graded runs read the 256k-capped corpus (client.sh: a shorter context takes it; sha256 e39cd2ff3eba21d4...),
# IN/traces/cc256k.jsonl.
# POINT: c1 ... c512.
TRACES=$IN/traces/cc256k.jsonl LAWS=$IN/laws/Q38.env MODEL=$IN/models/q38 RUN_SWITCHES="COMPASS_PREFILL_WAITS_PREVIOUS=1 COMPASS_HOST_SHORT_LAUNCH=1"
[ "$POINT" = c512 ] && WARMUP=2 GRACE=3600
ARGS=(--trust-remote-code -tp 1 --kv_cache_dtype fp8 --index-cache-dtype bf16 --block-size 64 --enable_prefix_caching
  --max-model-len 262144 --max-num-seqs 256 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.9 --method mtp
  --num-speculative-tokens 2 --spec-decode-acceptance-length 1.88)
. "$(dirname "${BASH_SOURCE[0]}")/_perry.sh"
