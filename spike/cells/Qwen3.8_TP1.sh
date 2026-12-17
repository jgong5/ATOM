# Qwen3.8_TP1: Qwen3.8-Flash-Next-FP8 on one GPU (-tp 1), MTP 2, Perry's law q38a1r_sldsrpt (step 4a28b3f1de5b, host
# 186996e32206; IN/laws/Q38.env), graded at b3f2bedf7 under COMPASS_PREFILL_WAITS_PREVIOUS=1 COMPASS_HOST_SHORT_LAUNCH=1
# (its sims' wall logs), the host laws' fit switches. The graded sims named the step law by its file, law.json, whose
# token 4a28b3f1de5b is the store's step entry's: the re-keyed entry stands in for it. c512 was graded on draw
# w2g3600: 2 warmup requests a lane, warmup grace 3600 s, as its real ran. Its reals and graded sims ran the cc traces
# cut to Qwen's 262144-token context (dataset sha256 e39cd2ff3eba..., /share_nfs/xingjche/roof4/qwen/cc256k/traces.jsonl:
# IN/traces/cc256k.jsonl), not the other cells' 29b6a19e751f..., whose longer prompts the server refuses. POINT: c1 ... c512.
LAWS=$IN/laws/Q38.env MODEL=$IN/models/q38 TRACES=$IN/traces/cc256k.jsonl
RUN_SWITCHES="COMPASS_PREFILL_WAITS_PREVIOUS=1 COMPASS_HOST_SHORT_LAUNCH=1"
case $POINT in c512) WARMUP=2 GRACE=3600 ;; esac
ARGS=(--trust-remote-code -tp 1 --kv_cache_dtype fp8 --index-cache-dtype bf16 --block-size 64 --enable_prefix_caching
  --max-model-len 262144 --max-num-seqs 256 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.9 --method mtp
  --num-speculative-tokens 2 --spec-decode-acceptance-length 1.88)
. "$(dirname "${BASH_SOURCE[0]}")/_perry.sh"
