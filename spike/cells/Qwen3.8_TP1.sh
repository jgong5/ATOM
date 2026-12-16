# Qwen3.8_TP1: Qwen3.8-Flash-Next-FP8 on one GPU (-tp 1), MTP 2, Perry's law q38a1r_sldsrpt, graded at b3f2bedf7: the
# step law FILE as graded (q38/diag_prop/laws/q38a1r_sldsrpt/law.json, readable: IN/q38/law.json; a step law file is read
# as it is) and its store's host laws 186996e32206 and memory readings re-keyed to this tree (IN/laws/Q38.env, laws.sh set
# Q38: STEP=IN/q38/law.json, HOST=<re-keyed 186996e32206>). The store's entries are 0700: copy as root on g08 after its hold.
# DRAFT, to check before use: (1) the graded run switches (session 3: the host laws' platform_readings log line names
# COMPASS_PREFILL_WAITS_PREVIOUS=1 COMPASS_HOST_SHORT_LAUNCH=1; HEAD has both); (2) c512's graded draw w2g3600 (not an
# a1sldsrpt dir: look in q38/diag_q512); (3) c1..c256 client = Cell A's (10 warmup a lane, seed 42, send-order seed 0).
# POINT: c1 ... c512.
LAWS=$IN/laws/Q38.env MODEL=$IN/models/q38 RUN_SWITCHES="COMPASS_PREFILL_WAITS_PREVIOUS=1 COMPASS_HOST_SHORT_LAUNCH=1"
ARGS=(--trust-remote-code -tp 1 --kv_cache_dtype fp8 --index-cache-dtype bf16 --block-size 64 --enable_prefix_caching
  --max-model-len 262144 --max-num-seqs 256 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.9 --method mtp
  --num-speculative-tokens 2 --spec-decode-acceptance-length 1.88)
. "$(dirname "${BASH_SOURCE[0]}")/_perry.sh"
