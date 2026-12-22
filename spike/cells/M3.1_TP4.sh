# M3.1_TP4: MiniMax-M3.1-Flash (Quark MXFP4) one node -tp 4 with its DSpark drafter (7 tokens), Perry's law v2MFS_hkbx
# (step a1b0b95d1bb2, host 26c996789c36; IN/laws/M31.env), graded at d8275e336 + its host-label fix, under the engine
# environment the law keys: aiter's two tuned tables, keyed by their content (compass/engines/atom/run/step_grid.py,
# TABLES), from IN/tables as the graded tree holds them (`git show d8275e336:recipe/configs/<file>`; this image's aiter
# refuses a value naming no file), and ATOM_TOKEN_GRAPH_SIZES empty: the graded runs' runner (before #2904) recorded no
# prefill token graphs, and the re-keyed store states the empty value (spike/laws.sh M31; the Ruling on #4923).
# c256 was graded on draws s5 and s10: send-order seed 5 there.
# M31_LAWS=M31R: the host laws refit at this tree under #4682's labels (spike/laws.sh M31R; the Ruling on #5377).
# POINT: c1, c8, c32, c64, c128 or c256.
LAWS=$IN/laws/${M31_LAWS:-M31}.env MODEL=$IN/models/m31 RUN_SWITCHES=
ENGINE_ENV="AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE=$IN/tables/mx8_tuned_gemm_m31.csv
  AITER_CONFIG_GEMM_BF16=$IN/tables/bf16_tuned_gemm_m31.csv ATOM_TOKEN_GRAPH_SIZES=
  ATOM_AK_MXFP8_GEMM=1 ATOM_DG_LMHEAD_AK=1 ATOM_FORCE_ATTN_TRITON=1 ATOM_M3_AK_DECODE=1 ATOM_M3_AK_DECODE_QOUT=1
  ATOM_M3_AK_INSERT=1 ATOM_M3_AK_MOE=1 ATOM_M3_AK_MOE_MAX=2048 ATOM_M3_DRAFT_AK_AR_NORM=1 ATOM_M3_DRAFT_FUSED_CTX_ROPE=1
  ATOM_M3_DRAFT_MARKOV_WIDE=1 ATOM_M3_DRAFT_POS_MAJOR=1 ATOM_M3_FUSED_DECODE=1 ATOM_M3_VERIFY_HEAD_CHUNK_TUNED=1
  ATOM_MINIMAX_AK_AR_NORM=1 ATOM_MONO_ENABLE=0 ATOM_P1_AK_WIDE=1 ATOM_P1_AR_QKV_CODES=1 ATOM_P1_DRAFT_FC_AK=1
  ATOM_P1_DRAFT_MARKOV_PERSIST=1 ATOM_P1_DSPARK_AUX_NEXT=64 ATOM_P1_FAST_CONCAT=1 ATOM_P1_FRONT_QKV_CHAIN=1
  ATOM_P1_INDEXER_SPLIT4=1 ATOM_P1_INDEXER_SPLIT4_MIN8=6 ATOM_P1_INDEXER_SPLIT4_WIDE=1 ATOM_P1_K2_SCORER=rot2_wr2_h1024
  ATOM_P1_L2_D2=1 ATOM_P1_L4_PULLQ=1 ATOM_P1_LMHEAD_RING=1 ATOM_P1_MBF_ASM=1 ATOM_P1_MBF_BACK=1 ATOM_P1_MOE_IDROWS=1
  ATOM_P1_MOE_TILES=1 ATOM_P1_PREFIX_DEMOTE_DECODE=1"
ARGS=(--trust-remote-code --tensor-parallel-size 4 --kv_cache_dtype nvfp4 --index-cache-dtype nvfp4 --block-size 128
  --enable-prefix-caching --max-model-len 1048576 --max-num-seqs 256 --max-num-batched-tokens 16384
  --gpu-memory-utilization 0.85
  --cudagraph-capture-sizes "[1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128,144,160,176,192,208,224,240,256]"
  --default-chat-template-kwargs '{"thinking_mode":"enabled"}' --timeout-keep-alive 900 --method dspark
  --draft-model "$MODEL/dspark" --num-speculative-tokens 7 --spec-decode-kv-cache-dtype fp8 --spec-decode-acceptance-length 4.04)
[ "$POINT" = c256 ] && SEED=5
. "$(dirname "${BASH_SOURCE[0]}")/_perry.sh"
