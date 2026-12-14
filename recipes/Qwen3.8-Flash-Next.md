# Qwen3.8-Flash-Next Usage Guide

[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) is a
multimodal MoE model combining Gated DeltaNet (GDN), sparse attention (QSA),
and n-gram memory. ATOM supports text and image inference with BF16 or FP8
weights, BF16 activations, and a BF16 or FP8 KV cache.

## Preparing the environment

Follow the [ATOM installation instructions](../README.md). Use the
dependencies pinned by ATOM, including `transformers==5.16.1`, which provides
the model configuration and multimodal processor.

## Serving FP8 on one GPU

```bash
python -m atom.entrypoints.openai_server \
  --model Qwen/Qwen3.8-Flash-Next-FP8 \
  --trust-remote-code \
  -tp 1
```

The API listens on port 8000 by default. Use
`Qwen/Qwen3.8-Flash-Next-FP8` as the `model` in API requests.

The KV cache is BF16 by default. The default block size already satisfies
`indexer_compress_ratio` (4); no block-size override is needed.

## FP8 KV cache

```bash
python -m atom.entrypoints.openai_server \
  --model Qwen/Qwen3.8-Flash-Next-FP8 \
  --trust-remote-code \
  -tp 1 \
  --kv_cache_dtype fp8 --index-cache-dtype bf16 --block-size 64
```

`--kv_cache_dtype fp8` stores the QSA K/V as E4M3 with one FP32 scale per
token and KV head, which fits about 1.65x the tokens of a BF16 cache. The
compressed index keys follow the KV dtype unless `--index-cache-dtype` is
given: `bf16`, `fp8` (one FP32 scale a row) or `fp4` (MXFP4). The raw index
keys stay BF16. With `--block-size 64` and a BF16 index cache, prefill index
scoring runs on the FlyDSL kernel, which takes BF16 keys only; this is the
recommended combination. FP4 index keys work but score slower than FP8 or
BF16 on MI355X. The MTP draft layer keeps BF16 caches unless
`ATOM_QSA_DRAFT_KV_BF16=0`.

Choose a GPU with enough memory for the weights, recurrent state, and KV
cache. Adjust `--max-num-seqs`, `--max-model-len`, and
`--max-num-batched-tokens` for the available memory and workload.
In particular, `--max-num-seqs` defaults to 512; lowering it reduces the
preallocated recurrent-state memory. These are resource controls, not
model-specific requirements.

## Native MTP

Use the draft weights included in the same checkpoint:

```bash
python -m atom.entrypoints.openai_server \
  --model Qwen/Qwen3.8-Flash-Next-FP8 \
  --trust-remote-code \
  -tp 1 \
  --method mtp --num-speculative-tokens 2 \
  --no-enable_prefix_caching
```

Draft depths 1, 2, and 3 are supported. The checkpoint contains one draft
layer, reused at each step; no separate draft model is needed. The target
and draft share the embedding and output head.

## DP attention with expert parallelism

```bash
python -m atom.entrypoints.openai_server \
  --model Qwen/Qwen3.8-Flash-Next-FP8 \
  --trust-remote-code \
  -tp 4 --enable-dp-attention --enable-expert-parallel
```

Each GPU serves its own requests at attention TP1 (QSA, GDN and PLE run as
on one GPU), and the routed experts are split over the GPUs. DP attention
requires `--enable-expert-parallel`; native MTP flags apply as on one GPU.
Each GPU's process pins its own copy of the PLE n-gram table in host memory
(about 48 GiB for the FP8 checkpoint).

## Prefill-decode disaggregation

The `mooncake` connector moves a request's QSA pages and then its GDN and PLE
state. Start the prefill and decode servers, then route through `atomesh`:

```bash
# Prefill
ATOM_MOONCAKE_MATCHED_RAILS=auto python -m atom.entrypoints.openai_server \
  --model Qwen/Qwen3.8-Flash-Next-FP8 --trust-remote-code -tp 1 \
  --server-port 8010 \
  --kv-transfer-config '{"kv_role":"kv_producer","kv_connector":"mooncake","handshake_port":6301}'

# Decode
python -m atom.entrypoints.openai_server \
  --model Qwen/Qwen3.8-Flash-Next-FP8 --trust-remote-code -tp 1 \
  --server-port 8020 \
  --kv-transfer-config '{"kv_role":"kv_consumer","kv_connector":"mooncake","handshake_port":6401}'

atomesh launch --host 0.0.0.0 --port 8000 --pd-disaggregation \
  --prefill "http://<PREFILL_IP>:8010" --decode "http://<DECODE_IP>:8020" \
  --policy random --backend atom --disable-health-check --disable-circuit-breaker
```

Both sides must run the same model, cache formats and attention TP, so that
their state slots match; DP-attention sides (`-tp N --enable-dp-attention
--enable-expert-parallel`, with `MORI_SHMEM_MODE=ISOLATION`) work as well.
MTP, MoRIIO and Mooncake combined with an offload tier are rejected for P/D.
When `ROCR_VISIBLE_DEVICES` lists GPU UUIDs rather than indices, name each
side's RDMA device in the transfer config (`"ib_device":"ionic_0"`).

`ATOM_MOONCAKE_MATCHED_RAILS=auto` has the prefill write each decode rank
through the HCA of the same name as the decode's; without it, a prefill on
`ionic_0` writing to a decode on `ionic_1` fails with retry-exceeded errors.

Mooncake moves the bytes over RDMA only when the container's ibverbs provider
matches the host's NIC driver. On AMD Pollara (`ionic`) hosts whose image
ships another `libionic` than the host, mount the host's provider read-only
into both containers:

```bash
host_ionic=$(readlink -f /usr/lib/x86_64-linux-gnu/libionic.so.1)
podman run ... \
  -v "$host_ionic:/usr/lib/x86_64-linux-gnu/libionic.so.1:ro" \
  -v /usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /etc/libibverbs.d/ionic.driver:/etc/libibverbs.d/ionic.driver:ro \
  ...
```

Without a matching provider Mooncake finds no HCA. ATOM then refuses to start
the RDMA engine (#4811) rather than move the KV through intra-node copies.

## Usage notes and limitations

- For image requests, use `--no-enable_prefix_caching` and sufficient cache
  capacity to avoid preemption until the image caching/recompute limitations
  are resolved. Image prompts must fit within `--max-num-batched-tokens`.
- Preserve the checkpoint's quantization exclusions and `ple_embedding_dtype`
  when present. GDN inputs support unquantized weights or per-channel FP8 QKV/Z
  with unquantized B/A. GDN input online quantization is not supported.
- PTPC (`compressed-tensors`) checkpoint loading is supported, but end-to-end
  execution on gfx950 is blocked by the default small-batch MoE dispatch:
  its second-stage kernel requires a 256-aligned intermediate size, whereas
  this model uses 640. The FP8 example above uses block-wise quantization.
- Chunked text prefill and full decode CUDA graphs are supported. Piecewise
  compilation/CUDA graphs are not supported.
- Only native MTP speculation is supported. Pipeline parallelism, context
  parallelism, and TBO are not supported.
- LMCache offload (`lmcache_offload`, `lmcache_mp`) stores the QSA pages plus
  a checkpoint of the GDN and PLE state.
  With MTP, a decode-step checkpoint is stored as the image of its verify
  step.
  `mooncake_store` is rejected: it does not carry the required state image.
- This example covers FP8 with TP1. Pure TP2 is not currently validated;
  it can fail MoE warmup on gfx950 due to an MoE dispatch limitation.
- Video inference and long-context accuracy have not been validated.

## GSM8K evaluation

Install the evaluation client:

```bash
python -m pip install 'lm-eval[api]'
```

With the server running, evaluate all 1,319 test questions using 5-shot chat:

```bash
lm_eval --model local-chat-completions \
  --model_args 'model=Qwen/Qwen3.8-Flash-Next-FP8,base_url=http://localhost:8000/v1/chat/completions,num_concurrent=64,max_retries=3,timeout=900,tokenized_requests=False,trust_remote_code=True' \
  --tasks gsm8k --num_fewshot 5 \
  --apply_chat_template --fewshot_as_multiturn \
  --gen_kwargs 'max_gen_toks=4096,until=<|im_end|>' \
  --log_samples --output_path ./results/gsm8k
```

The model emits reasoning before its final answer, so allow enough output
tokens to avoid truncation. The explicit stop string replaces GSM8K's default
`Question:` stop, which can prematurely end a reasoning response.
The harness scores the final `content`, not `reasoning_content`.
The timeout accommodates long requests under load; it does not change the
generation limit or scoring. Set evaluation concurrency to suit the server's
capacity.
