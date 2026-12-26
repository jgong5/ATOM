# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's projection: the integers off a scheduler output, as a `BatchView`.

A scheduler output states each scheduled request's tokens this step and those
computed before it, and a request's prefill (its prompt, and on a resume the
tokens it had generated) only in the step that first schedules it, so the
caller keeps `lens`, the prefill length of each request in flight.

A step runs at the size of the CUDA graph it replays, which `batch_view` states
as `CudaGraphManager.dispatch` picks it for a runner with no drafter.

When one request of a step asks for output logprobs, vLLM computes them for
every row.
"""

from compass.cost.shape import BatchView, Logprobs, RequestShape, sum_tokens

#: `compute_topk_scores`'s passes over a row's vocabulary, in the logits' own
#: format: the kernel that scores the ids it returns, and the sampled id's rank.
LOGPROB_PASSES = (("bf16", 1, 0), ("bf16", 1, 0))

#: The CUDA graph modes `graph_sizes` states the graphs of. vLLM settles any
#: other, `FULL`, by its attention backends as it builds the KV cache.
MODES = ("NONE", "PIECEWISE", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")


def graph_sizes(vllm_config) -> tuple[list[int], list[int]]:
    """The CUDA graphs vLLM captures under `vllm_config`, ascending: the
    requests of each graph of a one-token decode, and the tokens of each graph
    any step may run in."""
    cc, sc = vllm_config.compilation_config, vllm_config.scheduler_config
    mode, decode, tokens = cc.cudagraph_mode.name, [], []
    if mode in ("FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"):
        widest = cc.max_cudagraph_capture_size or 0
        limit = min(
            sc.max_num_seqs, widest, cc.max_decode_cudagraph_capture_tokens or widest
        )
        sizes = cc.decode_cudagraph_capture_request_sizes or []
        decode = sorted({min(n, limit) for n in sizes})
    if mode in ("PIECEWISE", "FULL_AND_PIECEWISE"):
        most = sc.max_num_seqs * vllm_config.model_config.max_model_len
        sizes = cc.prefill_cudagraph_capture_token_sizes or []
        tokens = sorted(n for n in sizes if n <= most)
    return decode, tokens


def batch_view(so, lens: dict[str, int], asks: dict, graphs=((), ())) -> BatchView:
    """The step `so` schedules, one row a request, at the size of the graph of
    `graphs` (`graph_sizes`) it replays; `lens` takes the prefill lengths `so`
    states, `asks` the top ids of each request that asks for output logprobs,
    -1 for every id, and both drop the requests it finishes."""
    for req_id in so.finished_req_ids:
        lens.pop(req_id, None)
        asks.pop(req_id, None)
    for req in so.scheduled_new_reqs:
        lens[req.req_id] = len(req.prefill_token_ids)
        if req.sampling_params.num_logprobs is not None:
            asks[req.req_id] = req.sampling_params.logprobs or 0
    # A one-token row costs a decode's time wherever it is in its prompt.
    rows = [
        RequestShape(n, done + n, decode=n == 1 or done >= lens[req_id])
        for req_id, n, done in scheduled(so)
    ]
    decode, sizes = graphs
    # A prompt's one token over a cached context runs as a decode.
    if all(r.query_tokens == 1 and r.cached_tokens for r in rows):
        sizes = (*decode, *sizes)
    tokens = sum_tokens(rows)
    size = next((n for n in sizes if n >= tokens), None)
    pure = all(done >= lens[req_id] for req_id, _, done in scheduled(so))
    tops = [asks[req_id] for req_id, *_ in scheduled(so) if req_id in asks]
    top = -1 if -1 in tops else max(tops, default=0)
    return BatchView(
        tuple(rows),
        graph_rows=size if pure else None,
        graph_tokens=None if pure else size,
        # `sample_tokens` runs the head after the graph, on each request's last
        # row, a chunk short of its prompt's too.
        produces_output=True,
        lm_head_unpadded=size is not None,
        logprobs=Logprobs(len(rows), LOGPROB_PASSES, top) if tops else None,
    )


def sampled(so, lens: dict[str, int]) -> list[bool]:
    """Whether each scheduled request samples a token this step, in
    `scheduled`'s order: whether the step reaches the end of its prefill."""
    return [done + n >= lens[r] for r, n, done in scheduled(so)]


def scheduled(so):
    """Each scheduled request's id, its tokens this step, and those computed
    before it."""
    done = {r.req_id: r.num_computed_tokens for r in so.scheduled_new_reqs}
    cached = so.scheduled_cached_reqs
    done.update(zip(cached.req_ids, cached.num_computed_tokens))
    return [(r, n, done[r]) for r, n in so.num_scheduled_tokens.items()]
