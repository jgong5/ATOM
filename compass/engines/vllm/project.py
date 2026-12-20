# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's projection: the integers off a scheduler output, as a `BatchView`.

A scheduler output states each scheduled request's tokens this step and those
computed before it, and a request's prefill (its prompt, and on a resume the
tokens it had generated) only in the step that first schedules it, so the
caller keeps `lens`, the prefill length of each request in flight.
"""

from compass.cost.shape import BatchView, RequestShape


def batch_view(so, lens: dict[str, int]) -> BatchView:
    """The step `so` schedules, one row a request; `lens` takes the prefill
    lengths `so` states and drops the requests it finishes."""
    for req_id in so.finished_req_ids:
        lens.pop(req_id, None)
    for req in so.scheduled_new_reqs:
        lens[req.req_id] = len(req.prefill_token_ids)
    rows = [
        RequestShape(n, done + n, decode=done >= lens[req_id])
        for req_id, n, done in scheduled(so)
    ]
    return BatchView(tuple(rows), produces_output=any(sampled(so, lens)))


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
