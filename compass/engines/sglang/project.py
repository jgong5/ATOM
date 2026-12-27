# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's projection: the integers off a scheduled batch, as a `BatchView`.

A decode batch states each request's length with the token it decodes, an
extend batch each request's cached prefix and the tokens it extends by; a
mixed batch's decoding requests extend by one. The LM head runs on every
request's last row, that of the one whose prefill the batch chunks too, though
SGLang drops its token.

A decode batch runs at the size of the CUDA graph it replays, the smallest
`DecodeCudaGraphRunner` captured that holds it or, unpadded, that of its own size,
and eagerly where there is none; an extend or mixed batch replays no decode graph.

When one request of a batch asks for output logprobs, SGLang computes them for
every row.
"""

from compass.cost.shape import BatchView, Logprobs, RequestShape

#: `Sampler.forward`'s passes over a row's vocabulary: the log-softmax, or the
#: log of the probabilities it samples from, then the clamp, in place.
LOGPROB_PASSES = (("fp32", 1, 1), ("fp32", 1, 1))


def _logprobs(batch, rows) -> Logprobs | None:
    if not batch.return_logprob:
        return None
    return Logprobs(len(rows), LOGPROB_PASSES, max(batch.top_logprobs_nums))


def batch_view(batch, graphs=(), padded=True) -> BatchView:
    """The step `batch`, a ``ScheduleBatch``, runs, one row a request; `graphs`
    the sizes of the decode graphs its server captured, ascending, `padded` whether
    a smaller batch runs in one."""
    if batch.forward_mode.is_decode():
        rows = tuple(RequestShape(1, int(n), decode=True) for n in batch.seq_lens_cpu)
        size = next((n for n in graphs if n >= len(rows)), None)
        size = size if padded or size == len(rows) else None
        return BatchView(
            rows,
            graph_rows=size,
            produces_output=True,
            logprobs=_logprobs(batch, rows),
        )
    decoding = {id(r) for r in batch.decoding_reqs or ()}
    rows = tuple(
        RequestShape(n, p + n, decode=id(r) in decoding)
        for r, p, n in zip(batch.reqs, batch.prefix_lens, batch.extend_lens)
    )
    return BatchView(rows, produces_output=True, logprobs=_logprobs(batch, rows))
