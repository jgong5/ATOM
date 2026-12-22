# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's projection: the integers off a scheduled batch, as a `BatchView`.

A decode batch states each request's length with the token it decodes, an
extend batch each request's cached prefix and the tokens it extends by; a
mixed batch's decoding requests extend by one. Every request samples a token
but the one whose prefill the batch chunks.
"""

from compass.cost.shape import BatchView, RequestShape


def batch_view(batch) -> BatchView:
    """The step `batch`, a ``ScheduleBatch``, runs, one row a request."""
    if batch.forward_mode.is_decode():
        rows = tuple(RequestShape(1, int(n), decode=True) for n in batch.seq_lens_cpu)
        return BatchView(rows, produces_output=True)
    decoding = {id(r) for r in batch.decoding_reqs or ()}
    rows = tuple(
        RequestShape(n, p + n, decode=id(r) in decoding)
        for r, p, n in zip(batch.reqs, batch.prefix_lens, batch.extend_lens)
    )
    return BatchView(
        rows, produces_output=any(r is not batch.chunked_req for r in batch.reqs)
    )
