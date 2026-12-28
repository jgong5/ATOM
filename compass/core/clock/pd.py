# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The channels every engine's prefill-decode run has: the router's paths and
the KV channels.

`prefill_decode_rows` gives them as rows ``(source, target, kind, lookahead_s,
receive)``, each the channel ``source->target:kind``. An engine's adapter
registers its LPs, with LP ``router`` where the run has one, and declares these
rows beside its own, each deployment's frontend and engine channels; the
reactions of LP ``router`` are `ROUTER_REACTIONS`.
"""

import math

#: Run-file keys for each prefill-decode side's DP width.
DP_WIDTHS = {"P": "prefill_data_parallel_size", "D": "decode_data_parallel_size"}

#: LP ``router``'s reactions: each message it handles goes on as one of its own
#: kind, ``final`` a stream's last event under a stream bypass, ``answer`` a
#: prefill frontend's refusal, and a cancel on
#: ``http`` goes on as ``http`` or as ``relay`` (the router's ``compass_router.rs``).
ROUTER_REACTIONS = {
    "http": ("http", "relay"),
    "relay": ("relay",),
    "stream": ("stream",),
    "final": ("final",),
    "answer": ("answer",),
}


def prefill_decode_rows(
    *,
    dual: bool,
    admission_s: float,
    stream_s: float,
    router_s: float,
    router_in_s: float | None,
    kv_write_req_s: float,
    kv: list[tuple[str, tuple[str, ...], tuple[str, ...]]],
    prefill: list[str] | tuple[str, ...] = ("P",),
    decode: list[str] | tuple[str, ...] = ("D",),
) -> tuple[list, list]:
    """The rows of the router's paths, and those of the KV channels.

    `prefill` and `decode` name each side's deployments, whose frontends are LP
    ``frontend-<name>``. Requests enter at a prefill frontend and the stream
    leaves from a decode frontend. The paths across the router are the request,
    ``http``; the stream, ``stream``; a prefill frontend's refusal to traffic,
    ``answer`` (`compass.core.carriers.answer_channel`); and a prefill
    frontend's request to decode, ``relay``. With `dual` the router sends each
    request to prefill and to decode at once, so traffic has an ``http`` path
    into each frontend and prefill relays nothing.

    Each path carries the router's per-request forward cost `router_s`. Without
    `router_in_s` the router is not a process of its own and each path is one
    channel. With it the router is LP ``router``, and each path is a hop in,
    whose lookahead is `router_in_s`, and a hop out, which keeps the rest of
    the path's lookahead; both are positive, so `router_in_s` lies strictly
    between 0 and `router_s`. The router receives each hop in on a thread and
    handles it before the next. Paths that share an end share that end's hop,
    and under `dual` each prefill frontend has a hop into the router,
    ``relay``, on which the router takes its reply and drains it.

    `kv` lists each KV channel as its kind, its senders and its receivers, the
    LP of each DP rank in rank order: one LP a rank, or the same LP at every
    rank where one engine LP holds them all. Each sending and receiving rank
    pair has a channel at `kv_write_req_s`, tagged ``#dp<sending
    rank>.dp<receiving rank>``, or untagged at one rank a side.
    """
    hops = {"admission_s": admission_s, "stream_s": stream_s, "router_s": router_s}
    for name, hop_s in hops.items():
        # Adding a float to an integer too large for one raises without the name.
        if isinstance(hop_s, int) and abs(hop_s) > math.nextafter(math.inf, 0.0):
            raise ValueError(f"{name} is {hop_s!r}, an integer too large for a float")
    into, out = admission_s + router_s, stream_s + router_s
    paths = [("traffic", f"frontend-{p}", "http", into) for p in prefill]
    paths += [(f"frontend-{d}", "traffic", "stream", out) for d in decode]
    if dual:
        paths += [("traffic", f"frontend-{d}", "http", into) for d in decode]
    else:
        paths += [
            (f"frontend-{p}", f"frontend-{d}", "relay", router_s)
            for p in prefill
            for d in decode
        ]
    paths += [(f"frontend-{p}", "traffic", "answer", out) for p in prefill]
    if router_in_s is None:
        router = [(*path, "inline") for path in paths]
    elif 0.0 < router_in_s < router_s:
        router = [
            hop
            for src, dst, kind, total in paths
            for hop in (
                (src, "router", kind, router_in_s, "thread"),
                ("router", dst, kind, total - router_in_s, "inline"),
            )
        ]
        if dual:
            router += [
                (f"frontend-{p}", "router", "relay", router_in_s, "thread")
                for p in prefill
            ]
        router = list(dict.fromkeys(router))
    else:
        raise ValueError(
            f"router_in_s is {router_in_s!r} and router_s {router_s!r}; each hop "
            "through the router LP needs a positive lookahead, so 0 < router_in_s "
            "< router_s"
        )
    return router, [
        (
            src,
            dst,
            kind if len(senders) == len(receivers) == 1 else f"{kind}#dp{s}.dp{r}",
            kv_write_req_s,
            "inline",
        )
        for kind, senders, receivers in kv
        for s, src in enumerate(senders)
        for r, dst in enumerate(receivers)
    ]
