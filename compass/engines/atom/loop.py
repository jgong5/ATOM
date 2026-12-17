# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's parts of the frontend's event loop (`atom.utils.compass_loop.PARTS`),
which `register` hands the loop and `compass.engines.atom.run.frontend` calls
on a simulated run, before the API server makes its loop.

Each part reads ATOM's module at its call, so a test that replaces a function
of `compass.engines.atom.run` reaches the loop as well."""

import os

from atom.utils import compass_loop


def register() -> None:
    """Register ATOM's parts with the event loop."""
    compass_loop.register(
        fast_paths=fast_paths,
        record_dir=record_dir,
        intake_terms=intake_terms,
        stamp_router_conn=stamp_router_conn,
        inline_extra=inline_extra,
        id_count=id_count,
        settle_at_send=settle_at_send,
    )


def fast_paths() -> None:
    """Install the frontend's fast paths (`compass.engines.atom.run.fe_fastpaths`)."""
    from compass.engines.atom.run import fe_fastpaths

    fe_fastpaths.install()


def record_dir() -> str | None:
    """The parity record's directory (`compass.engines.atom.parity.ENV`), or None."""
    from compass.engines.atom import parity

    return os.environ.get(parity.ENV)


def intake_terms() -> compass_loop.IntakeTerms:
    """The intake, relay and stream terms of this server's ``host`` entry."""
    from compass.engines.atom import run

    return compass_loop.IntakeTerms(
        intake=run.http_intake(),
        hull=run.http_intake_hull(),
        extrap=run.http_intake_extrap(),
        extrapolated=run.intake_extrapolated,
        intake_bytes=run.http_intake_bytes(),
        relay=run.relay(),
        relay_bytes=run.relay_bytes(),
        stream=run.http_stream(),
        knot=run.http_intake_knot(),
    )


def stamp_router_conn(arrival: float, new: bool, conn: int) -> None:
    """`compass.engines.atom.run.stamp_router_conn`."""
    from compass.engines.atom import run

    run.stamp_router_conn(arrival, new, conn)


def inline_extra(body: bytes) -> int:
    """`compass.engines.atom.run.handoff.inline_extra`: the bytes the ids
    `body`'s hand-off reference stands for would add to it inline, less its own."""
    from compass.engines.atom.run import handoff

    return handoff.inline_extra(body)


def id_count(ids: list) -> int:
    """The ids a ``prompt_token_ids`` list holds: its length, or those a
    hand-off reference stands for (`compass.engines.atom.run.handoff.reference_ids`)."""
    from compass.engines.atom.run import handoff

    if ids and ids[0] == handoff.REF:
        return handoff.reference_ids(ids)
    return len(ids)


#: The attribute marking an ``add_request`` that `settle_at_send` wrapped.
_SETTLES = "compass_settles_trigger"


def settle_at_send() -> None:
    """Have every engine manager's ``add_request`` in this process settle the
    trigger of the request it sends to its engine
    (`atom.utils.compass_loop.settle_trigger`), once a process: under the send
    floor, a trigger is unsettled until then."""
    from atom.model_engine import engine_core_mgr

    for cls in vars(engine_core_mgr).values():
        add_request = vars(cls).get("add_request") if isinstance(cls, type) else None
        if add_request is not None and not getattr(add_request, _SETTLES, False):
            cls.add_request = _settling(add_request)


def _settling(add_request):
    """`add_request`, which settles the trigger of the request it sends."""

    def added(self, *args, **kwargs):
        out = add_request(self, *args, **kwargs)
        compass_loop.settle_trigger()
        return out

    setattr(added, _SETTLES, True)
    return added
