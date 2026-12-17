# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's parts of the frontend's event loop (`compass.core.loop.PARTS`),
which `register` hands the loop and `compass.engines.atom.run.frontend` calls
on a simulated run, before the API server makes its loop.

Each function part reads ATOM's module at its call, so a test that replaces
a function of `compass.engines.atom.run` reaches the loop as well."""

import logging
import os
import sys
from pathlib import Path

from compass.core import loop as compass_loop


def register() -> None:
    """Register ATOM's parts with the event loop, and have the lines the
    engine-neutral modules log print as ATOM's own do."""
    compass_loop.register(
        fast_paths=fast_paths,
        record_dir=record_dir,
        intake_terms=intake_terms,
        stamp_router_conn=stamp_router_conn,
        inline_extra=inline_extra,
        id_count=id_count,
        settle_at_send=settle_at_send,
        service_jobs=service_jobs,
        module_service_jobs=module_service_jobs,
        uv_step_jobs=uv_step_jobs,
        daemon_timers=daemon_timers,
        admit_params_dir=admit_params_dir,
        server_keep_alive=server_keep_alive,
        early_handoff_header=early_handoff_header,
    )
    # ATOM's logger holds the process's level and console handler.
    logging.getLogger("compass").parent = logging.getLogger("atom")


#: Service jobs by function name: a request's tokenization, a chat request's
#: media preparation (the run file prices its images), a `/metrics`
#: scrape's render, which charges nothing, and a chat request's template render
#: (``apply_chat_template``, or ``_prepare_prompt``'s render and tokenize for
#: ``/v1/messages`` and ``/v1/responses``), which the API server hands to a
#: thread and which charges what its encode calls charge.
service_jobs = frozenset(
    {
        "do_preprocess",
        "_prepare_multimodal_inputs",
        "AtomMetricsExporter.render",
        "apply_chat_template",
        "_prepare_prompt",
    }
)
#: Service jobs by module and qualified name, for names too common to match
#: bare: OpenTelemetry's tracer setup and flush, which the API server's lifespan
#: hands to a thread as it starts and as it leaves, and which charge nothing.
#: The frontend's run begins at its loop's first select, before the lifespan.
module_service_jobs = frozenset(
    {"atom.observability.tracing.initialize", "atom.observability.tracing.shutdown"}
)
#: The station jobs whose results resume a request's two later loop steps
#: (``COMPASS_HTTP_INTAKE_UVLOOP_STEPS``), by bare name.
uv_step_jobs = {"apply_chat_template": 0, "_prepare_prompt": 0, "do_preprocess": 1}
#: The API server's periodic jobs (metrics refresh, collector watch): timers
#: that do not keep the run alive.
daemon_timers = frozenset({"_periodic"})
#: Where a shipped ``COMPASS_HTTP_ADMIT`` name's parameters are, ``<name>.json``.
admit_params_dir = Path(__file__).resolve().parent / "admit_params"
#: The header an early handoff's NDJSON answer carries, the API server's
#: ``EARLY_HANDOFF_HEADER``.
early_handoff_header = b"x-atom-pd-early-handoff"
#: ATOM's API server closes a keep-alive connection idle this long, its
#: ``--timeout-keep-alive`` default (api_server.py ``main``), when not given.
SERVER_KEEP_ALIVE_DEFAULT_S = 5.0


def server_keep_alive(argv=None) -> float:
    """The seconds this API server keeps an idle connection open: its last
    ``--timeout-keep-alive`` (``serve`` puts its own first and ATOM's arguments
    after it, so the last one is the one argparse keeps), else ATOM's default."""
    argv = sys.argv if argv is None else argv
    out = SERVER_KEEP_ALIVE_DEFAULT_S
    for i, a in enumerate(argv):
        if a == "--timeout-keep-alive" and i + 1 < len(argv):
            out = float(argv[i + 1])
        elif a.startswith("--timeout-keep-alive="):
            out = float(a.split("=", 1)[1])
    return out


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
    (`compass.core.loop.settle_trigger`), once a process: under the send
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
