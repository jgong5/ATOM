# SPDX-License-Identifier: MIT
"""The router as a queue of servers (``COMPASS_ROUTER_QUEUE=1``, wuhuikx/LLM-Booster#752).

`deploy.sh run` freezes the switch into the run file as ``router_queue``
(`build_entry`): the queue's servers and CPU terms from `PARAMS_FILE` (bench 3,
`ROUTER_QUEUE_PARAMS_ENV` names another), its mode (`MODE_ENV`, the file's by
default) and the run's ``router_s``, and hands the entry to the router LP as
``ATOM_COMPASS_ROUTER_QUEUE`` (`atom/mesh/src/compass_router.rs`, `Queue`).

Each message the router LP handles holds a server of its pool for its CPU: a
request the prepare pool's (0.241 ms + 2.984 ns a body byte), then a tokio
worker's (its share of 0.36 ms + 19.2 ns/B), its relay to decode a worker for
the rest of that share, each relayed stream event 40 us. Under mode ``wait``
a message goes on its channel's lookahead plus its waits for a server: the
``router_s`` the CAL priced stays the router's service, and what grows with
the total request rate of a larger xPyD is the queue in front of it. Under
``replace`` it goes on once its waits and CPU outlast ``router_s``, which the
hop keeps as its floor, so no message arrives inside its channel's lookahead.
With the switch off nothing here runs and the router LP has no queue.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from compass.core.clock.channels import hop
from compass.core.runfile import ROUTER_QUEUE as ENTRY  # noqa: F401  read by deploy.sh
from compass.core.runfile import ROUTER_QUEUE_FIELDS as FIELDS

ENV = "COMPASS_ROUTER_QUEUE"
ROUTER_QUEUE_PARAMS_ENV = "COMPASS_ROUTER_QUEUE_PARAMS"
MODE_ENV = "COMPASS_ROUTER_QUEUE_MODE"
PARAMS_FILE = (
    Path(__file__).parents[2] / "cost" / "networks" / "atomesh-router-queue-b3.json"
)


def build_entry(run: dict, environ=None) -> dict | None:
    """The run file's ``router_queue`` entry, or None with the switch off.
    Refused on a run with no router LP (``router_in_s``) to queue in, and under
    a chunked transfer, whose decode copy the router sends with no relay."""
    environ = os.environ if environ is None else environ
    value = environ.get(ENV, "")
    if value not in ("", "0", "1"):
        raise ValueError(f"{ENV} is {value!r}: set it to 1, or 0 or unset for off")
    if value != "1":
        return None
    if "router_in_s" not in run or "router_s" not in run:
        raise ValueError(f"{ENV}=1 queues in the router LP and this run has none")
    from compass.engines.atom.run import KV_CHUNKED

    if run.get(KV_CHUNKED, False):
        raise ValueError(
            f"{ENV}=1 queues each request's relay to decode in the router LP, and "
            f"under a chunked transfer ({KV_CHUNKED}) the router sends decode its "
            "copy with no relay, so the queue would hold none of that CPU"
        )
    path = Path(environ.get(ROUTER_QUEUE_PARAMS_ENV) or PARAMS_FILE)
    doc = json.loads(path.read_text())
    entry = {k: doc[k] for k in FIELDS}
    entry["mode"] = environ.get(MODE_ENV) or entry["mode"]
    if entry["mode"] not in ("wait", "replace"):
        raise ValueError(f"{MODE_ENV} is {entry['mode']!r}, not wait or replace")
    if not (int(entry["workers"]) > 0 and entry["chunk_s"] >= 0):
        raise ValueError(f"router queue parameters {path}: workers and chunk_s")
    entry["router_s"] = hop(run, "router_s")
    entry["params"] = doc.get("name", str(path))
    return entry
