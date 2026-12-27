# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The run file: one JSON object every process of a simulated run reads.

A run is on when `ENV` names the file; the processes a run spawns inherit it.
`CLOCK_ENV`, where set, names the Clock Authority's endpoint in place of the
file's ``clock_endpoint``. `spec` checks the keys every engine's run reads;
an engine's adapter checks its own.
"""

import json
import os
import re
import sys
from pathlib import Path

ENV = "ATOM_COMPASS_RUN"
CLOCK_ENV = "ATOM_COMPASS_CLOCK_ENDPOINT"
#: The run-file key that gives grants their ceilings.
LOCAL_GRANTS = "local_grants"
#: The run-file key that widens those ceilings.
WIDE_LOCAL_GRANTS = "wide_local_grants"
#: The run-file key that serves the authority's connections on one thread.
SELECT_SERVE = "select_serve"
#: The run-file key of each side's worker order in the router, a per-run outcome.
WORKER_ORDER = "worker_order"
#: The run-file key that hands a prompt's ids from prefill to decode by reference.
IDS_BY_REF = "ids_by_ref"
#: The run-file key that makes CPython's full collections rare in every
#: process of the run.
RARE_FULL_GC = "rare_full_gc"
#: The run-file key that declares LP mooncake_store's calls answered in pairs
#: (`channels.ChannelTable.mark_paired`); it rides the decode lead.
STORE_PAIRED = "store_paired"
#: The run-file key that has a decode DP group state a send floor at a step
#: every rank of it idles (`LPRuntime.advance_group`).
DECODE_IDLE_FLOOR = "decode_idle_floor"
#: D3.9's run-file keys beside a pipelined prefill, each riding the decode
#: lead (`compass.engines.atom.topology.SERVE_LEAD`, `PIPELINE_LEAD`,
#: `RELAY_FLOOR`): none adds a channel or moves a send.
SERVE_LEAD, PIPELINE_LEAD, RELAY_FLOOR = "serve_lead", "pipeline_lead", "relay_floor"
#: The run-file key of the KV call law ``COMPASS_KV_CALL_LAW`` names, copied by
#: the run command, from which every process reads a serving stage's least
#: notice alike (D3.9 decision 3); per run, as the variable it copies.
KV_CALL_LAW = "kv_call_law"
#: The run-file key of the router LP's queue of servers.
ROUTER_QUEUE = "router_queue"
#: The fields of that entry that its parameters file gives.
ROUTER_QUEUE_FIELDS = ("workers", "request_s", "relay_s", "chunk_s", "prepare", "mode")
#: Keys that differ between two runs of one configuration, kept out of its name.
#: The store is a place: the memory readings a run reads from it are keyed by
#: the configuration and the machine spec, which the name holds. Local grants
#: change how many calls a run makes, not its schedule.
PER_RUN = (
    "clock_endpoint",
    "kv_read_done_address",
    "prefill_kv_address",
    "decode_kv_address",
    "out_dir",
    "client_runs",
    "router",
    "store",
    WORKER_ORDER,
    LOCAL_GRANTS,
    WIDE_LOCAL_GRANTS,
    IDS_BY_REF,
    SELECT_SERVE,
    RARE_FULL_GC,
    STORE_PAIRED,
    DECODE_IDLE_FLOOR,
    SERVE_LEAD,
    PIPELINE_LEAD,
    RELAY_FLOOR,
    KV_CALL_LAW,
)


def spec() -> dict | None:
    """The run file's mapping, or None on a real run."""
    path = os.environ.get(ENV)
    if not path:
        return None
    run = json.loads(Path(path).read_text())
    bound = run.get("bound_s")
    # Comparisons: `math.isfinite` raises on an int too large for a float.
    if not isinstance(bound, (int, float)) or not abs(bound) <= sys.float_info.max:
        raise ValueError(
            f"{path}: bound_s is {bound!r}; a run needs a finite simulated-time "
            "bound, or a timer nobody declared daemon keeps it alive forever"
        )
    if bound > 2.0**24:
        raise ValueError(
            f"{path}: bound_s is {bound!r}; past 2**24 s, a sum of lookaheads "
            "can round by more than the clock's PATH_SLACK_S"
        )
    if run.get("on_refusal", "mark") not in ("mark", "abort"):
        raise ValueError(
            f"{path}: on_refusal is {run['on_refusal']!r}; a step no cost source "
            "answers is marked and the run continues (mark), or ends it (abort)"
        )
    count = run.get("client_runs", 1)
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError(
            f"{path}: client_runs is {count!r}; a server serves a positive number "
            "of client runs, or null for no limit"
        )
    run["clock_endpoint"] = os.environ.get(CLOCK_ENV, run.get("clock_endpoint"))
    return run


def address(run: dict, key: str, offset: int = 0) -> str:
    """The `tcp://host:port` the run file states under `key`, its port `offset` higher."""
    # A wildcard, a name or port 0 can bind and never be reached: the run hangs.
    host = r"(?!0\.0\.0\.0:)[0-9]+(?:\.[0-9]+){3}"
    stated = re.fullmatch(rf"(tcp://{host}):([1-9][0-9]*)", str(run[key]))
    if not stated:
        raise ValueError(
            f"{key} is {run[key]!r}, not tcp://host:port with a numeric IPv4 "
            "host the other server reaches and a port from 1"
        )
    return f"{stated[1]}:{int(stated[2]) + offset}"


def configuration(run: dict) -> dict:
    """The run file without its per-run keys: what names its configuration."""
    return {k: v for k, v in run.items() if k not in PER_RUN}
