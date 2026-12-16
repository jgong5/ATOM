# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What an MLPerf client run writes in OUT, read by the same tools as an aiperf run's.

- ``client/events.jsonl``: every event record the client published, written by
  its own ``JSONLWriter`` (`records.Records`), a sent turn's prompt left out.
  The client's metrics are recomputed from it (`records.aggregate`).
- ``client/mlperf_turns.jsonl``: every turn sent, one `Request` a line, times
  in simulated seconds; `read_turns` reads them back.
- ``artifacts/profile_export.jsonl``: one record per turn that ended, shaped as
  aiperf's per-request records are where `compass.tools.validate.curves` reads
  them: ``metadata`` with ``benchmark_phase`` (``profiling`` for a window turn,
  ``tail`` for one issued after tracking stopped, which `curves.profiled`
  leaves out), ``request_start_ns`` and ``request_end_ns`` on the Compass clock
  (seconds as ns past `EPOCH_NS`), and ``metrics`` in ms and tokens: TTFT,
  the inter-token latency (the turn's TPOT), the request latency and both
  lengths; ``error`` for a failed turn.
- ``artifacts/client_run.json``: the export `served` and `curves` read, each
  window turn named by its response id with its source conversation as its
  trace, and the run's ``arguments`` (``phases.profiling.concurrency`` among
  them).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

from compass.core.carriers import EPOCH_NS

EVENTS = "client/events.jsonl"
TURNS = "client/mlperf_turns.jsonl"
RECORDS = "artifacts/profile_export.jsonl"
CLIENT_RUN = "artifacts/client_run.json"
REPORT = "artifacts/mlperf.json"
#: The client's own report and final metrics snapshot.
SUMMARY = "artifacts/result_summary.json"
SNAPSHOT = "artifacts/final_snapshot.json"


@dataclass
class Request:
    """One client turn sent, or failed unsent after its conversation failed."""

    id: int
    logical_id: str
    source_id: str
    repeat: int
    #: The turn's index among its conversation's client turns, from 0, and its
    #: dataset ``turn`` number.
    index: int
    turn: int
    issued: float
    #: Whether it was issued while performance tracking was on: a window turn.
    tracked: bool
    first: float | None = None
    end: float | None = None
    error: str | None = None
    #: Tokens: the server's prompt and output counts, and the output asked for.
    isl: int | None = None
    osl: int | None = None
    osl_target: int | None = None
    #: The ``id`` of the response's first data chunk.
    response_id: str | None = None
    #: Whether it was sent; False for a synthetic failure.
    sent: bool = True
    #: The client's query id, and the server's finish reason.
    query_id: str | None = None
    finish_reason: str | None = None


def _ns(seconds: float) -> int:
    return round(seconds * 1e9) + EPOCH_NS


def tpot_s(r: Request) -> float | None:
    """A turn's TPOT: its time after the first fragment over its tokens after it."""
    if r.first is None or r.end is None or not r.osl or r.osl <= 1:
        return None
    return (r.end - r.first) / (r.osl - 1)


def write_turns(requests, path) -> None:
    with open(path, "w") as f:
        f.writelines(json.dumps(dataclasses.asdict(r)) + "\n" for r in requests)


def read_turns(path) -> list[Request]:
    with open(path) as f:
        return [Request(**json.loads(line)) for line in f if line.strip()]


def _ms(seconds: float | None) -> dict | None:
    return None if seconds is None else {"value": seconds * 1000.0, "unit": "ms"}


def record(r: Request) -> dict:
    """`r`'s aiperf-shaped record."""
    metrics = {
        "time_to_first_token": _ms(None if r.first is None else r.first - r.issued),
        "inter_token_latency": _ms(tpot_s(r)),
        "request_latency": _ms(r.end - r.issued),
        "input_sequence_length": (
            None if r.isl is None else {"value": r.isl, "unit": "tokens"}
        ),
        "output_sequence_length": (
            None if r.osl is None else {"value": r.osl, "unit": "tokens"}
        ),
    }
    return {
        "metadata": {
            "benchmark_phase": "profiling" if r.tracked else "tail",
            "x_request_id": str(r.id),
            "conversation_id": r.logical_id,
            "turn_index": r.index,
            "request_start_ns": _ns(r.issued),
            "request_end_ns": _ns(r.end),
        },
        "metrics": {k: v for k, v in metrics.items() if v is not None},
        "error": (
            None if r.error is None else {"type": "MLPerfTurnError", "message": r.error}
        ),
    }


def write_artifacts(
    out, requests, arguments: dict, sampling: dict, after: list[str] | None = None
) -> None:
    out = Path(out)
    (out / "artifacts").mkdir(exist_ok=True)
    with open(out / RECORDS, "w") as f:
        for r in requests:
            if r.sent and r.end is not None:
                f.write(json.dumps(record(r)) + "\n")
    named = {
        r.response_id: {"trace": r.source_id, "sampling": sampling}
        for r in requests
        if r.tracked and r.sent and r.response_id
    }
    unnamed = [
        {
            "x_request_id": str(r.id),
            "phase": "profiling" if r.tracked else "tail",
            "trace": r.source_id,
        }
        for r in requests
        if r.sent and not r.response_id
    ]
    export = {
        "requests": named,
        "warmup": {},
        "unnamed": unnamed,
        "traces": sorted({r.source_id for r in requests}),
        "sessions": {},
        "arguments": arguments,
    }
    if after:
        export["after"] = after
    (out / CLIENT_RUN).write_text(json.dumps(export, sort_keys=True))
