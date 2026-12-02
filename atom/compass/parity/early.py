# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recorded real run's P/D early handoffs (ROCm/ATOM #3773 + #3976), stamped
on the calls ATOM makes to answer them.

Under early handoff prefill's scheduler connector, in each engine-core process,
tells its front end that a request's prefill was scheduled
(`EarlyAnswerSender.send`, the request's ``transfer_id`` over an IPC socket);
the API server's listener thread runs the callback the request registered
before its submit (`EarlyAnswerListener.expect`), and the server answers the
router in two NDJSON lines (`api_server._nonstream_response`): line 1, the
handoff decode's write request is built from, at once, and line 2, the
prefill's end, when the engine ends it. Nothing here changes what ATOM does:
each wrap calls ATOM's own and only stamps around it, on this host's
monotonic clock, the step record's, and keeps the lines in memory.

An engine core recording its steps (`atom.compass.run.engine`) installs
`install_sender`: each answer it sends is a line of ``dp<rank>.early.jsonl``
beside its record, ``{"transfer_id", "t_send_ns": [enter, exit]}``, written by
`write_sender` as the engine leaves its loop or stops, beside its holds
(`holds.write`); an engine that sent none writes none.

A recorded API server (`atom.compass.run._record_host`, not a front-end
worker: a prefill at ``--api-server-count`` above one offers no early
handoff) installs `install_frontend`: each early request is a line of
`FRONTEND` beside its intake stamps, ``{"transfer_id", "t_expect_ns",
"t_answer_ns", "dp_rank", "t_line1_ns", "t_line2_ns", "bytes"}``:
``t_expect_ns``, when it registered its callback, before its submit;
``t_answer_ns``, when the listener thread ran that callback, the answer's
receipt (None where none came: the request ended first, or its router left);
``dp_rank``, the rank line 1 names; and ``t_line<k>_ns``, ``[start, end]`` of
line `k`'s send, from the body iterator's handing it to the response to the
response's asking for the next, its send done; ``bytes``, each line's. A
request whose router left before line 2 has no ``t_line2_ns``. The lines are
written when the server stops, as its intake stamps are moved then
(`atom.compass.run._move_line_files`); a server that registered no early
request writes none.

The joins: `transfer_id` is the one key every side of an early handoff names,
the router's stamps (``ATOM_COMPASS_ROUTER_STAMPS``, `atom/mesh/src/
compass_stamps.rs`, which `deploy.sh` record points at `ROUTER_STAMPS` in the
deployment's directory) and prefill's chunked transfers (`writes`) included.
`read_senders`, `read_frontend` and `read_router` read them back, and
`instance_clock` puts an instance's stamps on the deployment node's clock;
`atom.compass.fit.handoff` and `compass fit host`'s relay pairing
(`step_linear_fit.fit_relay`) read them.
"""

from __future__ import annotations

import functools
import json
import time
from pathlib import Path

#: The engine core's file beside ``dp<rank>.jsonl``.
SENDER_SUFFIX = ".early.jsonl"
#: The API server's file beside its intake stamps.
FRONTEND = "early.frontend.jsonl"
#: The router's stamps in a deployment's directory (`deploy.sh` record), each
#: line ``<ns> <kind> <transfer id>``, and the kinds it stamps.
ROUTER_STAMPS = "router.stamps"
ROUTER_KINDS = ("l1", "d", "l2", "drop")
#: The marker of a function this module installed.
_STAMPED = "compass_early_stamped"
#: Where this engine core writes its sends, and the lines so far; None while
#: not recording.
_sent: tuple[Path, list] | None = None
#: Each early request the API server registered, by transfer id.
_answers: dict[str, dict] = {}


def install_sender(path) -> None:
    """Stamp this engine core's early answers into `path` from now on."""
    from atom.kv_transfer.disaggregation.mooncake import early_answer

    global _sent
    _sent = (Path(path), [])
    send = early_answer.EarlyAnswerSender.send
    if getattr(send, _STAMPED, False):
        return

    @functools.wraps(send)
    def stamped(self, transfer_id):
        enter = time.monotonic_ns()
        reply = send(self, transfer_id)
        if _sent is not None:
            _sent[1].append(
                {"transfer_id": transfer_id, "t_send_ns": [enter, time.monotonic_ns()]}
            )
        return reply

    setattr(stamped, _STAMPED, True)
    early_answer.EarlyAnswerSender.send = stamped


def write_sender() -> None:
    """Write this engine core's answers so far, whole, where `install_sender`
    named; nothing where it was not called or nothing was sent."""
    if _sent is None or not _sent[1]:
        return
    _write(*_sent)


def install_frontend(record) -> None:
    """Stamp this API server's early requests into `FRONTEND` under the
    directory `record` from now on, written as the server stops. The API
    server's module is found loaded, never imported here: run as `__main__`
    it would be imported again as another copy, whose bindings serve
    nothing."""
    from atom.compass import run as compass_run
    from atom.compass.run.early_handoff import _api_servers
    from atom.kv_transfer.disaggregation.mooncake import early_answer

    expect = early_answer.EarlyAnswerListener.expect
    if not getattr(expect, _STAMPED, False):

        @functools.wraps(expect)
        def stamped_expect(self, transfer_id, callback):
            line = {
                "transfer_id": transfer_id,
                "t_expect_ns": time.monotonic_ns(),
                "t_answer_ns": None,
            }
            _answers[transfer_id] = line

            def answered():
                line["t_answer_ns"] = time.monotonic_ns()
                return callback()

            return expect(self, transfer_id, answered)

        setattr(stamped_expect, _STAMPED, True)
        early_answer.EarlyAnswerListener.expect = stamped_expect
    # Called by name from the API server's handlers, so each loaded copy's
    # binding is the one replaced: `__main__` under ``python -m``, or the
    # package module where it was imported.
    for api_server in _api_servers():
        respond = api_server._nonstream_response
        if not getattr(respond, _STAMPED, False):
            api_server._nonstream_response = _stamped_response(respond)
    compass_run._line_files.append(_FrontendLines(Path(record) / FRONTEND))
    compass_run._move_at_stop()


def _stamped_response(respond):
    @functools.wraps(respond)
    def stamped(body, final_output):
        response = respond(body, final_output)
        meta = final_output.get("kv_transfer_output_meta_info") or {}
        line = (
            _answers.get(meta.get("transfer_id"))
            if final_output.get("_early_prefill") is not None
            else None
        )
        if line is not None:
            line["dp_rank"] = meta.get("dp_rank")
            response.body_iterator = _stamped_lines(response.body_iterator, line)
        return response

    setattr(stamped, _STAMPED, True)
    return stamped


async def _stamped_lines(lines, line: dict):
    """`lines`, an NDJSON answer's body, each chunk's send stamped on `line`
    as ``t_line<k>_ns``; closed with this, so a router that leaves aborts the
    prefill as ATOM's body does."""
    k = 0
    try:
        async for chunk in lines:
            start = time.monotonic_ns()
            yield chunk
            k += 1
            line[f"t_line{k}_ns"] = [start, time.monotonic_ns()]
            line.setdefault("bytes", []).append(len(chunk))
    finally:
        await lines.aclose()


class _FrontendLines:
    """The API server's early requests, written to `path` as its line files
    are moved at its stop (`atom.compass.run._move_line_files`)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def move(self) -> None:
        if _answers:
            _write(self.path, list(_answers.values()))


def _write(path: Path, lines: list) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text("".join(json.dumps(line) + "\n" for line in lines))
    part.replace(path)


def read_senders(steps) -> dict[str, dict]:
    """The early answers every engine core of the record directory `steps`
    sent (``dp<rank>.early.jsonl``), by transfer id, each with its ``rank``."""
    sent = {}
    for path in sorted(Path(steps).glob(f"dp*{SENDER_SUFFIX}")):
        rank = int(path.name.split(".")[0][2:])
        for line in path.read_text().splitlines():
            held = json.loads(line)
            sent[held["transfer_id"]] = held | {"rank": rank}
    return sent


def read_frontend(steps) -> dict[str, dict]:
    """The early requests the API server of the record directory `steps`
    registered (`FRONTEND`), by transfer id; none where it wrote no file."""
    path = Path(steps) / FRONTEND
    if not path.is_file():
        return {}
    lines = (json.loads(line) for line in path.read_text().splitlines())
    return {line["transfer_id"]: line for line in lines}


def read_router(path) -> dict[str, dict]:
    """The router's stamps at `path` (`ROUTER_STAMPS`), by transfer id, each
    ``{kind: ns}``, the first of a kind kept; none where there is no file."""
    path = Path(path)
    if not path.is_file():
        return {}
    stamps: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        ns, kind, key = line.split()
        stamps.setdefault(key, {}).setdefault(kind, int(ns))
    return stamps


def instance_clock(instance) -> tuple:
    """``(here, error_s)``: `here(ns)`, an instant of the clock the instance
    directory `instance` stamped on, on the clock of the node its deployment
    ran on (its router's), and the pairing's largest error, by the deployment's
    clock pairs (`atom.compass.drive.clock_pair`, which `deploy.sh` record
    writes for each instance on another node); the identity, error 0, for an
    instance on the deployment's node or a deployment with no pairs."""
    from atom.compass.drive import clock_pair

    instance = Path(instance)
    pairs, ready = instance.parent / clock_pair.FILE, instance / "server.json"
    if not pairs.is_file() or not ready.is_file():
        return (lambda ns: ns), 0.0
    node = clock_pair.node(json.loads(ready.read_text())["url"])
    offsets = clock_pair.read(pairs).get(node)
    if offsets is None:
        return (lambda ns: ns), 0.0

    def here(ns):
        offset, _ = offsets.at(ns * 1e-9)
        return round(ns - offset * 1e9)

    return here, max(error for *_, error in offsets.rows) * 1e-9
