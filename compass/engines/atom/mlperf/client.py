# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One point of the client's agentic benchmark, on a transport's clock.

`run` builds what the client's CLI builds for an agentic performance run
(``commands/benchmark/execute.py``) and runs its session: the
``AgenticInferenceDataset`` read from the file as its dataset factory reads
it, its ``RuntimeSettings`` (the dataloader seed's RNG, the issue cap as
``max_issue_duration_ms``, the agentic load pattern at the concurrency), its
``AgenticInferenceConfig`` (the trajectory budget, the stop flag, salting, the
tool delays, the routing header), the ``AgenticInferenceStrategy`` with a
``ConversationManager``, its completion callback wired as
``_wire_on_sample_complete`` wires it, and a ``BenchmarkSession`` with one
performance phase. Compass supplies the event loop and clock
(`clock.ClockLoop`), the sample issuer (`traffic.SimIssuer`) and the event
publisher (`records.Records`).

Left out, each stated: no warm-up phase and no accuracy phase (the 455
methods run none in the window), no endpoint idle guard and no drain bound
(the client's defaults, None), and the client's ``load`` with no API
adapter, whose static columns feed only the HTTP request the issuer builds.
With `sigint` the 455 line's stop: once tracking has stopped and every window
turn has completed (`records.Records.on_window`), while the strategy is still
issuing, the session is stopped as a SIGINT stops it, and the turns in flight
are left to the transport.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path

from compass.engines.atom.mlperf import upstream
from compass.engines.atom.mlperf.clock import ClockLoop
from compass.engines.atom.mlperf.records import Records
from compass.engines.atom.mlperf.traffic import SimIssuer

#: The session id, fixed so a run's records repeat.
SESSION_ID = "compass-mlperf"
logger = logging.getLogger(__name__)


def load(path):
    """The client's agentic dataset at `path`, loaded as its CLI loads one."""
    from inference_endpoint.dataset_manager.agentic_inference_dataset import (
        AgenticInferenceDataset,
    )
    from inference_endpoint.dataset_manager.dataset import Dataset

    dataset = Dataset.load_from_file(
        Path(path), transforms=[], dataset_id=AgenticInferenceDataset.DATASET_ID
    )
    dataset.load()
    return dataset


def turn_index(dataset) -> dict[tuple[str, int], int]:
    """(source conversation, dataset turn) -> the turn's index among the
    conversation's client turns, from 0."""
    turns: dict[str, list[int]] = {}
    for s in dataset.conversation_metadata.samples:
        turns.setdefault(s.conversation_id, []).append(s.turn)
    return {
        (cid, turn): k for cid, ts in turns.items() for k, turn in enumerate(sorted(ts))
    }


@dataclass
class Point:
    concurrency: int
    trajectories: int
    stop_issuing: bool = False
    max_issue_s: float | None = None
    sigint: bool = False
    seed: int | None = 42
    salt: bool = True
    tool_delay: bool = True
    session_header: str = "X-Session-ID"


@dataclass
class Result:
    issuer: SimIssuer
    records: Records
    #: Simulated seconds: the session's start and end.
    t0: float
    end: float
    #: Why tracking stopped: the first user to find no trajectory left, the
    #: issue cap (tracking then ran to the phase's end), or the phase's end.
    stop_reason: str = ""


def run(transport, dataset, point: Point, body, events_path) -> Result:
    """Run `point` against `transport` (`traffic.LpTransport` or a server
    model), each request's body from `body(request, data)`, the records to
    `events_path`; returns once the session has ended. The transport's
    requests still in flight are its own to drain."""
    from inference_endpoint.config.runtime_settings import RuntimeSettings
    from inference_endpoint.config.schema import (
        AgenticInferenceConfig,
        LoadPattern,
        LoadPatternType,
    )
    from inference_endpoint.core.types import PhaseType
    from inference_endpoint.load_generator.agentic_inference_strategy import (
        AgenticInferenceStrategy,
    )
    from inference_endpoint.load_generator.conversation_manager import (
        ConversationManager,
    )
    from inference_endpoint.load_generator.session import BenchmarkSession, PhaseConfig

    headers = (point.session_header,)
    config = AgenticInferenceConfig(
        enable_salt=point.salt,
        inject_tool_delay=point.tool_delay,
        num_trajectories_to_issue=point.trajectories,
        stop_issuing_on_first_user_complete=point.stop_issuing,
        routing_headers=headers,
    )
    settings = RuntimeSettings(
        metric_target=None,
        reported_metrics=[],
        max_issue_duration_ms=(
            None if point.max_issue_s is None else round(point.max_issue_s * 1000)
        ),
        n_samples_from_dataset=dataset.num_samples(),
        n_samples_to_issue=None,
        min_sample_count=1,
        rng_sched=random.Random(42),
        rng_sample_index=random.Random(point.seed),
        load_pattern=LoadPattern(
            type=LoadPatternType.AGENTIC_INFERENCE,
            target_concurrency=point.concurrency,
        ),
    )
    strategy = AgenticInferenceStrategy(
        conversation_manager=ConversationManager(),
        dataset_metadata=dataset.conversation_metadata,
        agentic_inference_config=config,
        target_concurrency=point.concurrency,
        rng_sample_index=None if point.seed is None else settings.rng_sample_index,
    )
    loop = ClockLoop(transport)
    issuer = SimIssuer(transport, body, turn_index(dataset), point.session_header)
    issuer.bind(loop)
    session: BenchmarkSession | None = None

    def window_whole() -> None:
        # The 455 SIGINT stops a client still issuing; one whose strategy has
        # stopped issuing ends its phase by itself.
        if not strategy._stopping:
            session.stop()

    records = Records(loop, events_path, window_whole if point.sigint else None)
    # As execute.py's _wire_on_sample_complete, with no response collector.
    strategy._session_on_sample_complete = strategy.on_sample_complete
    strategy._session_publisher = records
    session = BenchmarkSession(
        issuer,
        records,
        loop,
        on_sample_complete=strategy.on_sample_complete,
        session_id=SESSION_ID,
    )
    phase = PhaseConfig(
        "performance",
        settings,
        dataset,
        PhaseType.PERFORMANCE,
        strategy=strategy,
        routing_headers=headers,
    )
    upstream.SimTime.clock = loop
    transport.progress = lambda: (
        f"{len(issuer.requests)} turns issued, tracking "
        + ("on" if records.stop_at is None else f"stopped at {records.stop_at:.1f} s")
    )
    t0 = transport.now
    try:
        loop.run_until_complete(session.run([phase]))
    finally:
        loop.arrival = None
        records.close()
        loop.close()
    # Why tracking stopped, read off the strategy's own flags.
    if strategy._performance_tracking_stopped:
        reason = "first user complete"
    elif strategy._stopping:
        reason = "issue cap"
    else:
        reason = "phase end"
    return Result(issuer, records, t0, transport.now, reason)
