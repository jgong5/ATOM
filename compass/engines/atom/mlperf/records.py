# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The client's event records, and its metrics computed from them by its own code.

`Records` is the client's ``EventPublisher`` (``load_generator/session.py``):
it takes every record the session and the strategy publish, in order, and
writes it with the client's own ``JSONLWriter`` to ``client/events.jsonl``,
the client's event-log format. Every record must carry the clock's stamp; a
sent turn's prompt (its ``ISSUED`` record's ``PromptData``) is left out, as
the server counts the prompt's tokens. It also follows the window as the 455
line's ``window_watch.py`` follows the client's event log: once performance
tracking has stopped and every turn issued while it was on has completed, it
calls `on_window` once.

`aggregate` runs the client's ``MetricsAggregatorService`` over those records,
in this process: its ``__init__`` and ``process`` unchanged, its subscriber
base given no socket (`_InProcess`), its ``MetricsPublisher`` replaced by one
that keeps the final snapshot (`_FinalSnapshot`), and its token counter by
`MarkCounter`, which counts a simulated output's tokens as the server
reported them (`traffic.MARK`). ISL is not collected (the client's
``--no-metrics-isl``): the prompt's tokens are the server's, in Compass's
turn records. `report` builds the client's ``Report`` from the snapshot, as
its CLI does for an agentic run (the native window, not the legacy LoadGen
one), and its full-run OSL with ``compute_full_run_osl``.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from statistics import fmean

from compass.engines.atom.mlperf.traffic import MARK
from compass.engines.atom.mlperf.upstream import sim_ns

PERCENTILES = (50, 90, 95, 99)


class Records:
    """The client's ``EventPublisher`` on `loop`'s clock, writing to `path`."""

    def __init__(self, loop, path, on_window=None) -> None:
        from inference_endpoint.async_utils.services.event_logger.file_writer import (
            JSONLWriter,
        )
        from inference_endpoint.core.record import (
            ErrorEventType,
            SampleEventType,
            SessionEventType,
        )

        self.loop, self.on_window = loop, on_window
        self.writer = JSONLWriter(Path(path))
        self._issued = SampleEventType.ISSUED
        self._complete = SampleEventType.COMPLETE
        self._start = SessionEventType.START_PERFORMANCE_TRACKING
        self._stop = SessionEventType.STOP_PERFORMANCE_TRACKING
        self._error = ErrorEventType
        self.tracking = False
        #: When tracking started and stopped, in seconds.
        self.start_at: float | None = None
        self.stop_at: float | None = None
        #: Query id -> whether it was issued while tracking was on.
        self.tracked: dict[str, bool] = {}
        self.errors: dict[str, str] = {}
        self.open = 0  # window turns not completed
        self.window_whole = False

    def publish(self, record) -> None:
        import msgspec

        now = self.loop.reading()
        if record.timestamp_ns != sim_ns(now):
            raise RuntimeError(
                f"{record.event_type} stamped {record.timestamp_ns} ns, not at the "
                f"clock's {now} s: a real clock read reached the client's records"
            )
        ev = record.event_type
        if ev is self._issued:
            self.tracked[record.sample_uuid] = self.tracking
            self.open += self.tracking
            record = msgspec.structs.replace(record, data=None)
        elif ev is self._complete:
            if self.tracked.get(record.sample_uuid):
                self.open -= 1
        elif ev is self._start:
            self.tracking, self.start_at = True, now
        elif ev is self._stop:
            self.tracking, self.stop_at = False, now
        elif isinstance(ev, self._error):
            self.errors[record.sample_uuid] = str(record.data)
        self.writer.write(record)
        if (
            self.on_window is not None
            and not self.window_whole
            and self.stop_at is not None
            and self.open == 0
        ):
            self.window_whole = True
            self.loop.call_soon(self.on_window)

    def flush(self) -> None:
        self.writer.flush()

    def close(self) -> None:
        self.writer.close()


class MarkCounter:
    """The aggregator's token counter (``token_metrics.TokenCounter``): a
    simulated output's tokens, one `traffic.MARK` each."""

    @staticmethod
    def count(item) -> int:
        from inference_endpoint.async_utils.services.metrics_aggregator.tokenization import (
            TextInput,
            TokenIdsInput,
        )

        if isinstance(item, TokenIdsInput):
            return len(item.token_ids)
        if isinstance(item, TextInput) and not item.text.strip(MARK):
            return len(item.text)
        raise ValueError(f"not a simulated output: {type(item).__name__}")

    async def count_batch_async(self, inputs, loop, /, *, live=False):
        out = []
        for item in inputs:
            try:
                out.append(self.count(item))
            except ValueError as e:
                out.append(e)
        return out


def read_records(path) -> list:
    import msgspec
    from inference_endpoint.core.record import EventRecord, EventType

    decoder = msgspec.json.Decoder(type=EventRecord, dec_hook=EventType.decode_hook)
    with open(path, "rb") as f:
        return [decoder.decode(line) for line in f if line.strip()]


def _aggregator():
    from inference_endpoint.async_utils.services.metrics_aggregator.aggregator import (
        MetricsAggregatorService,
    )
    from inference_endpoint.async_utils.transport.protocol import MessageSubscriber
    from inference_endpoint.async_utils.transport.zmq.pubsub import (
        ZmqMessageSubscriber,
    )

    class _InProcess(ZmqMessageSubscriber):
        """The aggregator's subscriber base with no socket: it is handed the
        event log's records, and reads none."""

        def __init__(self, codec, loop) -> None:
            MessageSubscriber.__init__(self, codec, "", loop)

        def receive(self):
            raise StopIteration

        def close(self) -> None:
            self.is_closed = True

    class Aggregator(MetricsAggregatorService, _InProcess):
        """The client's aggregator; its ``super().__init__`` reaches `_InProcess`."""

    return Aggregator


class _FinalSnapshot:
    """The aggregator's ``MetricsPublisher`` with no socket and no file: it
    keeps the final snapshot as the client's ``snapshot_to_dict`` gives it."""

    def __init__(self) -> None:
        self.snapshot: dict | None = None

    def start(self, registry, interval_s, get_runtime_state=None) -> None:
        """No live ticks: the records are processed after the run."""

    async def publish_final(
        self, registry, *, n_pending_tasks, interrupted=False, steady_state=None
    ) -> None:
        from inference_endpoint.async_utils.services.metrics_aggregator.snapshot import (
            SessionState,
            snapshot_to_dict,
        )

        if self.snapshot is None:
            state = SessionState.INTERRUPTED if interrupted else SessionState.COMPLETE
            self.snapshot = snapshot_to_dict(
                registry.build_snapshot(
                    state=state,
                    n_pending_tasks=n_pending_tasks,
                    steady_state=steady_state,
                )
            )

    async def aclose(self) -> None:
        pass

    def close(self) -> None:
        pass


def aggregate(records) -> dict:
    """The client's final metrics snapshot over `records`, in order."""
    from inference_endpoint.async_utils.services.metrics_aggregator.registry import (
        MetricsRegistry,
    )
    from inference_endpoint.metrics.early_stopping import EarlyStoppingSpec

    async def run() -> dict:
        final = _FinalSnapshot()
        aggregator = _aggregator()(
            asyncio.get_running_loop(),
            registry=MetricsRegistry(early_stopping=EarlyStoppingSpec()),
            publisher=final,
            publish_interval_s=0.25,
            sig_figs=3,
            n_histogram_buckets=30,
            tokenizer=MarkCounter(),
            live_flush_interval_s=None,
            streaming=True,
            shutdown_event=asyncio.Event(),
            drain_timeout_s=None,
            enable_isl=False,
            steady_state_profile=None,
        )
        await aggregator.process(records)
        if final.snapshot is None:
            raise RuntimeError("the client's records hold no ENDED event")
        return final.snapshot

    return asyncio.run(run())


def report(snapshot: dict, events_path, run_config: dict | None = None) -> dict:
    """The client's ``Report`` of `snapshot` as its ``result_summary.json``
    holds it, with the full-run OSL of the records at `events_path`."""
    from inference_endpoint.metrics.report import Report

    from compass.engines.atom.mlperf import upstream

    summary = Report.from_snapshot(
        snapshot, run_config=run_config, use_legacy_loadgen_qps_metrics=False
    )
    out = json.loads(summary.to_json())
    out[
        "output_sequence_lengths_full_run"
    ] = upstream.full_run_osl().compute_full_run_osl(
        Path(events_path), MarkCounter.count
    )
    return out


class _Frozen:
    """The client's clock after a run: the run's last turn's end."""

    def __init__(self, at: float) -> None:
        self.at = at

    def reading(self) -> float:
        return self.at


def recompute(out, gpus: int | None = None) -> dict:
    """OUT's ``artifacts/mlperf.json`` again from its records, its metrics per
    GPU over `gpus` when given; needs the client installed (`upstream.install`)."""
    from compass.engines.atom.mlperf import export, upstream

    out = Path(out)
    result = json.loads((out / export.REPORT).read_text())
    requests = export.read_turns(out / export.TURNS)
    upstream.SimTime.clock = _Frozen(max((r.end or 0.0) for r in requests))
    events = out / export.EVENTS
    snapshot = aggregate(read_records(events))
    summary = report(snapshot, events, run_config=result.get("arguments"))
    result["metrics"] = metrics(snapshot, summary, requests, gpus)
    (out / export.REPORT).write_text(json.dumps(result, indent=1))
    return result


def lower(values, p: float) -> float | None:
    """numpy's ``percentile(values, p, method="lower")``; None of none."""
    v = sorted(values)
    if not v:
        return None
    return v[math.floor(p / 100 * (len(v) - 1) + 1e-9)]


def _dist(values) -> dict:
    vals = [v for v in values if v is not None]
    out = {"n": len(vals), "mean": fmean(vals) if vals else None}
    out |= {f"p{p}": lower(vals, p) for p in PERCENTILES}
    return out


def _series(snapshot: dict, name: str, scale: float) -> dict:
    stat = next((s for s in snapshot.get("metrics", ()) if s.get("name") == name), None)
    count = (stat or {}).get("count", 0)
    out = {"n": count, "mean": stat["total"] / count * scale if count else None}
    perc = (stat or {}).get("percentiles", {})
    out |= {
        f"p{p}": perc[str(float(p))] * scale if str(float(p)) in perc else None
        for p in PERCENTILES
    }
    return out


def metrics(snapshot: dict, summary: dict, requests, gpus: int | None = None) -> dict:
    """The point's metrics as ``artifacts/mlperf.json`` states them: the
    client's (`summary`, `snapshot`) in seconds and tokens, the server's ISL
    from Compass's turn records, ``tps_per_user`` by the rules' formula (1000
    over the p90 TPOT in ms; the client reports the percentiles), and per GPU
    over `gpus` when given."""
    window = [r for r in requests if r.tracked and r.sent]
    ok = [r for r in window if r.end is not None and r.error is None]
    tpot = _series(snapshot, "tpot_ns", 1e-9)
    duration = summary.get("duration_ns")
    tps = summary.get("tps")
    full = summary.get("output_sequence_lengths_full_run") or {}
    out = {
        "window_turns_issued": summary["n_samples_issued"],
        "window_turns_ended": summary["n_samples_completed"],
        "window_turns_failed": summary["n_samples_failed"],
        "window_turns_unended": summary["n_samples_dropped"],
        "turns_issued": sum(1 for r in requests if r.sent),
        "duration_s": None if duration is None else duration / 1e9,
        "output_tokens": (summary.get("output_sequence_lengths") or {}).get("total", 0),
        "input_tokens": sum(r.isl or 0 for r in ok),
        "system_tps": tps,
        "qps": summary.get("qps"),
        "e2e_avg_interactivity": summary.get("e2e_avg_interactivity"),
        "tps_per_user": 1 / tpot["p90"] if tpot["p90"] else None,
        "ttft_s": _series(snapshot, "ttft_ns", 1e-9),
        "tpot_s": tpot,
        "isl": _dist(r.isl for r in ok),
        "osl": _series(snapshot, "osl", 1),
        "osl_full_run_mean": (full.get("output_sequence_lengths") or {}).get("avg"),
        "state": summary.get("state"),
        "complete": summary.get("complete"),
    }
    if gpus:
        out["gpus"] = gpus
        out["output_tok_s_per_gpu"] = tps / gpus if tps is not None else None
    return out
