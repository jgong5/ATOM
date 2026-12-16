# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``python -m compass.engines.atom.mlperf``: run, report, check, synthesize or pin.

    run OUT DATASET --concurrency C [--method s8|f] [--trajectories N] [--server DIR] [--after DIR...]
        [--stop-issuing-on-first-user-complete]
        [--no-sigint] [--max-issue-s S] [--seed N|none] [--no-salt] [--no-tool-delay]
        [--preset NAME] [--model PATH] [--osl SPEC] [--tokenizer PATH|none]
        [--session-header NAME]
    report OUT [--gpus N]
    stats DATASET [--tokenizer PATH]
    synth PATH [--conversations N] [--seed N] [--system-chars N] [--tool-chars N]
        [--reply-chars N] [--user-chars N] [--workflow-turns LO-HI] [--coding-turns LO-HI]
    pin

``run`` is one client run against the simulated server ``OUT/server.json``
names: the pinned client's own session on the traffic LP (`client.run`), the
client's defaults but the trajectory budget (613 unless given) and, by
default, the 455 line's stop once every window turn has ended
(``--no-sigint`` drains every started trajectory instead). ``--method`` sets a
455 method's settings (`METHODS`), the trajectory budget its table states for
the concurrency among them; a flag given wins. ``--server DIR`` reads the
server from DIR, for a point after the first on one server, and ``--after``
names the points before it in the export. It writes OUT's
``client/events.jsonl``, ``client/mlperf_turns.jsonl``,
``artifacts/profile_export.jsonl``, ``artifacts/client_run.json``,
``artifacts/workload.json``, the client's ``artifacts/final_snapshot.json``
and ``artifacts/result_summary.json``, and the point's metrics,
``artifacts/mlperf.json``. ``--osl`` takes `dataset.OslPolicy.parse`'s specs;
the default is ``recorded`` scaled to the preset's gate mean, the model's
per-turn OSL in the client's accuracy table. ``report`` computes the metrics
again from the records, per GPU with ``--gpus``. ``pin`` prints the
installed client's digest, `upstream.RECORD_SHA256` at a new pin, once each
file of its package is as its ``RECORD`` lists it (`upstream.record_sha256`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

from compass.engines.atom.mlperf import (
    METHODS,
    OFFICIAL_SHA256,
    OFFICIAL_TRAJECTORIES,
    PRESETS,
    export,
    synth,
    upstream,
)
from compass.engines.atom.mlperf import dataset as ds_mod


def _counter(tokenizer: str | None):
    """A token counter from `tokenizer` (a model directory: its
    ``tokenizer.json`` where transformers cannot load it), or None for
    4 characters a token."""
    if not tokenizer or tokenizer == "none":
        return None
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)
        return lambda text: (
            len(tok.encode(text, add_special_tokens=False)) if text else 0
        )
    except (OSError, ValueError, KeyError, ImportError):
        from tokenizers import Tokenizer

        fast = Tokenizer.from_file(str(Path(tokenizer) / "tokenizer.json"))
        return lambda text: (
            len(fast.encode(text, add_special_tokens=False).ids) if text else 0
        )


def _seed(value: str) -> int | None:
    return None if value == "none" else int(value)


def settings(
    method: str | None,
    concurrency: int,
    trajectories: int | None = None,
    stop_issuing: bool = False,
    max_issue_s: float | None = None,
    no_sigint: bool = False,
    preset: str | None = None,
    osl: str | None = None,
) -> dict:
    """A point's settings: those given, else `method`'s (`METHODS`), else the
    client's defaults (one pass, the stop flag false, no cap) with the 455
    stop. A method refuses a concurrency whose budget it does not state."""
    m = METHODS[method] if method else {}
    if trajectories is None and method:
        budgets = m["budgets"]
        if concurrency not in budgets:
            raise ValueError(
                f"method {method} states no trajectory budget at c{concurrency} "
                f"(it states c{sorted(budgets)}); give --trajectories"
            )
        trajectories = budgets[concurrency]
    return {
        "trajectories": trajectories or OFFICIAL_TRAJECTORIES,
        "stop_issuing": stop_issuing or m.get("stop_issuing", False),
        "max_issue_s": max_issue_s if max_issue_s is not None else m.get("max_issue_s"),
        "sigint": not no_sigint and m.get("sigint", True),
        "preset": preset or m.get("preset"),
        "osl": osl or m.get("osl"),
    }


def _client():
    """The pinned client, its ``time`` on the simulated clock."""
    upstream.site_path()
    upstream.install()
    from compass.engines.atom.mlperf import client

    return client


def finish(out, events, requests, records, reason, arguments, sampling, after, gpus):
    """Write OUT's turns, artifacts and metrics from a finished point."""
    from compass.engines.atom.mlperf import records as rec_mod

    for r in requests:
        r.tracked = records.tracked.get(r.query_id, False)
        r.error = records.errors.get(r.query_id)
    export.write_turns(requests, out / export.TURNS)
    export.write_artifacts(out, requests, arguments, sampling, after)
    snapshot = rec_mod.aggregate(rec_mod.read_records(events))
    summary = rec_mod.report(snapshot, events, run_config=arguments)
    (out / export.SNAPSHOT).write_text(json.dumps(snapshot, indent=1))
    (out / export.SUMMARY).write_text(json.dumps(summary, indent=1))
    result = {
        "arguments": arguments,
        "t0_s": records.start_at,
        "stop_performance_tracking_s": records.stop_at,
        "stop_reason": reason,
        "metrics": rec_mod.metrics(snapshot, summary, requests, gpus),
    }
    (out / export.REPORT).write_text(json.dumps(result, indent=1))
    return result


def run(a) -> int:
    out = Path(a.out)
    server = json.loads((Path(a.server or a.out) / "server.json").read_text())
    if not server.get("run_file"):
        print(
            f"mlperf: the server is real; run {upstream.REFERENCE} against it",
            file=sys.stderr,
        )
        return 2
    url = urlsplit(server["url"])
    if url.hostname != "127.0.0.1":
        raise ValueError(
            f"the client sends to 127.0.0.1, and the server is at {url.hostname}"
        )
    run_spec = json.loads(Path(server["run_file"]).read_text())
    s = settings(
        a.method,
        a.concurrency,
        a.trajectories,
        a.stop_issuing_on_first_user_complete,
        a.max_issue_s,
        a.no_sigint,
        a.preset,
        a.osl,
    )
    client = _client()
    data = client.load(a.dataset)
    sha = ds_mod.sha256(a.dataset)
    budget = s["trajectories"]
    official = sha == OFFICIAL_SHA256
    if official and budget % OFFICIAL_TRAJECTORIES:
        print(
            f"mlperf: {budget} trajectories is no multiple of {OFFICIAL_TRAJECTORIES}",
            file=sys.stderr,
        )
    preset = (
        PRESETS[s["preset"]]
        if s["preset"]
        else {"sampling": {}, "osl_mean": None, "max_new_tokens": 8192}
    )
    model = a.model or os.environ.get("MODEL")
    if not model:
        raise ValueError("no --model, and MODEL is not set")
    spec = s["osl"] or (
        f"recorded:{preset['osl_mean']}" if preset["osl_mean"] else "recorded"
    )
    osl = ds_mod.OslPolicy.parse(spec, preset["max_new_tokens"])
    tokenizer = a.tokenizer if a.tokenizer is not None else model
    osl.prepare(ds_mod.replies(data._conv_groups), _counter(tokenizer))
    from compass.engines.atom.mlperf.traffic import LpTransport, request_body

    (out / "client").mkdir(parents=True)
    print(
        f"mlperf: {upstream.REFERENCE}, c{a.concurrency}, {budget} trajectories, stop "
        f"flag {s['stop_issuing']}, issue cap {s['max_issue_s']}, 455 stop {s['sigint']}, "
        f"preset {s['preset']}, OSL {spec} (mean over the dataset {osl.mean_osl():.1f})",
        file=sys.stderr,
        flush=True,
    )
    sampling = dict(preset["sampling"])
    point = client.Point(
        a.concurrency,
        budget,
        stop_issuing=s["stop_issuing"],
        max_issue_s=s["max_issue_s"],
        sigint=s["sigint"],
        seed=_seed(a.seed),
        salt=a.salt,
        tool_delay=a.tool_delay,
        session_header=a.session_header,
    )
    transport = LpTransport(run_spec, url.port)
    transport.start()
    events = out / export.EVENTS
    result = client.run(
        transport, data, point, request_body(osl, model, sampling), events
    )
    transport.drain()
    arguments = {
        "phases.profiling.concurrency": a.concurrency,
        "mlperf.reference": upstream.REFERENCE,
        "mlperf.method": a.method,
        "mlperf.trajectories": budget,
        "mlperf.stop_issuing_on_first_user_complete": s["stop_issuing"],
        "mlperf.sigint_at_window_end": s["sigint"],
        "mlperf.max_issue_s": s["max_issue_s"],
        "mlperf.seed": _seed(a.seed),
        "mlperf.enable_salt": a.salt,
        "mlperf.inject_tool_delay": a.tool_delay,
        "mlperf.preset": s["preset"],
        "mlperf.osl": spec,
        "mlperf.tokenizer": tokenizer,
        "mlperf.session_header": a.session_header,
        "mlperf.dataset_sha256": sha,
        "mlperf.official_dataset": official,
    }
    after = [os.path.relpath(Path(d).resolve(), out.resolve()) for d in a.after or ()]
    workload = {
        "dataset_sha256": sha,
        "dataset": str(Path(a.dataset).resolve()),
        "mlperf": arguments,
    }
    (out / "artifacts").mkdir(exist_ok=True)
    (out / "artifacts" / "workload.json").write_text(json.dumps(workload))
    from compass.engines.atom.mlperf.records import _Frozen

    upstream.SimTime.clock = _Frozen(result.end)
    done = finish(
        out,
        events,
        result.issuer.requests,
        result.records,
        result.stop_reason,
        arguments,
        {**sampling, "ignore_eos": True},
        after,
        None,
    )
    print(json.dumps(done["metrics"], indent=1))
    return 0


def report(a) -> int:
    _client()
    from compass.engines.atom.mlperf import records as rec_mod

    result = rec_mod.recompute(a.out, a.gpus)
    print(json.dumps(result["metrics"], indent=1))
    return 0


def stats(a) -> int:
    from compass.engines.atom.mlperf.records import lower

    data = _client().load(a.dataset)
    convs = ds_mod.replies(data._conv_groups)
    meta = data.conversation_metadata
    turns = sorted(len(t) for _, t in convs)
    delays = sorted(meta.delay_seconds_by_key.values())
    osl = ds_mod.OslPolicy()
    osl.prepare(convs, _counter(a.tokenizer))
    replies = [osl.osl(c, 1, t) for c, ts in convs for t, _ in ts]
    out = {
        "sha256": ds_mod.sha256(a.dataset),
        "official": ds_mod.sha256(a.dataset) == OFFICIAL_SHA256,
        "conversations": len(convs),
        "client_turns": len(meta.samples),
        "turns_per_conversation": {
            "min": turns[0],
            "p50": lower(turns, 50),
            "mean": sum(turns) / len(turns),
            "max": turns[-1],
        },
        "delays_s": {
            "n": len(delays),
            "p50": lower(delays, 50),
            "p90": lower(delays, 90),
            "max": delays[-1] if delays else None,
        },
        "recorded_reply_tokens": {
            "mean": sum(replies) / len(replies),
            "p50": lower(replies, 50),
            "p90": lower(replies, 90),
            "max": max(replies),
        },
        "end_on_client_turn": sum(1 for _, ts in convs if ts[-1][1] is None),
    }
    print(json.dumps(out, indent=1))
    return 0


def synthesize(a) -> int:
    span = lambda s: tuple(int(x) for x in s.split("-"))
    counts = synth.synthesize(
        a.path,
        a.conversations,
        seed=a.seed,
        system_chars=a.system_chars,
        tool_chars=a.tool_chars,
        reply_chars=a.reply_chars,
        user_chars=a.user_chars,
        workflow_turns=span(a.workflow_turns),
        coding_turns=span(a.coding_turns),
    )
    print(json.dumps(counts | {"sha256": ds_mod.sha256(a.path)}))
    return 0


def pin(a) -> int:
    upstream.site_path()
    print(upstream.record_sha256())
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m compass.engines.atom.mlperf",
        description=__doc__.split("\n\n")[0],
    )
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("dataset")
    r.add_argument("--concurrency", type=int, required=True)
    r.add_argument("--method", choices=sorted(METHODS))
    r.add_argument("--trajectories", type=int)
    r.add_argument(
        "--server",
        help="the directory whose server.json names the server (default OUT)",
    )
    r.add_argument(
        "--after",
        nargs="*",
        default=[],
        help="earlier client runs against the same server",
    )
    r.add_argument("--stop-issuing-on-first-user-complete", action="store_true")
    r.add_argument("--no-sigint", action="store_true")
    r.add_argument("--max-issue-s", type=float)
    r.add_argument("--seed", default="42")
    r.add_argument("--no-salt", dest="salt", action="store_false")
    r.add_argument("--no-tool-delay", dest="tool_delay", action="store_false")
    r.add_argument("--preset", choices=sorted(PRESETS))
    r.add_argument("--model")
    r.add_argument("--osl")
    r.add_argument("--tokenizer")
    r.add_argument("--session-header", default="X-Session-ID")
    r.set_defaults(fn=run)
    q = sub.add_parser("report")
    q.add_argument("out")
    q.add_argument("--gpus", type=int)
    q.set_defaults(fn=report)
    s = sub.add_parser("stats")
    s.add_argument("dataset")
    s.add_argument("--tokenizer")
    s.set_defaults(fn=stats)
    y = sub.add_parser("synth")
    y.add_argument("path")
    y.add_argument("--conversations", type=int, default=613)
    y.add_argument("--seed", type=int, default=0)
    y.add_argument("--system-chars", type=int, default=20_000)
    y.add_argument("--tool-chars", type=int, default=1_500)
    y.add_argument("--reply-chars", type=int, default=2_000)
    y.add_argument("--user-chars", type=int, default=600)
    y.add_argument("--workflow-turns", default="4-14")
    y.add_argument("--coding-turns", default="8-40")
    y.set_defaults(fn=synthesize)
    n = sub.add_parser("pin")
    n.set_defaults(fn=pin)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
