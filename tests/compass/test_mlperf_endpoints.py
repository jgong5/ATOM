# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`client.sh --mlperf-endpoints` (compass/engines/atom/mlperf): the MLPerf
Endpoints v1.0 agentic client's own code, mlcommons/endpoints 4b385eb, on the
simulated clock, on CPU alone (wuhuikx/LLM-Booster#953 item 2).

Compass's parts are checked here on their own: the event loop on the clock,
the timers it knows, the pin, the output lengths, the export and the
channels. The tests marked `in_site` run the client itself; the pinned client
needs msgspec 0.20.0, which the image ships at another version, so each runs
in a python whose path starts with the client's site (``COMPASS_MLPERF_SITE``,
`upstream.site`), and is skipped where no site holds the client. The golden
test is a small synthetic dataset against a server model: its issue schedule
and metrics are the ones recorded, which the replaced port's equal on the
same dataset (jgong5/ATOM#4959, Evidence).
"""

import functools
import hashlib
import heapq
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from compass.core.runfile import SERVED_MODEL_NAME
from compass.engines.atom.mlperf import dataset as ds
from compass.engines.atom.mlperf import export, synth, upstream
from compass.engines.atom.mlperf.clock import DAEMON, ESSENTIAL, ClockLoop, timer_kind
from compass.engines.atom.mlperf.export import Request
from compass.engines.atom.mlperf.traffic import DONE, channels

IN_SITE = "COMPASS_MLPERF_IN_SITE"


def in_site(test):
    """Run `test` in a python whose path starts with the client's site."""

    @functools.wraps(test)
    def run(*args, **kwargs):
        if os.environ.get(IN_SITE) == "1":
            return test(*args, **kwargs)
        site = upstream.site()
        if not (Path(site) / upstream.PACKAGE).is_dir():
            pytest.skip(f"no MLPerf Endpoints client in {site} ({upstream.SITE_ENV})")
        root = Path(__file__).resolve().parents[2]
        env = {
            **os.environ,
            IN_SITE: "1",
            "PYTHONPATH": os.pathsep.join(
                [site, str(root), os.environ.get("PYTHONPATH", "")]
            ),
        }
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                f"{__file__}::{test.__name__}",
            ],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stdout[-6000:] + done.stderr[-3000:]

    return run


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _rows():
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    call = [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    ]
    return [
        {"_type": "dataset_metadata", "source": "test"},
        {
            "conversation_id": "a",
            "turn": 1,
            "role": "user",
            "content": "hi",
            "system": "SYS",
            "tools": tools,
            "delay_seconds": 0.5,
        },
        {
            "conversation_id": "a",
            "turn": 2,
            "role": "assistant",
            "reasoning_content": "r1",
            "tool_calls": call,
        },
        {
            "conversation_id": "a",
            "turn": 3,
            "role": "tool",
            "delay_seconds": 1.25,
            "tool_results": [
                {"tool_call_id": "c1", "content": "out1"},
                {"tool_call_id": "c1", "content": "out2"},
            ],
        },
        {"conversation_id": "a", "turn": 4, "role": "assistant", "content": "done"},
        {"conversation_id": "a", "turn": 5, "role": "user", "content": "more"},
        {
            "conversation_id": "b",
            "turn": 1,
            "role": "user",
            "content": "yo",
            "system": "SYS2",
        },
        {"conversation_id": "b", "turn": 2, "role": "assistant", "content": "ok"},
    ]


def _groups(path):
    """The client's grouped frame, as pandas gives it (`ds.replies` reads it)."""
    import pandas as pd

    frame = pd.read_json(path, lines=True)
    frame = frame[frame["_type"] != "dataset_metadata"] if "_type" in frame else frame
    return dict(list(frame.groupby("conversation_id", sort=False)))


# ---- the event loop on the clock ----


class Clock:
    """A transport with no server: its clock moves to each idle point's time."""

    def __init__(self) -> None:
        self.now, self.asked = 0.0, []

    def idle(self, t, t_daemon=math.inf):
        self.asked.append((t, t_daemon))
        self.now = min(t, t_daemon)


def _named(qualname, fn):
    """`fn` named as the client's agentic strategy's method `qualname`."""
    fn.__module__ = "inference_endpoint.load_generator.agentic_inference_strategy"
    fn.__qualname__ = f"AgenticInferenceStrategy.{qualname}"
    return fn


def test_timers_fire_at_clock_times_in_the_order_set_and_bounds_ask_as_daemons():
    clock = Clock()
    loop = ClockLoop(clock)
    fired = []
    done = loop.create_future()

    def delay(k):
        fired.append((k, loop.time()))
        if k == "d":
            done.set_result(None)

    def bound(k):
        fired.append((k, loop.time()))

    delay = _named("_issue_turn_now_safely", delay)
    bound = _named("_handle_timeout", bound)

    async def main():
        loop.call_later(2.0, delay, "b")
        loop.call_later(1.0, delay, "a")
        loop.call_later(2.0, delay, "c")  # the same time as b, set after it
        timeout = loop.call_later(50.0, bound, "x")
        loop.call_later(3.0, delay, "d")
        await done
        timeout.cancel()

    loop.run_until_complete(main())
    loop.close()
    assert fired == [("a", 1.0), ("b", 2.0), ("c", 2.0), ("d", 3.0)]
    # Each idle point asks for the next delay, the bound as a daemon deadline.
    assert clock.asked == [(1.0, 50.0), (2.0, 50.0), (3.0, 50.0)]


def test_an_unknown_timer_is_refused_and_the_client_s_are_classified():
    with pytest.raises(RuntimeError, match="does not know"):
        timer_kind(print)
    fn = lambda: None
    fn.__module__ = "inference_endpoint.load_generator.agentic_inference_strategy"
    fn.__qualname__ = "AgenticInferenceStrategy._issue_turn_now_safely"
    assert timer_kind(fn) == ESSENTIAL
    fn.__qualname__ = "AgenticInferenceStrategy._handle_timeout"
    assert timer_kind(fn) == DAEMON


# ---- the pin and the simulated time ----


def _package(site, files):
    """A package in `site` holding `files`, and the RECORD pip writes for it."""
    base = site / upstream.PACKAGE
    rows = [f"{upstream.DIST_INFO}/RECORD,,"]
    for name, text in files.items():
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).write_text(text)
        sha = hashlib.sha256(text.encode()).hexdigest()
        rows.append(f"{upstream.PACKAGE}/{name},sha256={sha},{len(text)}")
        cache = Path(name).parent / "__pycache__" / f"{Path(name).stem}.cpython-312.pyc"
        (base / cache).parent.mkdir(exist_ok=True)
        (base / cache).write_bytes(b"pyc")
        rows.append(f"{upstream.PACKAGE}/{cache.as_posix()},,")
    (site / upstream.DIST_INFO).mkdir()
    (site / upstream.DIST_INFO / "RECORD").write_text("\n".join(rows) + "\n")
    return base


def test_the_pin_names_each_file_off_the_record_and_refuses_an_unpinned_record(
    tmp_path,
):
    base = _package(tmp_path, {"__init__.py": "", "load_generator/strategy.py": "a"})
    with pytest.raises(RuntimeError, match="lists other files"):
        upstream.check(base)
    (base / "load_generator/strategy.py").write_text("b")
    (base / "load_generator/strategy.cpython-312-x86_64-linux-gnu.so").write_text("")
    with pytest.raises(
        RuntimeError,
        match="differ from its .*RECORD: inference_endpoint/load_generator/strategy.py;"
        " its RECORD does not list these files: inference_endpoint/load_generator/"
        "strategy.cpython-312-x86_64-linux-gnu.so$",
    ):
        upstream.check(base)


def test_the_pin_refuses_the_client_with_an_edited_strategy_or_schema(tmp_path):
    site = Path(upstream.site())
    if not (site / upstream.PACKAGE).is_dir():
        pytest.skip(f"no MLPerf Endpoints client in {site} ({upstream.SITE_ENV})")
    for path in (
        site / upstream.PACKAGE,
        *site.glob(f"{upstream.PACKAGE}-*.dist-info"),
    ):
        shutil.copytree(path, tmp_path / path.name)
    base = tmp_path / upstream.PACKAGE
    upstream.check(base)
    for name in ("load_generator/strategy.py", "config/schema.py"):
        source = (base / name).read_text()
        (base / name).write_text(source + "\n")
        with pytest.raises(RuntimeError, match=f"inference_endpoint/{name}$"):
            upstream.check(base)
        (base / name).write_text(source)
    upstream.check(base)


def test_the_client_reads_no_time_before_the_clock_is_bound():
    upstream.SimTime.clock = None
    with pytest.raises(RuntimeError, match="before the plugin bound its clock"):
        upstream.SimTime.monotonic_ns()
    upstream.SimTime.clock = SimpleNamespace(reading=lambda: 1.5)
    assert upstream.SimTime.monotonic_ns() == upstream.sim_ns(1.5)
    upstream.SimTime.clock = None


# ---- the output lengths ----


def test_recorded_output_lengths_scale_to_a_mean_and_cap_a_fraction(tmp_path):
    synth.synthesize(
        tmp_path / "s.jsonl",
        conversations=60,
        seed=1,
        system_chars=200,
        tool_chars=50,
        reply_chars=400,
        user_chars=20,
    )
    convs = ds.replies(_groups(tmp_path / "s.jsonl"))
    keys = [(c, t) for c, ts in convs for t, _ in ts]
    plain = ds.OslPolicy.parse("recorded")
    plain.prepare(convs)
    assert all(1 <= plain.osl(c, 1, t) <= 8192 for c, t in keys)
    scaled = ds.OslPolicy.parse("recorded:500")
    scaled.prepare(convs)
    mean = sum(scaled.osl(c, 1, t) for c, t in keys) / len(keys)
    assert mean == pytest.approx(500, abs=1)
    capped = ds.OslPolicy.parse("recorded:882:0.05")
    capped.prepare(convs)
    picks = [capped.osl(c, r, t) for c, t in keys for r in range(1, 9)]
    assert 0.02 < picks.count(8192) / len(picks) < 0.08
    assert sum(picks) / len(picks) == pytest.approx(882, rel=0.1)
    assert capped.mean_osl() == pytest.approx(882, abs=1)  # repeat 1, exactly
    clamped = ds.OslPolicy(256, mean=200.0)
    clamped.prepare(convs, count=lambda text: 4 * len(text))
    assert any(clamped.osl(c, 1, t) == 256 for c, t in keys)
    assert clamped.mean_osl() == pytest.approx(200, abs=1)
    with pytest.raises(ValueError, match="no scale gives"):
        ds.OslPolicy(256, mean=300.0).prepare(convs)
    assert ds.OslPolicy.parse("fixed:7").osl("x", 1, 1) == 7
    with pytest.raises(ValueError):
        ds.OslPolicy.parse("model")


def test_each_turn_keeps_the_recorded_reply_that_follows_it(tmp_path):
    (a, turns_a), (b, _) = ds.replies(_groups(_write(tmp_path / "d.jsonl", _rows())))
    assert (a, [t for t, _ in turns_a], b) == ("a", [1, 3, 5], "b")
    assert turns_a[0][1]["turn"] == 2 and turns_a[2][1] is None
    assert (
        ds.reply_text(turns_a[0][1])
        == 'r1[{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]'
    )


def test_a_method_states_each_point_s_budget_and_a_flag_given_wins():
    from compass.engines.atom.mlperf.__main__ import settings

    s8 = settings("s8", 16)
    assert (s8["trajectories"], s8["stop_issuing"], s8["max_issue_s"]) == (
        1226,
        True,
        600.0,
    )
    assert s8["preset"] == "deepseek-v4.1-flash" and s8["osl"] == "recorded:935:0.05"
    assert [settings("s8", c)["trajectories"] for c in (512, 1024, 2560)] == [
        2452,
        4904,
        12260,
    ]
    assert (
        settings("s8", 16, trajectories=613, max_issue_s=300.0)["trajectories"] == 613
    )
    assert settings("s8", 16, max_issue_s=300.0)["max_issue_s"] == 300.0
    f = settings("f", 1024)
    assert (f["trajectories"], f["stop_issuing"], f["sigint"]) == (3678, False, True)
    with pytest.raises(ValueError, match="no trajectory budget at c64"):
        settings("s8", 64)


# ---- the export and InferenceX's metrics from the same turns ----


def _req(i, issued, first, end, osl, tracked=True, error=None):
    return Request(
        i, f"l{i}", f"s{i}", 1, 0, 1, issued, tracked, first, end, error, 1000, osl
    )


def test_curves_reads_the_window_turns_from_the_export(tmp_path):
    from compass.tools.report import curves

    rs = [
        _req(0, 0.0, 0.5, 10.0, 101),
        _req(1, 1.0, 2.0, 21.0, 201),
        _req(2, 25.0, 25.1, 40.0, 50, tracked=False),
    ]
    for r in rs:
        r.response_id = f"chatcmpl-{r.id}"
    export.write_artifacts(
        tmp_path,
        rs,
        {"phases.profiling.concurrency": 2},
        {"temperature": 1.0},
        ["../0-c512"],
    )
    (tmp_path / "steps").mkdir()
    (tmp_path / "steps" / "dp0.engine.json").write_text(
        json.dumps({"tensor_parallel_size": 4})
    )
    got = curves.metrics(tmp_path)
    assert [
        r["metadata"]["benchmark_phase"]
        for r in curves.read_jsonl(tmp_path / export.RECORDS)
    ] == ["profiling", "profiling", "tail"]
    assert got["concurrency"] == 2
    assert got["throughput per GPU"] == pytest.approx((2000 + 302) / 21.0 / 4)
    run = json.loads((tmp_path / export.CLIENT_RUN).read_text())
    assert sorted(run["requests"]) == ["chatcmpl-0", "chatcmpl-1"]
    assert run["after"] == ["../0-c512"]
    export.write_turns(rs, tmp_path / "turns.jsonl")
    assert export.read_turns(tmp_path / "turns.jsonl") == rs


def test_the_channels_are_compass_harness_s():
    ch = lambda n: SimpleNamespace(name=n)
    table = SimpleNamespace(
        channels_from=lambda lp: [
            ch("traffic->router:cancel"),
            ch("traffic->router:http"),
        ],
        channels_into=lambda lp: [
            ch("frontend-D:bypass->traffic"),
            ch("router->traffic:final"),
        ],
    )
    assert channels(table) == (
        "traffic->router:http",
        (),
        "traffic->router:cancel",
        "router->traffic:final",
        ("frontend-D:bypass->traffic",),
    )


# ---- client.sh ----


@pytest.mark.parametrize(
    "args, refusal",
    [
        (
            ["--mlperf-endpoints", "/no/such.jsonl", "--concurrency", "4"],
            "--mlperf-endpoints takes the dataset",
        ),
        (["--mlperf-endpoints", "DATA"], "--concurrency is required"),
        (
            ["--mlperf-endpoints", "DATA", "--concurrency", "4", "--traces", "0-1"],
            "--mlperf-endpoints takes its",
        ),
        (
            ["--mlperf-endpoints", "DATA", "--concurrency", "4", "--duration", "60"],
            "--mlperf-endpoints takes its",
        ),
        (
            ["--agentx", "--concurrency", "4", "--trajectories", "613"],
            "--trajectories, --method, --points",
        ),
        (
            ["--agentx", "--concurrency", "4", "--points", "16:1226"],
            "--trajectories, --method, --points",
        ),
        (["--mlperf-endpoints", "DATA", "--points", "512"], "--points takes C:N"),
        (
            ["--mlperf-endpoints", "DATA", "--points", "512:2452,1024"],
            "--points takes C:N",
        ),
        (
            [
                "--mlperf-endpoints",
                "DATA",
                "--points",
                "512:2452",
                "--concurrency",
                "4",
            ],
            "--points states each point",
        ),
        (
            [
                "--mlperf-endpoints",
                "DATA",
                "--points",
                "16:1226",
                "--trajectories",
                "3",
            ],
            "--points states each point",
        ),
        (
            ["--mlperf-endpoints", "DATA", "--concurrency", "4", "--method", "s9"],
            "--method takes s8 or f",
        ),
        (
            [
                "--mlperf-endpoints",
                "DATA",
                "--concurrency",
                "4",
                "--max-issue-s",
                "1.5",
            ],
            "--max-issue-s takes",
        ),
    ],
)
def test_client_sh_refuses_bad_mlperf_arguments_before_anything_runs(
    tmp_path, args, refusal
):
    from test_client_sh import SIM, _client, _setup

    out, env = _setup(tmp_path, SIM)
    data = _write(tmp_path / "d.jsonl", _rows())
    done = _client(out, *(str(data) if a == "DATA" else a for a in args), env=env)
    assert done.returncode == 2, done.stdout + done.stderr
    assert done.stderr.startswith(f"client: {refusal}")
    assert not (out / "client").exists()


def test_client_sh_sends_a_real_server_to_the_reference_client(tmp_path):
    from test_client_sh import REAL, _client, _setup

    out, env = _setup(tmp_path, REAL)
    data = _write(tmp_path / "d.jsonl", _rows())
    done = _client(out, "--mlperf-endpoints", data, "--concurrency", "4", env=env)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "drives a simulated server" in done.stderr and not (out / "client").exists()


def test_client_sh_refuses_a_site_holding_no_client(tmp_path):
    from test_client_sh import SIM, _client, _setup

    out, env = _setup(tmp_path, SIM)
    data = _write(tmp_path / "d.jsonl", _rows())
    env = {**env, upstream.SITE_ENV: str(tmp_path / "nosite")}
    done = _client(out, "--mlperf-endpoints", data, "--concurrency", "4", env=env)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "no MLPerf Endpoints client in" in done.stderr


#: python3 for client.sh whose MLPerf client and its check only write their
#: arguments to $SEEN, a line each; any other call runs this Python.
PYTHON3 = f"""#!/bin/sh
case "$1 $2" in
"-m compass.engines.atom.mlperf") printf '%s\\n' "$@" > "$SEEN"; exit ;;
"-m compass.tools.validate.mlperf") exit ;;
esac
exec {sys.executable} "$@"
"""


@pytest.mark.parametrize(
    "run, sent",
    [({SERVED_MODEL_NAME: "/models/dsv41"}, "/models/dsv41"), ({}, "/m")],
    ids=["named", "unnamed"],
)
def test_client_sh_hands_the_client_the_served_name_and_model_as_its_tokenizer(
    tmp_path, run, sent
):
    """The MLPerf client names the model as aiperf does: the run file's served
    name where it states one, else MODEL, its tokenizer MODEL's directory."""
    from test_client_sh import SIM, _client, _setup

    out, env = _setup(tmp_path, SIM, run=run)
    (tmp_path / "bin/python3").write_text(PYTHON3)
    (tmp_path / "bin/python3").chmod(0o755)
    (tmp_path / "site" / upstream.PACKAGE).mkdir(parents=True)
    data = _write(tmp_path / "d.jsonl", _rows())
    env = {**env, upstream.SITE_ENV: str(tmp_path / "site")}
    done = _client(out, "--mlperf-endpoints", data, "--concurrency", "4", env=env)
    assert done.returncode == 0, done.stdout + done.stderr

    argv = (tmp_path / "seen.json").read_text().splitlines()
    assert argv[argv.index("--model") + 1] == sent
    assert argv[argv.index("--tokenizer") + 1] == env["MODEL"] == "/m"


# ---- the client's own code, on the clock (in the client's site) ----


class Server:
    """A server model on its own clock, the transport `client.run` takes: a
    request's first token comes `ttft(body)` after its send, each further
    token `tpot` after the one before, and its usage and end with the last;
    events at one time come in send order."""

    def __init__(self, ttft=lambda body: 0.05, tpot=0.001) -> None:
        self.ttft, self.tpot = ttft, tpot
        self.now, self.heap, self.n = 0.0, [], itertools.count()
        self.on_event = self.progress = None
        self.open = 0

    def send(self, request, body, headers) -> None:
        request.issued = self.now
        k = next(self.n)
        osl = body["max_tokens"]
        isl = sum(len(str(m.get("content") or "")) for m in body["messages"]) // 4
        first = self.now + self.ttft(body)
        end = first + self.tpot * (osl - 1)
        delta = {"id": f"r{k}", "choices": [{"delta": {"content": "x"}}]}
        usage = {
            "id": f"r{k}",
            "choices": [{"delta": {}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": isl, "completion_tokens": osl},
        }
        for at, kind, line, chunk in (
            (first, 0, "data: {}", delta),
            (end, 1, "data: {}", usage),
            (end, 2, DONE, None),
        ):
            heapq.heappush(self.heap, (at, k, kind, request, line, chunk))
        self.open += 1

    def idle(self, t, t_daemon=math.inf) -> None:
        G = min(t, self.heap[0][0] if self.heap else math.inf)
        if t_daemon < G < math.inf:
            G = t_daemon
        if G == math.inf:
            raise RuntimeError(f"the run ended with {self.open} turns in flight")
        self.now = G
        while self.heap and self.heap[0][0] <= G:
            at, _, _, request, line, chunk = heapq.heappop(self.heap)
            self.open -= line == DONE
            self.on_event(request, at, line, chunk, None)

    def drain(self) -> None:
        while self.open:
            self.idle(math.inf)


def ttft(body) -> float:
    """The server model's TTFT: 30 ms and 0.1 us a prompt character."""
    return 0.03 + 1e-7 * sum(len(str(m.get("content") or "")) for m in body["messages"])


def run_point(dataset, point, osl, out):
    """One point of `dataset` against the server model: (requests, records, result, metrics)."""
    from compass.engines.atom.mlperf import client, records
    from compass.engines.atom.mlperf.traffic import request_body

    upstream.install()
    server = Server(ttft, tpot=0.0004)
    data = client.load(dataset)
    osl.prepare(ds.replies(data._conv_groups))
    events = out / "events.jsonl"
    result = client.run(server, data, point, request_body(osl, "m", {}), events)
    server.drain()
    for r in result.issuer.requests:
        r.tracked = result.records.tracked[r.query_id]
    upstream.SimTime.clock = records._Frozen(result.end)
    snapshot = records.aggregate(records.read_records(events))
    summary = records.report(snapshot, events)
    return (
        result.issuer.requests,
        result.records,
        result,
        records.metrics(snapshot, summary, result.issuer.requests),
        summary,
    )


def schedule(requests) -> str:
    """The issue schedule's digest: each turn's conversation, turn and issue time, in issue order."""
    lines = "".join(f"{r.logical_id},{r.turn},{r.issued!r}\n" for r in requests)
    return hashlib.sha256(lines.encode()).hexdigest()


def _golden_dataset(tmp_path):
    synth.synthesize(
        tmp_path / "g.jsonl",
        conversations=8,
        seed=953,
        system_chars=400,
        tool_chars=200,
        reply_chars=300,
        user_chars=40,
        workflow_turns=(3, 6),
        coding_turns=(4, 8),
    )
    return tmp_path / "g.jsonl"


#: The golden points: their settings and what each recorded: false mode with
#: the 455 stop, false mode played out, and true mode with an issue cap that
#: binds. Each issue schedule (its digest) is the replaced port's
#: on the same dataset and server model, and so is each metric, to the
#: nanosecond, but under the 455 stop: the client's report of a stopped
#: session is "interrupted", whose percentiles come from its HDR histograms
#: (3 significant figures), where the port's were exact.
GOLDEN = {
    "f": {
        "point": {"concurrency": 3, "trajectories": 16, "sigint": True},
        "osl": "recorded:120:0.1",
        "expect": {
            "schedule": "3f14f4395a240186e75898a4ae3513e007d1eef700b95ed8c47172b7ddacb13a",
            "turns": 80,
            "trajectories": 15,
            "stop_reason": "first user complete",
            "stop_at": 54.88822620000001,
            "window_turns": 80,
            "duration_s": 54.8882262,
            "system_tps": 222.2152334738775,
            "e2e_avg_interactivity": 1681.6546533212472,
            "ttft_p50": 0.030081023000000002,
            "tpot_p90": 0.000400127,
            "osl_full_run_mean": 152.4625,
            "state": "interrupted",
        },
    },
    "false": {
        "point": {"concurrency": 3, "trajectories": 16},
        "osl": "recorded:120:0.1",
        "expect": {
            "schedule": "d7dafcf341d35ef9ba806976a8cb70ccad536743267ca3fdcc6e6e9f09456ba8",
            "turns": 86,
            "trajectories": 16,
            "stop_reason": "first user complete",
            "stop_at": 54.88822620000001,
            "window_turns": 80,
            "duration_s": 54.8882262,
            "system_tps": 222.2152334738775,
            "e2e_avg_interactivity": 1681.6546533212472,
            "ttft_p50": 0.030075,
            "tpot_p90": 0.0004,
            "osl_full_run_mean": 160.7325581395349,
            "state": "complete",
        },
    },
    "s8": {
        "point": {
            "concurrency": 3,
            "trajectories": 16,
            "stop_issuing": True,
            "max_issue_s": 20.0,
        },
        "osl": "recorded:120:0.1",
        "expect": {
            "schedule": "cc94b4bd40a6060c91a54753d71a2d1a34d7ea6780475d15c9ba360a415bde3a",
            "turns": 36,
            "trajectories": 8,
            "stop_reason": "issue cap",
            "stop_at": 25.504414,
            "window_turns": 36,
            "duration_s": 19.9160433,
            "system_tps": 212.94390337060577,
            "e2e_avg_interactivity": 1534.0320359133502,
            "ttft_p50": 0.030069400000000003,
            "tpot_p90": 0.0004,
            "osl_full_run_mean": 117.80555555555556,
            "state": "complete",
        },
    },
}


def _golden(tmp_path, name):
    from compass.engines.atom.mlperf import client

    g = GOLDEN[name]
    requests, recs, result, m, _ = run_point(
        _golden_dataset(tmp_path),
        client.Point(**g["point"]),
        ds.OslPolicy.parse(g["osl"], 1024),
        tmp_path,
    )
    got = {
        "schedule": schedule(requests),
        "turns": len(requests),
        "trajectories": len({r.logical_id for r in requests}),
        "stop_reason": result.stop_reason,
        "stop_at": recs.stop_at,
        "window_turns": m["window_turns_issued"],
        "duration_s": m["duration_s"],
        "system_tps": m["system_tps"],
        "e2e_avg_interactivity": m["e2e_avg_interactivity"],
        "ttft_p50": m["ttft_s"]["p50"],
        "tpot_p90": m["tpot_s"]["p90"],
        "osl_full_run_mean": m["osl_full_run_mean"],
        "state": m["state"],
    }
    print(json.dumps({name: got}))
    return requests, recs, result, m, got


def _check(got, expect):
    if expect is None:
        pytest.fail(f"record the golden values: {json.dumps(got)}")
    for key, want in expect.items():
        if isinstance(want, float):
            assert got[key] == pytest.approx(want, rel=1e-12, abs=1e-9), key
        else:
            assert got[key] == want, key


@in_site
def test_golden_false_mode_with_the_455_stop(tmp_path):
    requests, recs, result, m, got = _golden(tmp_path, "f")
    # Tracking stops at the first user to find no trajectory left; the
    # session is stopped once every window turn has ended, as a SIGINT stops
    # it, so no turn is issued after that.
    assert result.stop_reason == "first user complete"
    whole = max(r.end for r in requests if r.tracked)
    assert all(r.issued <= whole for r in requests)
    assert all(r.tracked == (r.issued <= recs.stop_at) for r in requests)
    assert m["state"] == "interrupted"
    _check(got, GOLDEN["f"]["expect"])


@in_site
def test_golden_false_mode_plays_every_trajectory_out(tmp_path):
    requests, recs, result, m, got = _golden(tmp_path, "false")
    # The other users play their trajectories to the end outside the window;
    # every one of the budget starts.
    assert result.stop_reason == "first user complete"
    assert any(r.issued > recs.stop_at and not r.tracked for r in requests)
    assert got["trajectories"] == 16 and m["state"] == "complete"
    _check(got, GOLDEN["false"]["expect"])


@in_site
def test_golden_true_mode_with_an_issue_cap(tmp_path):
    requests, _, result, m, got = _golden(tmp_path, "s8")
    # The cap binds first: nothing is issued at or past it, and every turn
    # sent is in the window, which runs to the last one's end.
    assert result.stop_reason == "issue cap"
    assert max(r.issued for r in requests) < 20.0 and all(r.tracked for r in requests)
    assert m["duration_s"] == pytest.approx(max(r.end for r in requests))
    assert m["state"] == "complete"
    _check(got, GOLDEN["s8"]["expect"])


@in_site
def test_the_client_builds_each_turn_and_the_issuer_hands_it_on(tmp_path):
    from compass.engines.atom.mlperf import client
    from compass.engines.atom.mlperf.traffic import SimIssuer

    upstream.install()
    data = client.load(_write(tmp_path / "d.jsonl", _rows()))
    meta = data.conversation_metadata
    assert [(s.conversation_id, s.turn) for s in meta.samples] == [
        ("a", 1),
        ("a", 3),
        ("a", 5),
        ("b", 1),
    ]
    assert meta.pre_built_messages_by_key["a", 3][2:] == [
        {
            "role": "assistant",
            "reasoning_content": "r1",
            "tool_calls": _rows()[2]["tool_calls"],
            "content": None,
        },
        {"role": "tool", "tool_call_id": "c1", "content": "out1"},
        {"role": "tool", "tool_call_id": "c1", "content": "out2"},
    ]
    assert meta.delay_seconds_by_key == {("a", 1): 0.5, ("a", 3): 1.25}
    assert client.turn_index(data)["a", 5] == 2
    # A turn's stream: the first fragment, the usage, the end.
    clock = SimpleNamespace(now=2.0, on_event=None)
    issuer = SimIssuer(clock, None, {}, "X-Session-ID")
    loop = ClockLoop(clock)
    issuer.bind(loop)
    upstream.SimTime.clock = loop
    r = _req(0, 1.0, None, None, None)
    r.query_id = "q"
    chunk = lambda delta, usage=None: {
        "id": "x1",
        "choices": [{"delta": delta}],
        "usage": usage,
    }
    issuer._event(r, 1.2, "data: {}", chunk({"role": "assistant", "content": ""}))
    issuer._event(r, 1.3, "data: {}", chunk({"reasoning_content": "t"}), 1.25)
    issuer._event(
        r, 2.0, "data: {}", chunk({}, {"prompt_tokens": 77, "completion_tokens": 9})
    )
    issuer._event(r, 2.0, DONE, None)
    first, end = issuer.queue.get_nowait(), issuer.queue.get_nowait()
    assert (r.first, r.isl, r.osl, r.response_id) == (1.25, 77, 9, "x1")
    assert first[0] == 1.25 and first[1].metadata == {"first_chunk": True}
    assert end[0] == 2.0 and str(end[1].response_output) == "#" * 9
    loop.close()


@in_site
def test_install_rebinds_time_and_the_pin_holds():
    upstream.install()
    from inference_endpoint.load_generator import session

    assert session.time is upstream.SimTime
    upstream.check()


@in_site
def test_a_record_off_the_clock_is_refused(tmp_path):
    from inference_endpoint.core.record import EventRecord, SessionEventType

    from compass.engines.atom.mlperf.records import Records

    upstream.install()
    clock = SimpleNamespace(reading=lambda: 3.0, call_soon=None)
    records = Records(clock, tmp_path / "e.jsonl")
    records.publish(
        EventRecord(
            event_type=SessionEventType.STARTED, timestamp_ns=upstream.sim_ns(3.0)
        )
    )
    with pytest.raises(RuntimeError, match="a real clock read reached"):
        records.publish(EventRecord(event_type=SessionEventType.ENDED))
