# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's simulated server ends a running completion as its abort arrives and
gives its KV memory to the one waiting for it. vLLM's frontend ends the answer
itself, so only the waiting one's prefill shows that the engine core was told."""

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import compass.engines
from compass.core import clock_transport
from compass.core.carriers import answer_stamp, sse_stamp, tracestate_with
from compass.core.clock import LpId
from compass.core.runtime import LPRuntime
from tests.compass.held_ports import held_ports

ACCEPTANCE = Path(__file__).parents[3] / "scripts/compass/acceptance"
SERVE = '. "$0/mvp_serve.sh"; mvp_width $1 tp1; mvp_server "$@" "${width[@]}"'
TRAFFIC, INF = LpId("traffic"), float("inf")


def _until(reached, log=""):
    """Waits for `reached`; the bound is wall time, which no result reads."""
    deadline = time.monotonic() + 300
    while not reached():
        assert (
            time.monotonic() < deadline
        ), f"not reached in 300 wall seconds\n{log and log.read_text()[-3000:]}"
        time.sleep(0.001)


def _ask(rt, stream, request):
    """The finish reason of the answer to `request`, and the time it came."""

    def take(arrival, seq, channel=stream):
        rt.check_arrival(channel, arrival, seq)
        _until(lambda: rt.is_released(channel, seq))
        with rt.lock:
            rt.count_done_locked(channel, seq)
        return arrival

    end = None
    with urllib.request.urlopen(request, timeout=300) as reply:
        if (stamp := answer_stamp(reply.headers)) is not None:
            take(*stamp)
        for line in map(bytes.decode, reply):
            if (stamp := sse_stamp(line)) is not None and stamp[1] is not None:
                at = take(*stamp)
            elif line.startswith("data: {"):
                reason = json.loads(line[6:])["choices"][0]["finish_reason"]
                end = (reason, at) if reason else end
    return end


def _drive(run, url, requests, pool, asked):
    """The run's traffic: sends each of `requests` at its time, then ends the run."""
    table, _ = compass.engines.topology(run)
    http = next(c.name for c in table.channels_from(TRAFFIC) if ":http" in c.name)
    stream = next(c.name for c in table.channels_into(TRAFFIC) if ":stream" in c.name)
    conn = clock_transport.connect(TRAFFIC, run["clock_endpoint"])
    rt = LPRuntime(TRAFFIC, table, conn)
    rt.start_run()
    for at, path, body in [*requests, (INF, None, None)]:
        while rt.now < at:
            rt.next_event(at)
        if path:
            stamp = {"tracestate": tracestate_with(None, *rt.stamp_send(http))}
            headers = {"Content-Type": "application/json"} | stamp
            data = json.dumps(body).encode()
            request = urllib.request.Request(url + path, data, headers)
            asked.append(pool.submit(_ask, rt, stream, request))
    rt.close()


@contextlib.contextmanager
def _started(command, log, env):
    """The process of `command`, killed at the end with the group it leads, if any."""
    with open(log, "a") as out, contextlib.chdir(log.parent):
        process = subprocess.Popen(command, env=env, stdout=out, stderr=out)
    try:
        yield process
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.kill()
        process.wait()


def write_run(engine, out):
    """`out`/run.json, of a start of `engine` with a context of 2048 tokens."""
    # vLLM's reading is keyed by its max_model_len, which its flags cut too.
    reading = (ACCEPTANCE / f"mvp_{engine}/tp1.json").read_text()
    (out / "reading.json").write_text(reading.replace("262144", "2048"))
    # The run file as mvp.sh writes it.
    script = (ACCEPTANCE / "mvp.sh").read_text()
    write = re.search(r"<<'EOF'\n(import json.*?)\nEOF\n", script, re.DOTALL)[1]
    path, template = out / "run.json", ACCEPTANCE / "roofline_nogpu/mi308x.json"
    args = [template, engine, path, "", "1", "1", out / "reading.json"]
    wrote = subprocess.call([sys.executable, "-c", write, *args])
    assert wrote == 0, "the run-file script in mvp.sh fails on these arguments"


def abort_a_running_one(engine, out, id_field, abort, flags):
    """Serves two completions, the first aborted at 0.3 s, in a KV pool `flags`
    cut to one's size: the first's end, and when the second's prefill starts."""
    model = os.environ["COMPASS_TEST_QWEN3_8B"]
    write_run(engine, out)

    def completion(name, words):
        body = {"model": model, "prompt": words * 150, "max_tokens": 256}
        body |= {"stream": True, "ignore_eos": True, "temperature": 0}
        return "/v1/completions", body | {id_field: name}

    requests = [
        (0, *completion("first", "The quick brown fox jumps over the lazy dog. ")),
        (0.05, *completion("second", "Pack my box with five dozen liquor jugs now. ")),
        (0.3, *abort),
    ]
    first, *_ = answers(engine, out, requests, flags)
    rows = [r.split() for r in (out / "step_table.txt").read_text().splitlines()]
    steps = [(float(row[1]), float(row[2])) for row in rows if row[3:4] == ["TAR"]]
    # The second's prompt is the longer, so its prefill is the longest step.
    return first, max(steps, key=lambda step: step[1] - step[0])[0]


def answers(engine, out, requests, flags):
    """What `_ask` returns for each of `requests`, asked of a server of `engine`
    started with `flags` under the run `out/run.json`, whose log is `out/log`."""
    model, path = os.environ["COMPASS_TEST_QWEN3_8B"], out / "run.json"
    with ThreadPoolExecutor() as pool, held_ports(2) as (clock, port):
        endpoint = f"tcp://127.0.0.1:{clock}"
        run = json.loads(path.read_text()) | {"clock_endpoint": endpoint}
        run |= {"out_dir": str(out), "client_runs": 1}
        path.write_text(json.dumps(run))
        env = {"ATOM_COMPASS_RUN": str(path), "ATOM_COMPASS_CLOCK_ENDPOINT": endpoint}
        env, log = os.environ | env, out / "log"
        clock = [sys.executable, "-m", "compass.tools.authority", "--compass-run", path]
        clock += ["--compass-clock-endpoint", endpoint]
        serve = ["bash", "-c", SERVE, ACCEPTANCE, engine, model, str(port), *flags]
        with _started(clock, log, env) as clock, _started(serve, log, env) as server:

            def up():
                left = clock.poll(), server.poll()
                assert left == (None, None), log.read_text()[-3000:]
                return "Application startup complete" in log.read_text()

            def ended():
                for done in [f for f in [*asked, traffic] if f.done()]:
                    done.result()  # raises what failed
                return traffic.done()

            _until(up, log)
            url, asked = f"http://127.0.0.1:{port}", []
            traffic = pool.submit(_drive, run, url, requests, pool, asked)
            _until(ended, log)
            assert [p.wait(60) for p in (clock, server)] == [0, 0]
    return [done.result() for done in asked]


def test_an_abort_ends_a_running_completion_and_frees_its_memory(tmp_path):
    pytest.importorskip("vllm")
    abort = "/inference/v1/abort_requests", {"request_ids": ["cmpl-first-0"]}
    flags = ["--worker-cls", "compass.engines.vllm.runner.Worker", "--enable-scale-out"]
    flags += ["--num-gpu-blocks-override", "129", "--max-model-len", "2048"]
    end, prefill = abort_a_running_one("vllm", tmp_path, "request_id", abort, flags)
    assert end == ("abort", pytest.approx(0.3001220703125, abs=1e-6))
    assert prefill == pytest.approx(0.3075103807437037, abs=1e-6)
