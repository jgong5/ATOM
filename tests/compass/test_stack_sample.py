# SPDX-License-Identifier: MIT
"""`atom.compass.parity.stack_sample`: COMPASS_STACK_SAMPLE, off unless set; a slow forward names its slow function."""

import json
import threading
import time

from atom.compass.parity import stack_sample


def _busy_named_slow_lookup(seconds):
    end = time.perf_counter() + seconds
    x = 0
    while time.perf_counter() < end:
        x += 1
    return x


class _Runner:
    rank = 0

    def __init__(self):
        self.calls = []

    def forward(self, batch):
        self.calls.append(batch)
        if batch == "slow":
            _busy_named_slow_lookup(0.12)
        return ("out", batch)


def _lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_off_installs_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv(stack_sample.ENV, raising=False)
    runner, threads = _Runner(), threading.active_count()
    assert stack_sample.install(runner, str(tmp_path)) is None
    assert "forward" not in vars(runner) and threading.active_count() == threads
    assert not (tmp_path / "stack_sample").exists()


def test_a_slow_forward_names_its_slow_function(tmp_path, monkeypatch):
    monkeypatch.setenv(stack_sample.ENV, "1")
    runner = _Runner()
    sampler = stack_sample.install(runner, str(tmp_path))
    assert sampler.path.exists()  # made at install
    assert runner.forward("fast") == ("out", "fast")  # the reply unchanged
    assert runner.forward("slow") == ("out", "slow")
    time.sleep(0.05)  # idle between calls: nothing is sampled
    sampler.flush()
    fast, slow = _lines(sampler.path)
    assert fast["n"] == 0 and slow["n"] == 1 and slow["rank"] == 0
    assert slow["t_end_ns"] - slow["t_start_ns"] >= 0.12e9
    assert slow["samples"] >= 10  # 120 ms at a 4 ms period, allowing for the GIL
    hot = max(slow["stacks"], key=slow["stacks"].get)
    assert hot.endswith("test_stack_sample.py:_busy_named_slow_lookup")
    assert "test_stack_sample.py:forward" in hot
    assert sum(slow["stacks"].values()) == slow["samples"]
    assert fast["samples"] <= 2


def test_the_sampler_reads_nothing_between_calls(tmp_path, monkeypatch):
    monkeypatch.setenv(stack_sample.ENV, "1")
    runner = _Runner()
    sampler = stack_sample.install(runner, str(tmp_path))
    runner.forward("fast")
    _busy_named_slow_lookup(0.05)  # outside a forward
    runner.forward("fast")
    sampler.flush()
    for line in _lines(sampler.path):
        assert not any("_busy_named_slow_lookup" in s for s in line["stacks"])
