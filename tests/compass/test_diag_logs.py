# SPDX-License-Identifier: MIT
"""`atom.compass.parity.diag`: COMPASS_GC_LOG and COMPASS_ALLOC_LOG, each off unless set, and the forward unchanged."""

import gc
import json

from atom.compass.parity import diag


class _Runner:
    def __init__(self):
        self.calls = []

    def forward(self, batch):
        self.calls.append(batch)
        return ("out", batch)


def _lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_both_off_install_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv(diag.GC_ENV, raising=False)
    monkeypatch.delenv(diag.ALLOC_ENV, raising=False)
    runner, before = _Runner(), list(gc.callbacks)
    diag.install(runner, str(tmp_path))
    assert gc.callbacks == before
    assert "forward" not in vars(runner)
    assert not (tmp_path / "gc_log").exists() and not (tmp_path / "alloc_log").exists()


def test_no_record_installs_nothing(monkeypatch):
    monkeypatch.setenv(diag.GC_ENV, "1")
    monkeypatch.setenv(diag.ALLOC_ENV, "1")
    runner, before = _Runner(), list(gc.callbacks)
    diag.install(runner, None)
    assert gc.callbacks == before and "forward" not in vars(runner)


def test_gc_log_writes_each_collection(tmp_path, monkeypatch):
    monkeypatch.setenv(diag.GC_ENV, "1")
    log = diag.install_gc(str(tmp_path))
    try:
        path = log.path
        assert path.exists() and path.read_text() == ""  # made at install, for a sidecar to find the pid
        gc.collect()
        log.flush()
        got = [x for x in _lines(path) if x["gen"] == 2]
        assert got and got[-1]["t_end_ns"] >= got[-1]["t_start_ns"]
        assert {"collected", "uncollectable"} <= set(got[-1])
    finally:
        gc.callbacks.remove(log.callback)


def test_alloc_log_lines_only_when_a_counter_moves(tmp_path, monkeypatch):
    monkeypatch.setenv(diag.ALLOC_ENV, "1")
    stats = {"num_alloc_retries": 0, "num_device_alloc": 5, "num_device_free": 1}
    monkeypatch.setattr(diag, "_stats", lambda: dict(stats))
    runner = _Runner()
    log = diag.install_alloc(runner, str(tmp_path))
    assert runner.forward("a") == ("out", "a")  # the reply unchanged
    assert runner.forward("b") == ("out", "b")  # nothing moved: no line
    stats["num_alloc_retries"], stats["num_device_alloc"] = 1, 7
    runner.forward("c")
    log.flush()
    got = _lines(log.path)
    assert runner.calls == ["a", "b", "c"]
    assert got[0]["first"]["num_device_alloc"] == 5
    assert len(got) == 2 and got[1]["num_alloc_retries"] == 1 and got[1]["num_device_alloc"] == 2
    assert "num_device_free" not in got[1]


def test_alloc_log_samples_after_a_raising_forward(tmp_path, monkeypatch):
    monkeypatch.setenv(diag.ALLOC_ENV, "1")
    monkeypatch.setattr(diag, "_stats", lambda: {"num_device_alloc": 1})

    class Raising(_Runner):
        def forward(self, batch):
            raise RuntimeError("boom")

    runner = Raising()
    log = diag.install_alloc(runner, str(tmp_path))
    try:
        runner.forward("x")
    except RuntimeError:
        pass
    log.flush()
    assert _lines(log.path)[0]["first"] == {k: (1 if k == "num_device_alloc" else 0) for k in diag.COUNTERS}
