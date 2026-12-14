# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #4809, never lands: existing scenario cases in the CPU gate container,
with no driver, their servers under `atom.compass.drive.on_arch`.

Loaded with ``-p plugin_4809`` (this directory on PYTHONPATH). No test file
changes; this process changes four things:

- each ``skipif`` whose reason says the case needs a driver is dropped; the
  other inputs such a reason names are set by `run_4809.sh`;
- a test module's own ``torch.cuda.is_available()`` answers True, through a
  proxy bound as that module's ``torch``; every other caller in this process
  keeps the host's answer;
- an API server a test starts as ``python -m <server> ... --compass-run F``
  starts under `on_arch` with the arch of F's machine, as `serve` and
  `pd_sim.sh` start one;
- only the node ids ``SPIKE_KEEP`` lists run, in that order.

Per case it appends one JSON line to ``SPIKE_RECORD``: outcome, wall seconds
(setup, call and teardown), the peak count and summed RSS of this process's
descendants while the case ran, and the failure's crash line and report tail.
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import torch

SERVERS = {"atom.entrypoints.openai.api_server", "atom.entrypoints.openai_server"}
PAGE = os.sysconf("SC_PAGE_SIZE")


class _Cuda:
    """`torch.cuda` with a driver: reads and writes go to the real module."""

    def is_available(self):
        return True

    def __getattr__(self, name):
        return getattr(torch.cuda, name)

    def __setattr__(self, name, value):
        setattr(torch.cuda, name, value)

    def __delattr__(self, name):
        delattr(torch.cuda, name)


class _Torch:
    cuda = _Cuda()

    def __getattr__(self, name):
        return getattr(torch, name)


def _driver_skip(mark) -> bool:
    return mark.name == "skipif" and "driver" in str(mark.kwargs.get("reason", ""))


# --- servers under on_arch ----------------------------------------------------

_init = subprocess.Popen.__init__


def _arch(run_file: str):
    from atom.compass.run import _machine

    run = json.loads(Path(run_file).read_text())
    return _machine(run).value("device.arch") if "machine" in run else None


def _popen_init(self, args, *rest, **kw):
    if isinstance(args, (list, tuple)):
        argv = [a if isinstance(a, str) else str(os.fspath(a)) for a in args]
        if (
            len(argv) > 2
            and argv[1] == "-m"
            and argv[2] in SERVERS
            and "--compass-run" in argv
        ):
            arch = _arch(argv[argv.index("--compass-run") + 1])
            if arch:
                from atom.compass.drive.serve import ON_ARCH

                args = [argv[0], *ON_ARCH, arch, *argv[1:]]
    _init(self, args, *rest, **kw)


subprocess.Popen.__init__ = _popen_init


# --- the peak of this process's descendants ----------------------------------


def _tree() -> tuple[int, int]:
    """This process's descendants: how many, and their summed RSS in bytes."""
    children: dict[int, list[int]] = {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            stat = Path(entry.path, "stat").read_text()
        except OSError:
            continue
        ppid = int(stat.rpartition(")")[2].split()[1])
        children.setdefault(ppid, []).append(int(entry.name))
    todo, seen, rss = [os.getpid()], 0, 0
    while todo:
        for pid in children.get(todo.pop(), ()):
            todo.append(pid)
            seen += 1
            try:
                rss += int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * PAGE
            except (OSError, IndexError, ValueError):
                pass
    return seen, rss


class _Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.procs, self.rss = 0, 0

    def reset(self):
        with self.lock:
            self.procs, self.rss = 0, 0

    def run(self):
        while True:
            n, rss = _tree()
            with self.lock:
                self.procs, self.rss = max(self.procs, n), max(self.rss, rss)
            time.sleep(0.5)


SAMPLER = _Sampler()


# --- hooks ---------------------------------------------------------------------


def pytest_configure(config):
    SAMPLER.start()


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(session, config, items):
    keep = [k for k in os.environ.get("SPIKE_KEEP", "").split(",") if k]
    order = {k: i for i, k in enumerate(keep)}
    kept = sorted((i for i in items if i.nodeid in order), key=lambda i: order[i.nodeid])
    for nodeid in sorted(set(keep) - {i.nodeid for i in kept}):
        _record(
            {
                "nodeid": nodeid,
                "outcome": "not collected",
                "wall_s": 0,
                "peak_procs": 0,
                "peak_rss_mib": 0,
                "crash": "",
                "tail": "",
            }
        )
    config.hook.pytest_deselected(items=[i for i in items if i.nodeid not in order])
    items[:] = kept
    for item in kept:
        for node in item.listchain():
            node.own_markers[:] = [m for m in node.own_markers if not _driver_skip(m)]
    proxy = _Torch()
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None) or ""
        if (
            name.startswith(("test_", "cases_"))
            and getattr(module, "torch", None) is torch
            and ("/tests/compass/" in path or "/spike/" in path)
        ):
            module.torch = proxy


REPORTS: dict[str, list] = {}


def pytest_runtest_logreport(report):
    REPORTS.setdefault(report.nodeid, []).append(report)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    SAMPLER.reset()
    start = time.monotonic()
    yield
    wall = time.monotonic() - start
    reports = REPORTS.pop(item.nodeid, [])
    bad = [r for r in reports if r.failed]
    outcome = (
        "failed"
        if bad
        else "skipped" if any(r.skipped for r in reports) else "passed"
    )
    crash, tail = "", ""
    for r in bad or [r for r in reports if r.skipped]:
        rc = getattr(r.longrepr, "reprcrash", None)
        crash = f"{r.when}: " + (
            f"{rc.path}:{rc.lineno}: {rc.message}" if rc else str(r.longrepr)[:600]
        )
        tail = str(r.longrepr)[-6000:]
        break
    with SAMPLER.lock:
        procs, rss = SAMPLER.procs, SAMPLER.rss
    record = {
        "nodeid": item.nodeid,
        "outcome": outcome,
        "wall_s": round(wall, 1),
        "peak_procs": procs,
        "peak_rss_mib": rss >> 20,
        "crash": crash[:1500],
        "tail": tail,
    }
    _record(record)


def _record(record: dict) -> None:
    with open(os.environ["SPIKE_RECORD"], "a") as f:
        f.write(json.dumps(record) + "\n")
