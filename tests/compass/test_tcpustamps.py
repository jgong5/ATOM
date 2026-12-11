# SPDX-License-Identifier: MIT
"""s88t tests for `atom.compass.parity.tcpustamps` (``COMPASS_PARITY_TCPU``) and its hooks in the step recorder,
`parity.runner` and `headstamps`. CPU only: no torch, no device.

Runs under pytest in the ATOM tree, or standalone from a staging copy (``python3 tests/compass/test_tcpustamps.py``;
``--bench`` prints the overhead micro-benchmark only). Where `atom` cannot be imported, `atom.compass.parity` is
built from this tree's files over stubs of what the recorder imports (numpy, `atom.compass.backends.*`,
`atom.compass.runner.projection`); ``TCPU_REF`` may name a directory holding
``atom/compass/parity/pp_ipc_stamps.py`` for the send-order test when this tree has none.

- off: the switch is read once at import, only ``1`` turns it on; off, `install` sets and wraps nothing, the
  recorder's and `headstamps`' functions are the same objects, and a step line equals the base recorder's;
- every hook line is a marked addition: dropping the lines marked ``# TCPU`` gives the d80f9afdd files byte for byte;
- on: a step line's points, their order around the existing stamps, a send-worker task's CPU on its writes line;
- the snapshot: monotone, thread CPU under a busy loop and a sleep, schedstat parsed and read per thread, rusage
  switches, None (never an exception) where a source cannot be read, the three CPU sources agree;
- an overhead micro-benchmark (reported, loosely bounded).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import itertools
import json
import logging
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
ENV = "COMPASS_PARITY_TCPU"
#: sha256 of each hooked file at d80f9afdd (ATOM digest 66015dd7), before the s88t hook lines.
BASE_SHA = {
    "atom/compass/parity/__init__.py": "519d6eca43c43ed46aace31299c7ac91b20b3cbed6fe5ab715136e74cb2b46ef",
    "atom/compass/parity/runner.py": "52d9b922a149a3b39906ae1fbac531d2403fd1dbd191962f4af1ff14855c39db",
    "atom/compass/parity/headstamps.py": "a5ccf717bfcc62f0817ecf9671ee9492e0511918e38d68741c8e62e2dedc101b",
}
POINTS = ["enter", "l0", "tx0", "tx1", "l1", "exit"]
PHASES = ["t_pro_ns", "t_pin_ns", "t_h2d_ns", "t_credit0_ns", "t_gather0_ns", "t_ready0_ns"]


class _Skip(Exception):
    pass


def _skip(why: str):
    try:
        import pytest
    except ImportError:
        raise _Skip(why) from None
    pytest.skip(why)


# -- loading -------------------------------------------------------------------------------------------


def _module(name: str, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


def _bootstrap():
    """`atom.compass.parity`: the tree's, or, standalone, this tree's files over stubs of what it imports."""
    try:
        return importlib.import_module("atom.compass.parity")
    except ImportError:
        pass
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if importlib.util.find_spec("numpy") is None:
        _module(
            "numpy", copy=lambda a: list(a), cumsum=lambda a: list(itertools.accumulate(a)),
            asarray=lambda a, dtype=None: a, int32="int32",
        )
    for name in ("atom.compass.backends", "atom.compass.runner"):
        if name not in sys.modules:
            _module(name, __path__=[])
    _module("atom.compass.backends.json_file", read_json=json.loads, read_jsonl=lambda p: [])
    _module(
        "atom.compass.backends.launch_features", GRAPHS="graphs", architecture=lambda config: None,
        provider=lambda arch: SimpleNamespace(features=None),
    )
    _module("atom.compass.backends.step_labels", DRAFT_PASSES="d_draft_passes_ns", join_stamps=lambda s, p: None)
    _module("atom.compass.runner.projection", batch_view=None, forward_mode=None, is_dummy=None)
    parity = importlib.import_module("atom.compass.parity")
    ref = os.environ.get("TCPU_REF")
    if ref:
        parity.__path__.append(str(Path(ref) / "atom" / "compass" / "parity"))
    return parity


def _tc():
    _bootstrap()
    return importlib.import_module("atom.compass.parity.tcpustamps")


def _hst():
    _bootstrap()
    return importlib.import_module("atom.compass.parity.headstamps")


def _pps():
    _bootstrap()
    try:
        return importlib.import_module("atom.compass.parity.pp_ipc_stamps")
    except ImportError:
        return None


@contextlib.contextmanager
def _on(tc):
    """`tc` switched on (as under ``COMPASS_PARITY_TCPU=1``), its state fresh, restored after."""
    saved = tc._ON
    tc._reset()
    tc._ON = True
    try:
        yield tc
    finally:
        tc._ON = saved
        tc._reset()


def _marked(line: str) -> bool:
    return line.rstrip().endswith(("# TCPU", "# TCPU # STAMP"))


def _strip(text: str) -> str:
    """`text` less its s88t hook lines (and a blank line inside a hook block)."""
    lines = text.splitlines(keepends=True)
    out = []
    for i, x in enumerate(lines):
        if _marked(x):
            continue
        if x.strip() == "" and 0 < i < len(lines) - 1 and _marked(lines[i - 1]) and _marked(lines[i + 1]):
            continue
        out.append(x)
    return "".join(out)


def _base(parity):
    """The step recorder as at d80f9afdd: this tree's, less its hook lines."""
    mod = types.ModuleType("_tcpu_base_parity")
    mod.__file__ = parity.__file__
    exec(compile(_strip(Path(parity.__file__).read_text()), f"{parity.__file__} (base)", "exec"), mod.__dict__)
    return mod


# -- a recorded forward, without a model -----------------------------------------------------------------


def _runner(parity, record, clock=None):
    class Runner(parity.StepRecording):
        step_clock_ns = staticmethod(time.monotonic_ns)

        def __init__(self) -> None:  # StepRecording's builds a model: its state is set by hand
            self._parity_record = record
            self._stamps, self._last_exit = {}, None
            self._launch = SimpleNamespace(features=None)

        @staticmethod
        def device_event(event=None):
            return None

    runner = Runner()
    if clock is not None:
        runner.step_clock_ns = clock
    return runner


def _forward(runner, send=None):
    """A forward: the gate, then the launch, whose model call sends (`send`) as a PP stage's does."""

    def forward(batch):
        runner._stamped("t_gate_ns", lambda: None)

        def model():
            x = sum(range(20_000))
            if send is not None:
                send()
            return x

        return runner._stamped("t_launch_ns", model)

    return forward


def _batch():
    return SimpleNamespace(
        num_scheduled_tokens=[3], context_lens=[3], req_ids=["r"], produces_output=lambda: True,
    )


@contextlib.contextmanager
def _projection():
    proj = importlib.import_module("atom.compass.runner.projection")
    view = SimpleNamespace(
        requests=(), capture_rung=None, moe_rows=None, draft_moe_rows=None, draft_bs=None, draft_rows=None,
        target_bs=None, moe_tokens=None, tbo_tokens=None, group_needs_eager=False, kda=None,
    )
    names = ("batch_view", "forward_mode", "is_dummy")
    saved = {k: getattr(proj, k, None) for k in names}
    proj.batch_view = lambda before, mode, runner: view
    proj.forward_mode = lambda before, runner: "fm"
    proj.is_dummy = lambda batch: True
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(proj, k, v)


def _fake_pp_ipc():
    """A module shaped like `atom.distributed.pp_ipc` for `pp_ipc_stamps.patch` and `tcpustamps.install`."""

    class _Rotating:
        def record(self, k, stream):
            return None

    class _Opened:
        def wait(self, k, handle, stream):
            return None

    class _Retired:
        items = ()

        def reap(self):
            return None

    class PPIpcSender:
        sent = 0

        def send(self, it, aux):
            time.sleep(0.002)  # a wait inside the send: blocked, not on CPU
            self.sent += 1

    class PPIpcReceiver:
        def recv(self):
            return None

        def finish_aux(self):
            return None

    mod = types.ModuleType("fake_pp_ipc")
    mod.__dict__.update(
        _Rotating=_Rotating, _Opened=_Opened, _Retired=_Retired, PPIpcSender=PPIpcSender,
        PPIpcReceiver=PPIpcReceiver, _recv_obj=lambda src, group: None, EVENT_USES=1, torch=None,
    )
    return mod


def _record_lines(parity, runner_of, *sends):
    """The step lines of one forward per item of `sends` (a send callable or None), recorded by `parity`."""
    with tempfile.TemporaryDirectory() as d:
        record = parity.StepRecord(d, 0)
        runner = runner_of(record)
        try:
            with _projection():
                for send in sends:
                    record.add(_batch(), runner, _forward(runner, send))
            return list(record.lines), runner
        finally:
            record.file.close()


def _identities(parity, hst) -> list:
    return [
        parity.StepRecord.add, parity.StepRecord.flush, parity.record_step, parity.StepRecording.__dict__["forward"],
        parity.StepRecording.__dict__["_stamped"], parity.StepRecording.__dict__["run_model"],
        parity.StepRecording.__dict__["step_stamps"], parity.StepRecording._tcpu, hst._serve, hst._close,
        hst._block, hst._make_staged, hst._make_slot, hst._after_allocate, hst._install_connector, hst.install,
        hst._mono, hst._TW[0],
    ]


# -- off -------------------------------------------------------------------------------------------------


def _subprocess(code: str, value=None):
    env = {k: v for k, v in os.environ.items() if k != ENV}
    if value is not None:
        env[ENV] = value
    script = f"import sys; sys.path.insert(0, {str(HERE.parent)!r}); import {HERE.stem} as t; {code}"
    return subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120)


def _off_check() -> None:
    """In a process with the switch unset (`test_off_installs_and_wraps_nothing`)."""
    assert os.environ.get(ENV) is None
    parity = _bootstrap()
    hst = _hst()
    before = _identities(parity, hst)
    assert "atom.compass.parity.tcpustamps" not in sys.modules, "imported with the switch off"
    tc = _tc()
    assert tc._ON is False and tc.worker() is None
    fake = _fake_pp_ipc()
    send = fake.PPIpcSender.__dict__["send"]
    runner = SimpleNamespace(step_clock_ns=time.monotonic_ns)
    assert tc.install(runner, mod=fake) is False
    assert fake.PPIpcSender.__dict__["send"] is send
    assert not hasattr(runner, "_tcpu")
    assert tc._MAIN[0] is None and not tc._FDS and not tc.MODE and not tc._PATCHED
    after = _identities(parity, hst)
    assert all(a is b for a, b in zip(before, after)), "a function changed"
    assert parity.StepRecording._tcpu is None and hst._TW[0] is None
    print("OFF OK")


def test_switch_is_read_once_and_only_1_turns_it_on():
    code = "t._bootstrap(); from atom.compass.parity import tcpustamps as tc; print('ON' if tc._ON else 'OFF')"
    for value, want in ((None, "OFF"), ("0", "OFF"), ("true", "OFF"), (" 1", "OFF"), ("1", "ON")):
        got = _subprocess(code, value)
        assert got.returncode == 0, got.stderr[-2000:]
        assert got.stdout.strip().endswith(want), (value, got.stdout)
    tc = _tc()
    saved, env = tc._ON, os.environ.get(ENV)
    os.environ[ENV] = "0" if saved else "1"
    try:
        assert tc._ON is saved and tc.on() is saved  # the environment is not read again
    finally:
        if env is None:
            os.environ.pop(ENV)
        else:
            os.environ[ENV] = env


def test_off_installs_and_wraps_nothing():
    got = _subprocess("t._off_check()")
    assert got.returncode == 0, got.stderr[-3000:]
    assert "OFF OK" in got.stdout


def test_off_guards_in_source():
    runner = (ROOT / "atom/compass/parity/runner.py").read_text()
    i = runner.index('if os.environ.get("COMPASS_PARITY_TCPU") == "1":')
    assert i < runner.index("from atom.compass.parity import tcpustamps") < runner.index("tcpustamps.install(self)")
    assert runner.count("tcpustamps") == 3  # the comment, the import and the call, all inside the guard
    assert runner.count("headstamps") == 3  # item 74's own guard test still holds
    assert runner.index("pp_ipc_stamps.install(") < runner.index("tcpustamps.install(self)")  # its wrap outermost
    hs = (ROOT / "atom/compass/parity/headstamps.py").read_text()
    j = hs.index('    if os.environ.get("COMPASS_PARITY_TCPU") == "1":  # TCPU')
    assert j < hs.index("        from atom.compass.parity import tcpustamps  # TCPU")
    assert hs.count("import tcpustamps") == 1
    rec = (ROOT / "atom/compass/parity/__init__.py").read_text()
    assert "import tcpustamps" not in rec


def test_hook_lines_are_marked_additions():
    for rel, sha in BASE_SHA.items():
        text = (ROOT / rel).read_text()
        assert any(_marked(x) for x in text.splitlines()), f"{rel}: no hook lines"
        got = hashlib.sha256(_strip(text).encode()).hexdigest()
        assert got == sha, f"{rel}: less its hook lines it is {got[:12]}, not d80f9afdd's {sha[:12]}"


def test_off_step_line_equals_the_base_recorder():
    parity = _bootstrap()
    base = _base(parity)
    tc = _tc()
    saved = tc._ON
    tc._ON = False
    try:
        out = []
        for mod in (parity, base):
            fake = _fake_pp_ipc()
            sender = fake.PPIpcSender()

            def runner_of(record, mod=mod, fake=fake):
                runner = _runner(mod, record, clock=itertools.count(10_000, 1_000).__next__)
                assert tc.install(runner, mod=fake) is False  # present, off
                return runner

            lines, _ = _record_lines(mod, runner_of, lambda: sender.send("it", None), None)
            out.append([json.dumps(x) for x in lines])
        assert out[0] == out[1] and len(out[0]) == 2
        assert "tcpu" not in out[0][0] and "t_launch_ns" in out[0][0]
    finally:
        tc._ON = saved
        tc._reset()


# -- on: the step line ---------------------------------------------------------------------------------


def test_on_step_line_points_and_their_order():
    parity, tc, pps = _bootstrap(), _tc(), _pps()
    with _on(tc):
        fake = _fake_pp_ipc()
        if pps is not None:
            pps._reset()
            pps.patch(fake)
        try:
            sender = fake.PPIpcSender()

            def send():
                sender.send("it", None)

            def runner_of(record):
                runner = _runner(parity, record)
                if pps is not None:
                    runner._ipc_drain = pps.drain
                assert tc.install(runner, mod=fake) is True and runner._tcpu is tc._MAIN[0]
                return runner

            (a, b), _ = _record_lines(parity, runner_of, send, None)
        finally:
            if pps is not None:
                tc._reset()
                pps._reset()
    assert list(a["tcpu"]) == POINTS and "tcpu_extra" not in a
    assert all(len(s) == 10 and all(v is None or type(v) is int for v in s) for s in a["tcpu"].values())
    s = a["tcpu"]
    order = [s["enter"][0], a["t_enter_ns"], s["l0"][0], a["t_launch_ns"][0], s["tx0"][0]]
    if pps is not None:
        order += a["t_ipc_send_ns"]
    order += [s["tx1"][0], a["t_launch_ns"][1], s["l1"][0], a["t_exit_ns"], s["exit"][0]]
    assert order == sorted(order), order
    # The send slept 2 ms: wall, not CPU; a voluntary switch.
    assert s["tx1"][0] - s["tx0"][0] >= 2_000_000
    if s["tx0"][3] is not None:
        run, wait = s["tx1"][3] - s["tx0"][3], s["tx1"][4] - s["tx0"][4]
        assert (s["tx1"][0] - s["tx0"][0]) - run - wait >= 1_500_000  # blocked
    assert s["tx1"][6] > s["tx0"][6]
    assert 0 < a["tcpu_cost_in_ns"] < a["tcpu_cost_ns"]
    info = a["tcpu_info"]
    assert info["tid"] == threading.get_native_id() and info["fields"] == list(tc.FIELDS)
    assert info["mode"]["send"] == "wrapped" and info["mode"]["clock"] == "step clock is CLOCK_MONOTONIC"
    # The last stage sends nothing.
    assert list(b["tcpu"]) == ["enter", "l0", "l1", "exit"]
    assert "tcpu_cost_in_ns" not in b and "tcpu_info" not in b and b["tcpu_cost_ns"] > 0
    # Nothing else on the line moved.
    want = {"step", "dp_rank", "is_dummy_run", "produces_output", "batch", "named", "t_enter_ns", "t_exit_ns",
            "t_gate_ns", "t_launch_ns", "rows", "rung"}
    tcpu = {"tcpu", "tcpu_cost_ns", "tcpu_cost_in_ns", "tcpu_info"}
    ipc = set() if pps is None else {"t_ipc_send_ns", "pp_ipc_mode"}
    assert set(a) == want | tcpu | ipc, set(a) ^ (want | tcpu | ipc)
    if pps is None:
        print("  (pp_ipc_stamps not found: tx0 / tx1 checked around the bare send; set TCPU_REF)")


def test_send_wrapper_takes_only_the_forward_thread():
    tc = _tc()
    with _on(tc):
        fake = _fake_pp_ipc()
        runner = SimpleNamespace(step_clock_ns=time.monotonic_ns)
        assert tc.install(runner, mod=fake)
        assert fake.PPIpcSender.send._compass_tcpu == "send"
        sender, main = fake.PPIpcSender(), runner._tcpu
        sender.send("idle", None)  # no recorded forward open
        assert main.buf is None
        main.enter()
        t = threading.Thread(target=sender.send, args=("other", None))  # another thread's send
        t.start()
        t.join()
        assert list(main.buf) == ["enter"]
        sender.send("own", None)
        out = main.exit()
        assert list(out["tcpu"]) == ["enter", "tx0", "tx1", "exit"] and "tcpu_extra" not in out
        sender.send("after", None)
        assert main.buf is None and sender.sent == 4
        assert tc.install(runner, mod=fake) and len(tc._PATCHED) == 1  # wrapped once
        original = tc._PATCHED[0][2]
    assert fake.PPIpcSender.__dict__["send"] is original  # `_reset` undoes it


def test_hooks_never_raise():
    tc = _tc()
    with _on(tc):
        saved = tc.snapshot

        def broken():
            raise RuntimeError("boom")

        tc.snapshot = broken
        try:
            main = tc.Main()
            main.enter()
            main.snap("l0")
            out = main.exit()
            assert out["tcpu"] == {} and out["tcpu_cost_ns"] == 0
        finally:
            tc.snapshot = saved
        getrusage = tc._getrusage

        def no_rusage(who):
            raise OSError("no rusage")

        tc._getrusage = no_rusage
        try:
            task = tc.WriteTask()
            task.at("t_pin_ns")
            task.close()
            assert task.opened is None and task.closed is None
            s = tc.snapshot()
            assert s[6:] == [None] * 4 and type(s[1]) is int
            got = task.fields({"t_pin_ns": [1]})
            assert got["tcpu_w"] == {"t_pin_ns": task.phases["t_pin_ns"]} and got["tcpu_w_cost_ns"] > 0
        finally:
            tc._getrusage = getrusage


# -- the snapshot ---------------------------------------------------------------------------------------


def _spin(ns: int) -> None:
    """A busy loop until this thread has run `ns` of CPU (wall time would vary with the host's load)."""
    end = time.thread_time_ns() + ns
    while time.thread_time_ns() < end:
        pass


def test_snapshot_is_monotone():
    tc = _tc()
    try:
        a = tc.snapshot()
        _spin(2_000_000)
        b = tc.snapshot()
        assert len(a) == len(tc.FIELDS) == 10
        for name, x, y in zip(tc.FIELDS, a, b):
            assert x is not None and y is not None, name
            assert y >= x, (name, x, y)
        assert b[0] > a[0] and b[1] > a[1]
        # The process's CPU grew by at least this thread's, less the jitter of the two reads' gap (~0.1-1 us).
        assert (b[2] - a[2]) - (b[1] - a[1]) >= -10_000, (b[2] - a[2], b[1] - a[1])
    finally:
        tc._reset()


def test_thread_time_grows_busy_not_asleep():
    tc = _tc()
    try:
        a = tc.snapshot()
        _spin(30_000_000)
        b = tc.snapshot()
        time.sleep(0.05)
        c = tc.snapshot()
        assert b[1] - a[1] >= 30_000_000, "busy: little thread CPU"
        assert c[1] - b[1] < 5_000_000, "asleep: thread CPU grew"
        assert c[0] - b[0] >= 50_000_000
        if b[3] is not None:
            blocked = (c[0] - b[0]) - (c[3] - b[3]) - (c[4] - b[4])
            assert blocked >= 45_000_000, blocked
    finally:
        tc._reset()


def test_schedstat_parses_a_sample():
    tc = _tc()
    assert tc.parse_schedstat(b"5240000 120000 33\n") == (5240000, 120000, 33)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "schedstat"
        path.write_bytes(b"123456789 4567 89\n")
        try:
            tc._TL.fd = os.open(path, os.O_RDONLY)
            s = tc.snapshot()
            assert s[3:6] == [123456789, 4567, 89]
            path.write_bytes(b"garbage\n")
            assert tc.snapshot()[3:6] == [None, None, None]
        finally:
            os.close(tc._TL.fd)
            tc._reset()


def test_schedstat_fd_is_per_thread():
    tc = _tc()
    tc._reset()
    got, ready, done = {}, threading.Barrier(3), threading.Event()

    def work(name, busy):
        s0 = tc.snapshot()
        if busy:
            _spin(40_000_000)
        else:
            time.sleep(0.06)
        s1 = tc.snapshot()
        got[name] = (s0, s1, tc._TL.fd, threading.get_native_id())
        ready.wait()
        done.wait()  # alive while the main thread reads its descriptor

    threads = [threading.Thread(target=work, args=(n, n == "busy")) for n in ("busy", "asleep")]
    try:
        for t in threads:
            t.start()
        ready.wait()
        (b0, b1, bfd, btid), (s0, s1, sfd, stid) = got["busy"], got["asleep"]
        if b0[3] is None:
            _skip("schedstat cannot be read here")
        assert bfd != sfd and tc._FDS[btid] == bfd and tc._FDS[stid] == sfd
        assert b1[3] - b0[3] >= 40_000_000 and s1[3] - s0[3] < 5_000_000
        # Each descriptor reads the thread that opened it, whichever thread reads it.
        busy_now = tc.parse_schedstat(os.pread(bfd, 128, 0))[0]
        asleep_now = tc.parse_schedstat(os.pread(sfd, 128, 0))[0]
        assert busy_now >= b1[3] and asleep_now >= s1[3] and busy_now - asleep_now >= 25_000_000
    finally:
        done.set()
        for t in threads:
            t.join()
        tc._reset()


def test_nvcsw_grows_across_a_sleep():
    tc = _tc()
    try:
        a = tc.snapshot()
        time.sleep(0.01)
        b = tc.snapshot()
        assert b[6] > a[6], (a[6], b[6])
        assert b[7] >= a[7]
    finally:
        tc._reset()


def test_missing_schedstat_gives_none():
    tc = _tc()
    tc._reset()
    saved = tc.SCHEDSTAT
    tc.SCHEDSTAT = "/proc/thread-self/no-such-file"
    got = []
    try:
        t = threading.Thread(target=lambda: got.append(tc.snapshot()))
        t.start()
        t.join()
        (s,) = got
        assert s[3:6] == [None, None, None]
        assert all(type(v) is int for v in s[:3] + s[6:])
        assert tc.MODE["schedstat"].startswith("unreadable")
        assert -1 in tc._FDS.values()
    finally:
        tc.SCHEDSTAT = saved
        tc._reset()


def test_cpu_sources_agree_on_a_busy_loop():
    """main's d CPU from getrusage (ru_utime + ru_stime), thread_time_ns and schedstat run_ns, over a busy loop of
    50 ms of CPU on one thread: within 1 ms of each other."""
    tc = _tc()
    try:
        a = tc.snapshot()
        _spin(50_000_000)
        b = tc.snapshot()
        if a[3] is None:
            _skip("schedstat cannot be read here")
        thread = b[1] - a[1]
        run = b[3] - a[3]
        ru = 1000 * ((b[8] + b[9]) - (a[8] + a[9]))
        assert thread >= 50_000_000
        spread = max(thread, run, ru) - min(thread, run, ru)
        assert spread <= 1_000_000, {"thread": thread, "run": run, "rusage": ru}
        print(f"  d CPU over a 50 ms busy loop: thread {thread} run {run} rusage {ru} ns; spread {spread} ns")
    finally:
        tc._reset()


# -- on: a send worker's write task ---------------------------------------------------------------------


class _Ev:
    t = 0.0

    def __init__(self, stream):
        _Ev.t += 1.5
        self.at = _Ev.t

    def elapsed_time(self, other):
        return other.at - self.at


class _Stream:
    def wait_event(self, e):
        pass

    def synchronize(self):
        pass


class _Host:
    def pin_memory(self):
        return self

    def to(self, device, non_blocking=False):
        return list(range(8))


class _Credits:
    def __init__(self):
        self.n = 0

    def acquire(self, target, epoch, wait):
        self.n += 1
        return self.n - 1

    def release(self, *a):
        pass

    def quarantine(self, *a):
        pass


class _Buf:
    def __getitem__(self, s):
        return self

    def data_ptr(self):
        return 4096


class _StagingView:
    shape = (4, 1 << 20)
    device = SimpleNamespace(type="cuda")

    def __getitem__(self, i):
        return _Buf()


def _serve_one(hst, clock=None):
    """One write task served on a thread of its own (a send worker), through `headstamps`' wrappers and its two
    transfer replicas (re-homed into a module shaped like the connector's); its writes line and that thread's id.
    With `clock`, every head-phase stamp reads it."""
    if clock is not None:
        saved = hst._mono
        hst._mono = clock
        try:
            return _serve_one(hst)
        finally:
            hst._mono = saved
    mc = types.ModuleType("fake_mooncake_connector")
    mc.__dict__.update(
        torch=SimpleNamespace(
            from_numpy=lambda a: _Host(), cuda=SimpleNamespace(stream=lambda s: contextlib.nullcontext())
        ),
        gather_units=lambda *a: _spin(2_000_000),  # the first slot's gathers: CPU on the send worker
        make_zmq_path=lambda *a: "tcp://x", msgpack=SimpleNamespace(dumps=lambda d: b"m"), TOKEN_UNITS="tok",
        LANDING_MIN_SLOTS=2, LANDING_CREDIT_WAIT_S=1.0, MSG_LANDING_READY=b"R", logger=logging.getLogger("fake"),
    )
    staged = hst._rehome(hst._make_staged(hst._first, _Ev, hst._device_times, hst._mono), mc, "s")
    slot = hst._rehome(hst._make_slot(hst._first, _Ev, hst._mono), mc, "w")
    record = SimpleNamespace(serving=threading.local())
    c = SimpleNamespace(
        _kv_staging=_StagingView(), _send_worker_stream=_Stream, _landing_credits=_Credits(), pp_rank=0,
        _kv_staging_slots=SimpleNamespace(acquire=lambda: 0, release=lambda i: None),
        _passed_deadline=lambda *a: False, _kv_source_views=[[0] * 4], _rdma_chunk_units=1,
        _send_on_socket=lambda addr, parts: None, _rdma_write=lambda *a, **k: True,
    )
    c._write_staging_slot = types.MethodType(slot, c)
    region = SimpleNamespace(gather=SimpleNamespace(unit_bytes=2, source_bytes=2), source_region=0)
    plan = SimpleNamespace(
        wire_layout="tok", source_units=list(range(8)), regions=[region],
        pack=lambda n: [[(0, 0, 2, 0)], [(0, 2, 4, 4)], [(0, 4, 6, 8)]],
        ready_items=lambda items, off: [], direct_descriptors=lambda *a: ([], [], []),
    )
    request = {"mla_landing": {"layout": "tok", "slot_bytes": 1 << 20, "epoch": 1, "base": 0},
               "notify_host": "h", "notify_port": 1}

    def execute_transfer(req):  # the writes record's serve: opens the line, the transfer runs inside
        line = record.serving.line = {"rdma": []}
        start = hst._mono()
        hst._block(lambda: None, record)
        types.MethodType(staged, c)(req, "t", plan, "r1", object())
        line["t_serve_ns"] = [start, hst._mono()]
        record.serving.line = None
        return line

    out = []

    def worker():
        hst._SUBMITTED[id(request)] = 123  # the listener's stamp, on another thread
        out.append((hst._serve(execute_transfer, request), threading.get_native_id()))

    t = threading.Thread(target=worker, name="mooncake-send-worker_0")
    t.start()
    t.join()
    return out[0]


def test_send_worker_task_cpu_on_the_writes_line():
    tc, hst = _tc(), _hst()
    with _on(tc):
        hst._TW[0] = tc.worker()
        try:
            line, tid = _serve_one(hst)
        finally:
            hst._TW[0] = None
    off, _ = _serve_one(hst)
    assert tid != threading.get_native_id()
    assert set(line["tcpu_w"]) == set(PHASES)
    for k in PHASES:
        assert len(line["tcpu_w"][k]) == len(line[k]), k
    cpu = [c for k in PHASES for c in line["tcpu_w"][k]]
    assert cpu == sorted(cpu)
    g = line["tcpu_w"]["t_gather0_ns"]
    assert g[1] - g[0] >= 1_000_000  # the gathers' CPU, on this thread
    opened, closed = line["tcpu_w_task"]
    assert len(opened) == len(closed) == len(tc.TASK_FIELDS)
    assert opened[1] <= cpu[0] and cpu[-1] <= closed[1]
    assert opened[0] <= line["t_serve_ns"][0] and line["t_serve_ns"][1] <= closed[0]
    assert line["tcpu_w_tid"] == tid and 0 < line["tcpu_w_cost_ns"] < 1_000_000_000
    assert line["t_submit_ns"] == 123 and "t_submit_ns" not in line["tcpu_w"]
    assert "_tw" not in line and not any(k.startswith("tcpu") for k in off)
    assert set(line) - set(off) == {"tcpu_w", "tcpu_w_task", "tcpu_w_tid", "tcpu_w_cost_ns"}


def test_off_writes_line_equals_the_base_headstamps():
    """`headstamps` on, this switch off: a write task's line is the d80f9afdd module's, byte for byte."""
    hst = _hst()
    base = types.ModuleType("_tcpu_base_headstamps")
    base.__file__ = hst.__file__
    exec(compile(_strip(Path(hst.__file__).read_text()), f"{hst.__file__} (base)", "exec"), base.__dict__)
    assert hst._TW[0] is None and not hasattr(base, "_TW")
    lines = []
    for mod in (hst, base):
        _Ev.t = 0.0
        line, _ = _serve_one(mod, clock=itertools.count(5_000, 250).__next__)
        lines.append(json.dumps(line))
    assert lines[0] == lines[1] and "t_gather0_ns" in lines[0] and "tcpu" not in lines[0]


def test_replica_hook_lines_are_stamp_lines():
    """Item 74's replica test drops the lines ending ``# STAMP`` and compares the rest with ATOM's function: every
    s88t line inside a replica ends that way, and none reads a clock unguarded."""
    import inspect

    hst = _hst()
    for make in (hst._make_staged, hst._make_slot):
        source = inspect.getsource(make).splitlines()
        lines = [x for x in source if "# TCPU" in x]
        assert lines and all(x.rstrip().endswith("# TCPU # STAMP") for x in lines)
        for i, x in enumerate(source):
            if "tw_.at(" in x:
                assert source[i - 1].lstrip().startswith("if tw_ is not None"), x



# -- overhead ------------------------------------------------------------------------------------------


def _percentiles(xs: list) -> list:
    xs = sorted(xs)
    return [round(xs[len(xs) // 2] / 1e3, 3), round(xs[int(0.9 * len(xs))] / 1e3, 3)]


def _timed(fn, n: int) -> list:
    clock = time.perf_counter_ns
    for _ in range(min(n, 1000)):
        fn()
    out = [0] * n
    for i in range(n):
        a = clock()
        fn()
        out[i] = clock() - a
    return out


def _variants(tc) -> dict:
    tc.snapshot()
    fd = tc._TL.fd
    main = tc.Main()
    main.ident = threading.get_ident()
    task = tc.WriteTask()

    def main_snap():
        main.buf = {}
        main.snap("l0")

    def open_close():
        tc.WriteTask().close()

    return {
        "timer floor (empty call)": lambda: None,
        "snapshot()": tc.snapshot,
        "Main.snap (the recorder's hook)": main_snap,
        "process_time_ns": time.process_time_ns,
        "thread_time_ns": time.thread_time_ns,
        "monotonic_ns": time.monotonic_ns,
        "schedstat pread + parse": lambda: tc.parse_schedstat(os.pread(fd, 128, 0)),
        "getrusage(RUSAGE_THREAD)": lambda: resource.getrusage(resource.RUSAGE_THREAD),
        "helper WriteTask.at (per phase stamp)": lambda: task.at("p"),
        "helper task open + close (getrusage x2)": open_close,
    }


def _self_timed(tc, n: int) -> list:
    """What ``tcpu_cost_ns`` adds per snapshot (the module's own timing)."""
    main = tc.Main()
    main.ident = threading.get_ident()
    out = [0] * n
    for i in range(n):
        main.buf, c0 = {}, main.cost
        main.snap("l0")
        out[i] = main.cost - c0
    return out


def _thread_room(headroom: int = 100):
    """How many threads this process may add and leave `headroom` tasks under every cgroup pids limit above it
    (None where none is set or it cannot be read): other processes of the same user share that limit."""
    try:
        cg = Path("/proc/self/cgroup").read_text().split("::", 1)[1].strip()
        top = Path("/sys/fs/cgroup")
        path, room = top / cg.lstrip("/"), None
        while True:
            limit = path / "pids.max"
            if limit.exists() and limit.read_text().strip() != "max":
                free = int(limit.read_text()) - int((path / "pids.current").read_text()) - headroom
                room = free if room is None else min(room, free)
            if path == top:
                return room
            path = path.parent
    except (OSError, IndexError, ValueError):
        return None


def _bench_row(tc, n: int, extra: int) -> dict:
    pool, stop = [], threading.Event()
    old = threading.stack_size()
    threading.stack_size(512 * 1024)
    try:
        pool = [threading.Thread(target=stop.wait, daemon=True) for _ in range(extra)]
        for t in pool:
            t.start()
    finally:
        threading.stack_size(old)
    try:
        row = {"tasks_in_process": len(os.listdir("/proc/self/task"))}
        for name, fn in _variants(tc).items():
            row[name] = _percentiles(_timed(fn, n))
        row["tcpu_cost_ns per snapshot (self-timed)"] = _percentiles(_self_timed(tc, n))
        return row
    finally:
        stop.set()
        for t in pool:
            t.join()


def _fit(rows: list, name: str, at: int) -> list:
    """`name`'s [p50, p90] at `at` tasks, by a least-squares line through `rows`."""
    xs = [r["tasks_in_process"] for r in rows]
    out = []
    for i in (0, 1):
        ys = [r[name][i] for r in rows]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        out.append(round(my + slope * (at - mx), 3))
    return out


def bench(n: int = 10_000, threads: int = 600) -> dict:
    """µs per call, [p50, p90] over `n` calls: with this process's threads alone and with `threads` idle threads
    beside them. Where the cgroup's pids limit leaves room for fewer, it runs at a quarter, a half and all of that
    room and states the `threads` row as a straight line through the runs (``process_time_ns`` sums over every
    thread, so its cost grows linearly with their number)."""
    tc = _tc()
    tc._reset()
    room = _thread_room()
    counts = [threads] if room is None or room >= threads else sorted({max(1, room // 4), max(1, room // 2), room})
    result = {
        "python": sys.version.split()[0], "kernel": os.uname().release, "calls": n, "threads_wanted": threads,
        "threads_room": room,
    }
    try:
        rows = [_bench_row(tc, n, 0)] + [_bench_row(tc, n, k) for k in counts if k > 0]
    finally:
        tc._reset()
    result["runs"] = rows
    if counts == [threads]:
        result["at_wanted"] = {"measured": True, **rows[-1]}
    else:
        at = rows[0]["tasks_in_process"] + threads
        names = [k for k in rows[0] if k != "tasks_in_process"]
        result["at_wanted"] = {"measured": False, "tasks_in_process": at, **{k: _fit(rows, k, at) for k in names}}
    return result


def test_overhead_benchmark():
    got = bench()
    print(json.dumps(got, indent=1))
    for row in got["runs"]:
        assert row["snapshot()"][0] < 1000, row  # loose: under 1 ms a snapshot


# -- standalone ------------------------------------------------------------------------------------------


def _main() -> int:
    if "--bench" in sys.argv:
        print(json.dumps(bench(), indent=1))
        return 0
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = skipped = 0
    for name, fn in tests:
        t0 = time.monotonic()
        try:
            fn()
        except _Skip as e:
            skipped += 1
            print(f"SKIP {name}: {e}")
            continue
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback

            print(f"FAIL {name}: {type(e).__name__}: {e}")
            traceback.print_exc()
            continue
        passed += 1
        print(f"PASS {name} ({time.monotonic() - t0:.2f} s)")
    print(f"{passed} passed, {failed} failed, {skipped} skipped (python {sys.version.split()[0]})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
