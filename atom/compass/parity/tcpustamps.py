# SPDX-License-Identifier: MIT
"""Where a pipeline stage's forward thread spent its launch window: on CPU, on a runqueue or blocked (s88t, #3720).

Under ``COMPASS_PARITY_TCPU=1`` (read once at import; `parity.runner` imports this module only then), a recording
worker takes cheap reads of its own thread at stamps its step and writes lines already carry. Nothing samples and
no thread is added (an earlier record's py-spy plus a 10 ms thread sampler inflated host times by 10-30 %).

A snapshot is a list of ints, taken on the calling thread, read in this order (`FIELDS`)::

    [mono_ns, thread_ns, process_ns, run_ns, runq_wait_ns, slices, nvcsw, nivcsw, ru_utime_us, ru_stime_us]

- ``mono_ns``: ``time.monotonic_ns()`` (CLOCK_MONOTONIC), the clock of the step stamps
  (`_Recording.step_clock_ns`), of `pp_ipc_stamps` and of `headstamps`; read first, so it is where the snapshot
  began.
- ``thread_ns``: ``time.thread_time_ns()`` (CLOCK_THREAD_CPUTIME_ID). Read second: the kernel brings the running
  thread's ``sum_exec_runtime`` up to date for it, so ``run_ns`` and the rusage times read after it are current too.
- ``process_ns``: ``time.process_time_ns()`` (CLOCK_PROCESS_CPUTIME_ID, never ``/proc/self/stat``'s 10 ms ticks),
  every thread of the process. The kernel sums it over all threads, so it costs more with more threads; another
  thread running at that instant is counted only to its last tick or switch (at most 1/HZ behind).
- ``run_ns``, ``runq_wait_ns``, ``slices``: ``/proc/thread-self/schedstat`` (``se.sum_exec_runtime``,
  ``sched_info.run_delay``, ``sched_info.pcount``), read with ``os.pread`` from a descriptor each thread opens once,
  itself, on its own ``/proc/thread-self``; all three None where it cannot be read.
- ``nvcsw``, ``nivcsw``, ``ru_utime_us``, ``ru_stime_us``: ``getrusage(RUSAGE_THREAD)``: voluntary (it blocked)
  and involuntary (it was preempted) context switches, user and system CPU in microseconds.

Between two snapshots of one thread: CPU = d thread_ns (= d run_ns = 1000 * d(ru_utime_us + ru_stime_us), the
cross-check); runqueue = d runq_wait_ns; blocked (asleep: the GIL, a lock, a device sync) = d mono_ns - d run_ns -
d runq_wait_ns; the process's other threads' CPU = d process_ns - d thread_ns.

Each recorded forward's step line (TP rank 0, as the record) carries its forward thread's snapshots:

- ``tcpu``: {point: snapshot}: ``enter`` just before ``t_enter_ns``; ``l0`` just before ``t_launch_ns``'s entry
  stamp; ``tx0`` just before `PPIpcSender.send` is entered (before ``t_ipc_send_ns[0]`` where `pp_ipc_stamps` is
  on); ``tx1`` just after the send's return stamp; ``l1`` just after ``t_launch_ns``'s return stamp; ``exit`` just
  after ``t_exit_ns``. A forward that sends nothing (the last stage) has no ``tx0`` / ``tx1``.
- ``tcpu_cost_ns``: the mono ns spent inside the snapshot code in that forward, self-timed (from each snapshot's
  first read to a read once it is kept; the call into it, about 0.1 us, is not counted); ``tcpu_cost_in_ns``, on a
  forward with a send, the part of it inside [l0, l1]: ``tx0``'s and ``tx1``'s, both outside [tx0, tx1]. Every
  other snapshot is outside [l0, l1].
- ``tcpu_extra``: points taken again in one forward (the first is kept); ``tcpu_info`` on the first line: the
  thread's native id, `FIELDS`, the clock and what was installed (`MODE`); ``tcpu_tid`` on a later line whose
  forward ran on another thread.

With `headstamps` on, the writes line of each write task a KV send worker serves carries that worker's CPU:

- ``tcpu_w``: {phase field: [thread_ns, ...]}, parallel to the phase's field on the line, one value per stamp: read
  just before an entry stamp, just after a return stamp (after the timing event recorded beside ``t_h2d_ns[1]``
  and ``t_gather0_ns[1]``). Phases: ``t_pro_ns``, ``t_pin_ns``, ``t_h2d_ns``, ``t_credit0_ns``, ``t_gather0_ns``,
  ``t_ready0_ns``, all stamped on the send worker's own thread; ``t_submit_ns`` (the write listener's thread) gets
  none. A phase whose values do not pair with its field is left out.
- ``tcpu_w_task``: ``[[mono_ns, thread_ns, nvcsw, nivcsw] at the task's open, the same at its close]``, around the
  whole serve (outside the writes record's ``t_serve_ns``).
- ``tcpu_w_cost_ns``: the mono ns this module's code spent on that thread for the task (its open, phases and close,
  and building these fields at its close), self-timed; ``tcpu_w_tid``: the send worker's native thread id. A helper
  reads no schedstat.

Never on the device path: no torch import here, no CUDA / HIP call, no lock: each thread touches only its own state
(the forward thread its `Main`, a send worker its task's `WriteTask`), and a thread's schedstat descriptor is opened
once, under the GIL. A read that fails leaves its field None or out; nothing raises into the engine.
"""

from __future__ import annotations

import functools
import os
import resource
import threading
import time

ENV = "COMPASS_PARITY_TCPU"
_ON = os.environ.get(ENV) == "1"
#: Each thread opens its own (the link names the opening thread's task).
SCHEDSTAT = "/proc/thread-self/schedstat"
FIELDS = (
    "mono_ns",
    "thread_ns",
    "process_ns",
    "run_ns",
    "runq_wait_ns",
    "slices",
    "nvcsw",
    "nivcsw",
    "ru_utime_us",
    "ru_stime_us",
)
#: A write task's open / close point.
TASK_FIELDS = ("mono_ns", "thread_ns", "nvcsw", "nivcsw")
#: Snapshots taken inside [l0, l1] (their cost is in ``tcpu_cost_in_ns``).
INSIDE = ("tx0", "tx1")

_mono = time.monotonic_ns
_thread_ns = time.thread_time_ns
_process_ns = time.process_time_ns
_pread = os.pread
_getrusage = resource.getrusage
_RUSAGE_THREAD = getattr(resource, "RUSAGE_THREAD", None)

_TL = threading.local()  # .tid: this thread's native id; .fd: its schedstat descriptor (-1: unreadable)
_FDS: dict = {}  # native thread id -> its schedstat descriptor
MODE: dict = {}  # what was installed, and whether schedstat could be read
_MAIN: list = [None]  # the forward thread's `Main`, once installed
_PATCHED: list = []  # (owner, name, original), for `_reset`


def on() -> bool:
    return _ON


def _tid() -> int:
    tid = getattr(_TL, "tid", None)
    if tid is None:
        tid = _TL.tid = threading.get_native_id()
    return tid


def _schedstat_fd() -> int:
    """This thread's schedstat descriptor, opened now, by this thread, on its own task; -1 where it cannot be.
    A descriptor kept for a thread that ended under the same native id is closed first."""
    tid = _tid()
    stale = _FDS.pop(tid, None)
    if stale is not None and stale >= 0:
        try:
            os.close(stale)
        except OSError:
            pass
    try:
        fd = os.open(SCHEDSTAT, os.O_RDONLY | os.O_CLOEXEC)
        MODE.setdefault("schedstat", "ok")
    except OSError as e:
        fd = -1
        MODE["schedstat"] = f"unreadable: {e.strerror or e}"
    _FDS[tid] = fd
    _TL.fd = fd
    return fd


def parse_schedstat(raw: bytes) -> tuple:
    """``run_ns, runq_wait_ns, slices`` of a schedstat line (``b"<run> <wait> <slices>\\n"``)."""
    got = raw.split()
    return int(got[0]), int(got[1]), int(got[2])


def snapshot() -> list:
    """The calling thread's snapshot (`FIELDS`); a part that cannot be read is None."""
    m = _mono()
    t = _thread_ns()
    p = _process_ns()
    fd = getattr(_TL, "fd", None)
    if fd is None:
        fd = _schedstat_fd()
    run = wait = slices = None
    if fd >= 0:
        try:
            got = _pread(fd, 128, 0).split()
            run, wait, slices = int(got[0]), int(got[1]), int(got[2])
        except (OSError, ValueError, IndexError):
            run = wait = slices = None
    nv = niv = ut = st = None
    if _RUSAGE_THREAD is not None:
        try:
            ru = _getrusage(_RUSAGE_THREAD)
            nv, niv = ru.ru_nvcsw, ru.ru_nivcsw
            ut, st = round(ru.ru_utime * 1e6), round(ru.ru_stime * 1e6)
        except (OSError, ValueError):
            nv = niv = ut = st = None
    return [m, t, p, run, wait, slices, nv, niv, ut, st]


# -- the forward thread ----------------------------------------------------------------------------------


class Main:
    """The forward thread's snapshots for the step line being built: `enter` / `exit` from `StepRecord.add`,
    ``l0`` / ``l1`` from `StepRecording._stamped` (``t_launch_ns``), ``tx0`` / ``tx1`` from the
    `PPIpcSender.send` wrapper. Only that thread touches it."""

    __slots__ = ("buf", "cost", "cost_in", "extra", "ident", "tid", "said")

    def __init__(self) -> None:
        self.buf = None  # {point: snapshot} while a recorded forward runs
        self.cost = self.cost_in = self.extra = 0
        self.ident = self.tid = None
        self.said = False

    def enter(self) -> None:
        """At a recorded forward's entry, just before ``t_enter_ns``."""
        self.buf, self.cost, self.cost_in, self.extra = {}, 0, 0, 0
        self.ident = threading.get_ident()
        self.snap("enter")

    def snap(self, point: str) -> None:
        buf = self.buf
        if buf is None:
            return
        try:
            s = snapshot()
            if point in buf:
                self.extra += 1
            else:
                buf[point] = s
            spent = _mono() - s[0]
            self.cost += spent
            if point in INSIDE:
                self.cost_in += spent
        except Exception:  # noqa: BLE001 - a stamp never fails the forward
            pass

    def exit(self) -> dict:
        """At the forward's exit, just after ``t_exit_ns``: the step line's fields."""
        if self.buf is None:
            return {}
        self.snap("exit")
        buf, self.buf = self.buf, None
        try:
            out = {"tcpu": buf, "tcpu_cost_ns": self.cost}
            if "tx0" in buf or "tx1" in buf:
                out["tcpu_cost_in_ns"] = self.cost_in
            if self.extra:
                out["tcpu_extra"] = self.extra
            tid = getattr(_TL, "tid", None)
            if not self.said:
                self.said, self.tid = True, tid
                out["tcpu_info"] = {
                    "tid": tid, "fields": list(FIELDS), "clock": "CLOCK_MONOTONIC", "mode": dict(MODE),
                }
            elif tid != self.tid:
                out["tcpu_tid"] = tid
            return out
        except Exception:  # noqa: BLE001
            return {}


def _send_wrap(fn):
    """`PPIpcSender.send`, its forward thread's snapshots around it: ``tx0`` before its entry, ``tx1`` after its
    return (outside `pp_ipc_stamps`' ``t_ipc_send_ns``, whose wrapper this one calls)."""

    @functools.wraps(fn)
    def send(self, *args, **kwargs):
        main = _MAIN[0]
        if main is None or main.buf is None or threading.get_ident() != main.ident:
            return fn(self, *args, **kwargs)
        main.snap("tx0")
        try:
            return fn(self, *args, **kwargs)
        finally:
            main.snap("tx1")

    send._compass_tcpu = "send"
    return send


# -- a KV send worker's write task -----------------------------------------------------------------------


def _task_point(m: int) -> list:
    c = _thread_ns()
    if _RUSAGE_THREAD is None:
        return [m, c, None, None]
    ru = _getrusage(_RUSAGE_THREAD)
    return [m, c, ru.ru_nvcsw, ru.ru_nivcsw]


class WriteTask:
    """One write task's CPU on the send worker serving it: made (opened) by `headstamps._serve` before the writes
    record's serve starts, kept on the task as ``task["_tw"]``, read by its phase stamps (`at`), closed after the
    serve returns. Only that thread touches it."""

    __slots__ = ("phases", "opened", "closed", "cost", "tid")

    def __init__(self) -> None:
        m = _mono()
        self.phases: dict = {}
        self.opened = self.closed = self.tid = None
        try:
            self.tid = _tid()
            self.opened = _task_point(m)
        except Exception:  # noqa: BLE001
            pass
        self.cost = _mono() - m

    def at(self, phase: str) -> None:
        """The thread's CPU, next to one of `phase`'s stamps."""
        m = _mono()
        try:
            c = _thread_ns()
            got = self.phases.get(phase)
            if got is None:
                self.phases[phase] = [c]
            else:
                got.append(c)
        except Exception:  # noqa: BLE001
            pass
        self.cost += _mono() - m

    def close(self) -> None:
        m = _mono()
        try:
            self.closed = _task_point(m)
        except Exception:  # noqa: BLE001
            pass
        self.cost += _mono() - m

    def fields(self, got: dict) -> dict:
        """The writes line's fields, at the task's close; `got` holds the phase fields the line gets."""
        m = _mono()
        try:
            out = {
                "tcpu_w": {k: v for k, v in self.phases.items() if len(v) == len(got.get(k) or ())},
                "tcpu_w_task": [self.opened, self.closed],
                "tcpu_w_tid": self.tid,
            }
        except Exception:  # noqa: BLE001
            return {}
        out["tcpu_w_cost_ns"] = self.cost + (_mono() - m)
        return out


def worker():
    """What `headstamps` opens per write task under `ENV` (`WriteTask`), else None."""
    if not _ON:
        return None
    MODE["worker"] = "ok"
    return WriteTask


# -- install ---------------------------------------------------------------------------------------------


def install(runner=None, mod=None) -> bool:
    """Under `ENV`, from the recording runner's construction (after the PP IPC stamps' install, so the send wrapper
    is the outermost): the runner's `Main` (``runner._tcpu``, read by the recorder) and `PPIpcSender.send` of ATOM's
    `atom.distributed.pp_ipc` (or `mod`) wrapped. False when off, and then nothing is set or wrapped."""
    if not _ON:
        return False
    if _MAIN[0] is None:
        _MAIN[0] = Main()
    if runner is not None:
        runner._tcpu = _MAIN[0]
        try:
            gap = abs(runner.step_clock_ns() - _mono())
            MODE["clock"] = "step clock is CLOCK_MONOTONIC" if gap < 1_000_000 else f"step clock {gap} ns apart"
        except Exception as e:  # noqa: BLE001
            MODE["clock"] = f"unchecked: {type(e).__name__}"
    if not _PATCHED:
        try:
            if mod is None:
                from atom.distributed import pp_ipc as mod
            owner = mod.PPIpcSender
            original = owner.__dict__["send"]
            _PATCHED.append((owner, "send", original))
            owner.send = _send_wrap(original)
            MODE["send"] = "wrapped"
        except Exception as e:  # noqa: BLE001
            MODE["send"] = f"not wrapped: {type(e).__name__}: {e}"
    return True


def _reset() -> None:
    """Undo the wrap, forget the forward thread and close every schedstat descriptor (tests). Every thread gets a
    new thread-local state, so none reads a descriptor closed here."""
    global _TL
    for owner, name, original in reversed(_PATCHED):
        setattr(owner, name, original)
    _PATCHED.clear()
    _MAIN[0] = None
    MODE.clear()
    for fd in _FDS.values():
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
    _FDS.clear()
    _TL = threading.local()
