# SPDX-License-Identifier: MIT
"""calseg7's head-phase stamps on a P stage worker (#3720 item 74; item 71's spec, sha 76deefca).

Under ``COMPASS_PARITY_HEADSTAMPS=1`` (read once at import; `parity.runner` imports this module only
then), a recording P stage worker -- a Mooncake producer -- stamps, on lines the record already writes:

- each P->D write task it serves, on its ``writes.jsonl`` line (`writes`): ``t_submit_ns``, when the
  write listener handed it to the send pool; ``t_pro_ns`` ``[a, b]``, the transfer's entry
  (`_execute_block_transfer`) to its slot plan packed (``plan.pack``); ``t_pin_ns`` around
  ``host.pin_memory()``; ``t_h2d_ns`` ``[enqueue, return]`` of the index upload; ``d_h2d_ms``, device
  time from the ready-event wait to the upload done; ``t_credit0_ns`` around its first landing credit;
  ``t_gather0_ns`` ``[enqueue start, enqueue end, synchronize return]`` of its first staging slot's
  gathers and ``d_gather0_ms`` their device time; ``t_ready0_ns`` around its first LANDING_READY send;
  ``n_slots_head``, its RDMA calls ended within ``HEAD_NS`` (20 ms) of its serve's start;
- each recorded step line: ``syncs``, ``[site, what, t0, t1]`` per device wait the worker's main thread
  made (``torch.cuda.Event.synchronize``, ``torch.cuda.Stream.synchronize``, ``torch.cuda.synchronize``;
  the PP IPC metadata receive `pp_ipc._recv_obj` as ``ipc-meta``, a gloo wait on a CPU tensor), and
  ``rpc``, ``[method, t_wait_start, t_dequeued, t_decoded]`` per ``forward`` /
  ``process_kvconnector_output`` RPC its loop took (`AsyncIOProc.get_func`), since the line before;
  ``rpc_idle``, ``[n, ms]`` of its other RPCs; ``hs_mode`` on the first line, what was installed;
- a small live probe beside its writes (`_probe`, rewritten every 25 write tasks up to 2000): what was
  installed, how many tasks and steps carry which stamps and the serve spans of every task so far, so the
  record's pre-warm gate can check them, over the whole pre-warm, while the server runs.

Times are the worker's step clock, ``time.monotonic_ns()``. Device times come from timing events
recorded on the send worker's own stream and read after the transfer's own final synchronize: no wait
is added. ATOM's code is unchanged: the transfer and the RPC loop run sha-pinned replicas (refused,
and named in ``hs_mode``, where the source differs), the rest is wrapped on the instance. The in-flight
cap state item 71 asked for per head step is in the engine core's stamps (`corestamps`, ``fr_hs``).
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import os
import sys
import threading
import time
import types

ENV = "COMPASS_PARITY_HEADSTAMPS"
_ON = os.environ.get(ENV) == "1"
#: A write task's head: its slots ended within this many ns of its serve's start (item 71's T_h).
HEAD_NS = 20_000_000
#: RPCs stamped one by one on the step line; the rest are counted under ``rpc_idle``.
RPC_KEYS = frozenset({"forward", "process_kvconnector_output"})
# Source sha256 of the functions the replicas copy (ATOM 62151ee11, atom digest 66015dd7).
PIN_STAGED = "59f109c0d9382d86fcb5b49199b59822e385f8173aa5a3767fdb21fdaf91a787"
PIN_SLOT = "bd83509409ebed1a3d67434f00d59e625de1a3238c34f482b0328470ff9e8439"
PIN_GET_FUNC = "06649b8847c38665c8b2690ca5d7b60b906b2456717a2bd5df7de4d7b76ca87f"
#: The original line the `get_func` replica replaces (the decode is stamped apart); the replica test
#: puts it back.
GET_FUNC_REPLACED = (
    "        return method_name, self._block_table_decoder.decode_rpc(method_name, args)\n"
)

_mono = time.monotonic_ns
_T = threading.local()  # .task: the write task this send worker serves
_SUBMITTED: dict = {}  # id(request) -> when the listener submitted it
_MAIN = [None]  # the worker's main thread
_SYNCS: list = []
_RPC: list = []
_IDLE = [0, 0]
MODE: dict = {}
#: The probe file is rewritten when the steps stamped reach one of these counts, and every `TASK_PROBE_EVERY`
#: write tasks up to `TASK_PROBE_UNTIL` (then at `PROBE_AT`'s later counts): the pre-warm gate compares its serve
#: spans with a whole pre-warm's (336 tasks a stage on cal2's layout, 552 on calhi1's), so it must not lag by more
#: than a few percent of that (calseg7a's gate read a probe written at 100 of 336 tasks).
PROBE_AT = frozenset({25, 100, 400, 1600, 6400, 25600})
TASK_PROBE_EVERY, TASK_PROBE_UNTIL = 25, 2000


def task_probe_due(n: int) -> bool:
    """Whether the probe is rewritten once `n` write tasks are stamped."""
    return (n <= TASK_PROBE_UNTIL and n % TASK_PROBE_EVERY == 0) or (n > TASK_PROBE_UNTIL and n in PROBE_AT)
_COUNT = {"tasks": 0, "steps": 0, "steps_rpc": 0, "steps_syncs": 0, "syncs": 0}
_FIELDS: dict = {}
_SPANS: list = []  # the first SPANS_KEPT write tasks' serve spans, ms
SPANS_KEPT = 8192
_PROBE = [None]  # its path, once installed
_LOCK = threading.Lock()
#: Under ``COMPASS_PARITY_TCPU=1`` (s88t), `tcpustamps.WriteTask`: each write task's send-worker CPU beside its  # TCPU
#: phase stamps (``tcpu_w``); None otherwise, and no CPU clock is read.  # TCPU
_TW = [None]  # TCPU


def wanted() -> bool:
    return _ON


def source_sha(func) -> str:
    return hashlib.sha256(inspect.getsource(func).encode()).hexdigest()


def _rehome(func, module, name: str):
    made = types.FunctionType(
        func.__code__, vars(module), name, func.__defaults__, func.__closure__
    )
    made.__kwdefaults__ = func.__kwdefaults__
    made.__doc__, made.__qualname__ = func.__doc__, name
    return made


def _pinned(cls, name: str, pin: str, label: str):
    """The function ``cls.<name>`` resolves to, if its source has the sha `pin`; else None, named in `MODE`."""
    original = getattr(cls, name, None)
    if original is None:
        MODE[label] = "refused: no such function"
        return None
    got = source_sha(original)
    if got != pin:
        MODE[label] = f"refused: source sha {got[:12]} is not {pin[:12]}"
        return None
    MODE[label] = "ok"
    return original


# -- per write task -------------------------------------------------------------------------------------


def _first(key: str):
    """The task this send worker serves, while it has no `key` yet; else None."""
    task = getattr(_T, "task", None)
    return task if task is not None and key not in task else None


def _event(stream):
    """A timing event recorded on `stream`, or None (a stamp never fails the transfer)."""
    try:
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        return event
    except Exception:  # noqa: BLE001
        return None


def _device_times(task: dict, ready, h2d) -> None:
    """After the transfer's final synchronize: the upload's and the first gathers' device times."""
    try:
        if ready is not None and h2d is not None:
            task["d_h2d_ms"] = round(ready.elapsed_time(h2d), 4)
        g = task.pop("_g0", None)
        if g is not None and g[0] is not None and g[1] is not None:
            task["d_gather0_ms"] = round(g[0].elapsed_time(g[1]), 4)
    except Exception:  # noqa: BLE001
        task.pop("_g0", None)


def _make_staged(first, event, device_times, mono):
    def _execute_staged_transfer(
        self,
        request: dict,
        target: str,
        plan: TransferPlan,
        req_id: ReqId,
        ready_event: torch.cuda.Event,
        *,
        engine=None,
    ) -> bool:
        """One gather/slot/RDMA/READY lifecycle for any supported transfer plan."""
        task_ = first("t_pro_b")  # STAMP
        ev_ready_ = ev_h2d_ = None  # STAMP
        tw_ = None if task_ is None else task_.get("_tw")  # TCPU # STAMP
        landing = request.get("mla_landing")  # Legacy wire key, shared by layouts.
        slot_bytes = self._kv_staging.shape[1]
        if landing is not None:
            if landing.get("layout", TOKEN_UNITS) != plan.wire_layout:
                raise ValueError("KV landing wire layout mismatch")
            slot_bytes = min(slot_bytes, int(landing["slot_bytes"]))
        slots = plan.pack(slot_bytes)
        if task_ is not None:  # STAMP
            task_["t_pro_b"] = mono()  # STAMP
            if tw_ is not None:  # TCPU # STAMP
                tw_.at("t_pro_ns")  # TCPU # STAMP
        stream = self._send_worker_stream()
        stream.wait_event(ready_event)
        if task_ is not None:  # STAMP
            ev_ready_ = event(stream)  # STAMP
        device = self._kv_staging.device
        host = torch.from_numpy(plan.source_units)
        if device.type == "cuda":
            if tw_ is not None:  # TCPU # STAMP
                tw_.at("t_pin_ns")  # TCPU # STAMP
            p0_ = mono()  # STAMP
            host = host.pin_memory()
            if task_ is not None:  # STAMP
                task_["t_pin_ns"] = [p0_, mono()]  # STAMP
                if tw_ is not None:  # TCPU # STAMP
                    tw_.at("t_pin_ns")  # TCPU # STAMP
        try:
            # Keep both host and device indices alive until all queued gathers
            # finish, including upload and notification setup failures.
            with torch.cuda.stream(stream):
                if tw_ is not None:  # TCPU # STAMP
                    tw_.at("t_h2d_ns")  # TCPU # STAMP
                h0_ = mono()  # STAMP
                index = host.to(device, non_blocking=True)
                if task_ is not None:  # STAMP
                    task_["t_h2d_ns"] = [h0_, mono()]  # STAMP
                    ev_h2d_ = event(stream)  # STAMP
                    if tw_ is not None:  # TCPU # STAMP
                        tw_.at("t_h2d_ns")  # TCPU # STAMP
            land = landing is not None and len(slots) >= LANDING_MIN_SLOTS
            if land:
                epoch = int(landing["epoch"])
                notify = make_zmq_path(
                    "tcp", request["notify_host"], request["notify_port"]
                )
            for items in slots:
                credit = None
                if land:
                    if tw_ is not None and "t_credit0_ns" not in task_:  # TCPU # STAMP
                        tw_.at("t_credit0_ns")  # TCPU # STAMP
                    c0_ = mono()  # STAMP
                    credit = self._landing_credits.acquire(
                        target, epoch, LANDING_CREDIT_WAIT_S
                    )
                    if task_ is not None and "t_credit0_ns" not in task_:  # STAMP
                        task_["t_credit0_ns"] = [c0_, mono()]  # STAMP
                        if tw_ is not None:  # TCPU # STAMP
                            tw_.at("t_credit0_ns")  # TCPU # STAMP
                    if credit is None:
                        land = False
                label = "landed-kv" if credit is not None else "staged-kv"
                written = None
                try:
                    destination = (
                        (int(landing["base"]) + credit * int(landing["slot_bytes"]))
                        if credit is not None
                        else None
                    )
                    written = self._write_staging_slot(
                        stream,
                        plan,
                        index,
                        items,
                        destination,
                        target,
                        req_id,
                        label,
                        engine=engine,
                        deadline=request.get("_deadline"),
                    )
                    if written and credit is not None:
                        manifest = request.setdefault("_landed_slots", [])
                        seq = len(manifest)
                        manifest.append(credit)  # Must precede any failing READY send.
                        if tw_ is not None and "t_ready0_ns" not in task_:  # TCPU # STAMP
                            tw_.at("t_ready0_ns")  # TCPU # STAMP
                        r0_ = mono()  # STAMP
                        self._send_on_socket(
                            notify,
                            [
                                MSG_LANDING_READY,
                                msgpack.dumps(
                                    {
                                        "request_id": req_id,
                                        "write_nonce": request.get("write_nonce", 0),
                                        "pp_rank": self.pp_rank,
                                        "seq": seq,
                                        "slot": credit,
                                        "items": plan.ready_items(
                                            items,
                                            request.get("_transfer_dst_offset", 0),
                                        ),
                                    }
                                ),
                            ],
                        )
                        if task_ is not None and "t_ready0_ns" not in task_:  # STAMP
                            task_["t_ready0_ns"] = [r0_, mono()]  # STAMP
                            if tw_ is not None:  # TCPU # STAMP
                                tw_.at("t_ready0_ns")  # TCPU # STAMP
                finally:
                    # Never announced, so the consumer will not return it.
                    if credit is not None and written is None:
                        # Nothing was sent to it: it can be used again.
                        self._landing_credits.release(target, epoch, [credit])
                    elif credit is not None and not written:
                        # The failed write may still land in it.
                        self._landing_credits.quarantine(target, epoch, credit)
                if not written:
                    logger.error(
                        "[PRODUCER] %s transfer failed for req %s", label, req_id
                    )
                    return False
        finally:
            stream.synchronize()
            if task_ is not None:  # STAMP
                device_times(task_, ev_ready_, ev_h2d_)  # STAMP
        return True

    return _execute_staged_transfer


def _make_slot(first, event, mono):
    def _write_staging_slot(
        self,
        stream: torch.cuda.Stream,
        plan: TransferPlan,
        index: torch.Tensor,
        items: list[tuple[int, int, int, int]],
        destination: int | None,
        target: str,
        req_id: ReqId,
        label: str,
        *,
        engine=None,
        deadline: float | None = None,
    ) -> bool | None:
        """Gather ``items`` into a free staging slot, then RDMA the slot.

        ``destination`` is a landing slot address; None writes the units
        straight to their destination pages. The slot goes back to the pool
        once the write returned.

        Returns True once the write completed, False if it failed (it may
        still land: Mooncake does not cancel work it gave up on), and None if
        the transfer deadline had passed, so nothing was sent.
        """
        task_ = first("t_gather0_ns")  # STAMP
        ga_ = gb_ = e0_ = e1_ = None  # STAMP
        tw_ = None if task_ is None else task_.get("_tw")  # TCPU # STAMP
        if self._passed_deadline(deadline, label, req_id):
            return None
        pool_idx = self._kv_staging_slots.acquire()
        try:
            if self._passed_deadline(deadline, label, req_id):
                return None
            staging = self._kv_staging[pool_idx]
            used = 0
            try:
                with torch.cuda.stream(stream):
                    if task_ is not None:  # STAMP
                        if tw_ is not None:  # TCPU # STAMP
                            tw_.at("t_gather0_ns")  # TCPU # STAMP
                        ga_, e0_ = mono(), event(stream)  # STAMP
                    for pos, start, stop, offset in items:
                        region = plan.regions[pos]
                        end = offset + (stop - start) * region.gather.unit_bytes
                        gather_units(
                            self._kv_source_views[region.source_region],
                            index[start:stop],
                            staging[offset:end],
                            region.gather,
                        )
                        used = max(used, end)
                    if task_ is not None:  # STAMP
                        gb_, e1_ = mono(), event(stream)  # STAMP
                        if tw_ is not None:  # TCPU # STAMP
                            tw_.at("t_gather0_ns")  # TCPU # STAMP
            finally:
                stream.synchronize()
                if task_ is not None and gb_ is not None:  # STAMP
                    task_["t_gather0_ns"] = [ga_, gb_, mono()]  # STAMP
                    if tw_ is not None:  # TCPU # STAMP
                        tw_.at("t_gather0_ns")  # TCPU # STAMP
                    task_["_g0"] = (e0_, e1_)  # STAMP
            if destination is None:
                srcs, dsts, sizes = plan.direct_descriptors(
                    items, staging.data_ptr(), self._rdma_chunk_units
                )
            else:
                srcs, dsts, sizes = [staging.data_ptr()], [destination], [used]
            return self._rdma_write(
                target,
                srcs,
                dsts,
                sizes,
                req_id,
                label,
                engine=engine,
                deadline=deadline,
            )
        finally:
            self._kv_staging_slots.release(pool_idx)

    return _write_staging_slot


def _serve(call, request_data):
    """A write task served (the writes record's wrapped `_execute_transfer` / `_serve_write`), with its
    record open on this send worker; its stamps go onto its writes line once it returns."""
    if getattr(_T, "task", None) is not None:
        return call(request_data)
    task = {"sub": _SUBMITTED.pop(id(request_data), None)}
    if _TW[0] is not None:  # TCPU
        task["_tw"] = _TW[0]()  # TCPU
    _T.task = task
    try:
        return call(request_data)
    finally:
        if "_tw" in task:  # TCPU
            task["_tw"].close()  # TCPU
        _T.task = None
        _close(task)


def _close(task: dict) -> None:
    line = task.get("line")
    if line is None:
        return
    got = {}
    if task["sub"] is not None:
        got["t_submit_ns"] = task["sub"]
    if "t_pro_a" in task and "t_pro_b" in task:
        got["t_pro_ns"] = [task["t_pro_a"], task["t_pro_b"]]
    for key in ("t_pin_ns", "t_h2d_ns", "d_h2d_ms", "t_credit0_ns", "t_gather0_ns", "d_gather0_ms", "t_ready0_ns"):
        if key in task:
            got[key] = task[key]
    if "_tw" in task:  # TCPU
        got.update(task["_tw"].fields(got))  # TCPU
    serve = line.get("t_serve_ns")
    if serve:
        got["n_slots_head"] = sum(1 for r in line.get("rdma", ()) if r[1] <= serve[0] + HEAD_NS)
    line.update(got)
    with _LOCK:
        _COUNT["tasks"] += 1
        for key in got:
            _FIELDS[key] = _FIELDS.get(key, 0) + 1
        if serve and len(_SPANS) < SPANS_KEPT:
            _SPANS.append((serve[1] - serve[0]) / 1e6)
        due = task_probe_due(_COUNT["tasks"])
    if due:
        _probe()


def _probe() -> None:
    """The worker's live probe, ``headstamps.<ranks>.<pid>.probe.json`` beside its writes: what was installed,
    how many tasks and steps carry which stamps, the write tasks' serve spans so far. Read by the record's
    pre-warm gate while the server runs (its lines are written only at the worker's exit); written every
    `TASK_PROBE_EVERY` tasks up to `TASK_PROBE_UNTIL`, then rarely (`task_probe_due`), and at `PROBE_AT`'s step
    counts; replaced whole."""
    path = _PROBE[0]
    if path is None:
        return
    with _LOCK:
        spans = sorted(_SPANS)
        got = {
            "pid": os.getpid(), "mono": _mono(), "mode": {k: v for k, v in MODE.items() if k != "_said"},
            "counts": dict(_COUNT), "fields": dict(_FIELDS),
            "serve_ms": [len(spans), spans[len(spans) // 2] if spans else None,
                         spans[min(len(spans) - 1, int(0.9 * len(spans)))] if spans else None],
        }
    try:
        import json

        with open(path + ".tmp", "w") as f:
            json.dump(got, f)
        os.replace(path + ".tmp", path)
    except OSError:
        pass


def _block(call, record, *args, **kwargs):
    """The transfer's entry: the task's prologue starts, and its writes line is taken."""
    task = getattr(_T, "task", None)
    if task is not None and "t_pro_a" not in task:
        if "_tw" in task:  # TCPU
            task["_tw"].at("t_pro_ns")  # TCPU
        task["t_pro_a"] = _mono()
        task["line"] = getattr(record.serving, "line", None)
    return call(*args, **kwargs)


def _install_connector(c, record) -> None:
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

    cls = type(c)
    if _pinned(cls, "_execute_staged_transfer", PIN_STAGED, "_execute_staged_transfer"):
        made = _make_staged(_first, _event, _device_times, _mono)
        c._execute_staged_transfer = types.MethodType(
            _rehome(made, mc, "_execute_staged_transfer"), c
        )
    if _pinned(cls, "_write_staging_slot", PIN_SLOT, "_write_staging_slot"):
        made = _make_slot(_first, _event, _mono)
        c._write_staging_slot = types.MethodType(_rehome(made, mc, "_write_staging_slot"), c)
    executor = c._send_executor
    submit = executor.submit

    def submitted(fn, *args, **kwargs):
        if args and type(args[0]) is dict:
            _SUBMITTED[id(args[0])] = _mono()
        return submit(fn, *args, **kwargs)

    executor.submit = submitted
    for name in ("_execute_transfer", "_serve_write"):
        served = c.__dict__.get(name)  # the writes record's wrapper on the instance
        if served is not None:
            setattr(c, name, functools.partial(_serve, served))
    c._execute_block_transfer = functools.partial(_block, c._execute_block_transfer, record)
    MODE["tasks"] = "ok"


# -- main-thread device waits and RPCs ------------------------------------------------------------------


def _site(frame) -> str:
    path = frame.f_code.co_filename
    cut = path.rfind("/atom/")
    return f"{path[cut + 6:] if cut >= 0 else path}:{frame.f_lineno}"


def _waited(orig, what):
    """`orig`, a device wait, stamped when the worker's main thread makes it."""

    def wait(*args, **kwargs):
        if threading.get_ident() != _MAIN[0]:
            return orig(*args, **kwargs)
        site = _site(sys._getframe(1))
        t0 = _mono()
        got = orig(*args, **kwargs)
        _SYNCS.append([site, what(args), t0, _mono()])
        return got

    return functools.update_wrapper(wait, orig)


def _install_syncs() -> None:
    import torch

    from atom.distributed import pp_ipc

    torch.cuda.Event.synchronize = _waited(
        torch.cuda.Event.synchronize, lambda a: f"event:{id(a[0]):x}"
    )
    torch.cuda.Stream.synchronize = _waited(
        torch.cuda.Stream.synchronize, lambda a: f"stream:{getattr(a[0], 'stream_id', '?')}"
    )
    torch.cuda.synchronize = _waited(torch.cuda.synchronize, lambda a: "device")
    pp_ipc._recv_obj = _waited(pp_ipc._recv_obj, lambda a: "ipc-meta")
    MODE["syncs"] = "ok"


def _rpc(method, t0, t1) -> None:
    """In the `get_func` replica, once the RPC is decoded."""
    t2 = _mono()
    if method in RPC_KEYS:
        _RPC.append([method, t0, t1, t2])
    else:
        _IDLE[0] += 1
        _IDLE[1] += t2 - t0


def _make_get_func(rpc, mono):
    def get_func(self):
        t0_ = mono()  # STAMP
        method_name, *args = self.rpc_broadcast_mq.dequeue()
        t1_ = mono()  # STAMP
        decoded_ = self._block_table_decoder.decode_rpc(method_name, args)  # STAMP
        rpc(method_name, t0_, t1_)  # STAMP
        return method_name, decoded_  # STAMP

    return get_func


def _install_get_func() -> None:
    from atom.model_engine import async_proc as ap

    if _pinned(ap.AsyncIOProc, "get_func", PIN_GET_FUNC, "get_func"):
        ap.AsyncIOProc.get_func = _rehome(_make_get_func(_rpc, _mono), ap, "get_func")


def drain() -> dict:
    """The step line's head-phase fields since the line before, emptied; ``hs_mode`` on the first."""
    got: dict = {}
    if _SYNCS:
        got["syncs"] = _SYNCS[:]
        _SYNCS.clear()
    if _RPC:
        got["rpc"] = _RPC[:]
        _RPC.clear()
    if _IDLE[0]:
        got["rpc_idle"] = [_IDLE[0], round(_IDLE[1] / 1e6, 3)]
        _IDLE[0] = _IDLE[1] = 0
    if MODE.get("_said") is None:
        MODE["_said"] = True
        got["hs_mode"] = {k: v for k, v in MODE.items() if k != "_said"}
    with _LOCK:
        _COUNT["steps"] += 1
        _COUNT["steps_rpc"] += "rpc" in got
        _COUNT["steps_syncs"] += "syncs" in got
        _COUNT["syncs"] += len(got.get("syncs", ()))
        due = _COUNT["steps"] in PROBE_AT
    if due:
        _probe()
    return got


def _install_step_lines(runner) -> None:
    step_stamps = runner.step_stamps

    def stamped():
        stamps, window = step_stamps()
        stamps.update(drain())
        return stamps, window

    runner.step_stamps = stamped


def _after_allocate(runner) -> None:
    """Once the KV connector exists: everything, on a recording Mooncake producer only."""
    record = getattr(runner, "_writes", None)
    c = None if record is None else record.connector
    if c is None or not getattr(c, "is_producer", False):
        return
    _MAIN[0] = threading.get_ident()
    ranks = (f"pp{c.pp_rank}." if c.pp_rank else "") + f"dp{c.dp_rank}.tp{c.tp_rank}"
    _PROBE[0] = os.path.join(os.path.dirname(record.file.name), f"headstamps.{ranks}.{os.getpid()}.probe.json")
    if os.environ.get("COMPASS_PARITY_TCPU") == "1":  # TCPU
        from atom.compass.parity import tcpustamps  # TCPU
        _TW[0] = tcpustamps.worker()  # TCPU
    _install_connector(c, record)
    _install_syncs()
    _install_get_func()
    _install_step_lines(runner)
    _probe()


def install(runner) -> None:
    """Under `ENV`, from the recording runner's construction: its `allocate_kv_cache` installs the rest
    once the connector is built (a decode worker, a consumer, installs nothing)."""
    if not _ON:
        return
    allocate = runner.allocate_kv_cache

    def allocate_kv_cache(num_kvcache_blocks):
        reply = allocate(num_kvcache_blocks)
        _after_allocate(runner)
        return reply

    runner.allocate_kv_cache = allocate_kv_cache
