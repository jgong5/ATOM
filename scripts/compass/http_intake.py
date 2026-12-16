# SPDX-License-Identifier: MIT
"""Fit the API server event loop's charge per HTTP request from real requests.

    python3 scripts/compass/http_intake.py serve STAMPS API_SERVER_ARGS...
    python3 scripts/compass/http_intake.py fit STAMPS [N [PER_BYTE_S]]
    python3 scripts/compass/http_intake.py floor STAMPS ARRIVALS
    python3 scripts/compass/http_intake.py idle STAMPS [PER_BYTE_S]
    python3 scripts/compass/http_intake.py lone STAMPS [PASSES]
    python3 scripts/compass/http_intake.py hops STAMPS HANDOFF ARRIVALS [STEPS]
    python3 scripts/compass/http_intake.py pd STAMPS [STEPS]

`serve` runs `atom.entrypoints.openai.api_server` as ``python3 -m`` does and
appends ``<end ns> <thread id> body|tmpl|app|prep|send|out|head <start ns> <size>`` to STAMPS for
each request body first read (`Request.body`), chat template rendered
(`apply_chat_template`) and HTTP request handed to the ASGI app
(`Starlette.__call__`, size 0); `cctraces_sim.sh` runs it when HTTP_INTAKE is set.
`prep` is a tokenizer pool job (`InputOutputProcessor.preprocess_fanout`) and `send`
a request handed to the engine (`CoreManager.add_request`), `out` an engine
output its output thread took in (`CoreManager._mark_seq_prefill_complete` per
streamed output, `_deliver_terminal_output` per finished sequence, not the
former's call from `_release_terminal_seq` for the same row) and `head` an
SSE response's head sent to the client, all size 0. Every process the server
spawns stamps into STAMPS too: `kvsend`, a Mooncake KV write request sent
(`MooncakeConnector._send_on_socket`), and `kvrecv`, one the prefill's listener
received, both size 0. While it serves, the lines go to a file in the temp
directory, which ``STAMPS.<pid>.local`` names, and at its stop, its exit or a
SIGTERM, they are appended to STAMPS: on NFS a line written right after another
waits for the first's round trip, inside the stage it stamps, so a temp
directory on NFS or CIFS refuses. Every other verb refuses STAMPS while such a
file names lines not yet appended; the server that died first left them there.

`floor` reads the transport from client send to ASGI app call off a server
`serve` ran and the parity workload's real-run ARRIVALS
(`atom.compass.parity.traffic`), sent one request in flight: a gap longer than
any request. Prints the median, p10 and p90 in seconds, N and both sha256s as JSON.
`idle` reads the same run's intake on a loop with no other: the event loop's time
from each ASGI app call to its pool job's start and from the job's end to its
engine send, less PER_BYTE_S (default 0) per body byte. Prints the
median as `idle_s`, p10, p90, PER_BYTE_S, N and the sha256 as JSON.
`lone` reads the same loop time off a run of lone requests sent in PASSES
passes (default 1) of as many requests each, in order: each pass's per-byte
rate is the Theil-Sen slope of its requests' loop time on their body bytes.
Prints the median over passes as `per_byte_s`, p10, p90, each pass's rate, N,
bytes and the sha256 as JSON.
`hops` reads three hops off a parity workload run, the server run with
``ATOM_COMPASS_PARITY_RECORD`` set so its engine writes HANDOFF
(``dp0.handoff.jsonl``): ``request``, each engine send's return to the engine
input thread's receipt, from request 1 on, as request 0 (sent alone, or the
long one) finds the engine idle; ``output``, each engine output's put on the engine's
output queue to the server's output thread taking it in; ``stream``, each SSE
head sent to the client reading it (ARRIVALS' ``admitted_ns``), paired on the head's send
call and timed from its return, a head the client read first left out. Prints each hop's median, p10,
p90 and N, and the three inputs' sha256, as JSON. With STEPS, the engine's step
record (``dp0.jsonl``), it adds ``request_forward``, the request hop over the
receipts inside a forward, and the record's sha256.
`pd` reads a prefill and a decode server's shared STAMPS (`parity_pd.sh` with
HTTP_INTAKE): ``kv_write_req``, each write request's send call on decode to prefill's
receipt, its median, p10, p90 and N, and the sha256, as JSON. With STEPS, prefill's
step record (``dp0.jsonl``), it adds the same by prefill's state at each receipt
(``by_state``): ``idle`` between forwards, ``forward`` inside one, split into
``launch``, inside its kernel launches, and ``outside`` them; and the record's
sha256. Several runs pool as their STAMPS and their STEPS each concatenated.

`fit` reads a burst of N first-turn requests (default 256), which the loop takes
in one at a time: each gap between template starts is the next request's
``fixed_s + body bytes x per_byte_s``. Some gaps also hold tens of milliseconds
of other loop work, so `per_byte_s` is the Theil-Sen slope and `fixed_s` keeps
the burst's span; least squares on the starts swings the slope's sign between
bursts. With PER_BYTE_S, that is the slope, and `fixed_s` keeps the span at
it. Prints the terms, a gap's rms residual, N, bytes and sha256 as JSON.
"""

import atexit
import codecs
import contextlib
import fcntl
import functools
import glob
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
import runpy
import shutil
import signal
import sys
import tempfile
import threading
import time
from multiprocessing import spawn
from pathlib import Path

import numpy as np


def serve(stamps: str, args: list[str]) -> None:
    install(stamps)
    sys.argv[1:], sys.path[0] = args, os.getcwd()
    main = "atom.entrypoints.openai.api_server"
    runpy.run_module(main, run_name="__main__", alter_sys=True)


def install(stamps: str, local: str | None = None) -> None:
    """Stamp into `stamps` in this process and every process it spawns, each
    line into `local` as it is written. With no `local`, a new file in the
    temp directory (`_local_dir`), which ``<stamps>.<pid>.local`` names until
    this process's stop, its exit or a SIGTERM, appends its lines to `stamps`.
    uvicorn takes a SIGTERM while it serves and raises it again once it has
    stopped, after putting back the handler it found, which by default ends
    the process before any exit handler runs."""
    stamps = os.path.abspath(stamps)
    if local is None:
        fd, local = tempfile.mkstemp(
            prefix="http_intake.", suffix=".stamps", dir=_local_dir()
        )
        os.close(fd)
        named = f"{stamps}.{os.getpid()}.local"
        Path(named).write_text(f"{local}\n")
        atexit.register(_append, local, stamps, named)
        previous = signal.getsignal(signal.SIGTERM)
        main = threading.current_thread() is threading.main_thread()
        if main and previous not in (signal.SIG_IGN, None):
            stop = functools.partial(_stopped, previous, local, stamps, named)
            signal.signal(signal.SIGTERM, stop)
    out = open(local, "a", buffering=1)  # noqa: SIM115

    def stamp(kind: str, start: int, size: int) -> None:
        now, thread = time.monotonic_ns(), threading.get_ident()
        out.write(f"{now} {thread} {kind} {start} {size}\n")

    def requests(module) -> None:
        read = module.Request.body

        async def body(self):
            cached, start = hasattr(self, "_body"), time.monotonic_ns()
            got = await read(self)
            if not cached:
                stamp("body", start, len(got))
            return got

        module.Request.body = body

    def encoders(module) -> None:
        render = module.apply_chat_template

        def apply_chat_template(*a, **k):
            start = time.monotonic_ns()
            got = render(*a, **k)
            stamp("tmpl", start, len(got))
            return got

        module.apply_chat_template = apply_chat_template

    def apps(module) -> None:
        call = module.Starlette.__call__

        async def __call__(self, scope, receive, send):
            if scope["type"] == "http":
                stamp("app", time.monotonic_ns(), 0)
                send = heads(send)
            await call(self, scope, receive, send)

        module.Starlette.__call__ = __call__

    def heads(send):
        async def sent(message):
            start = time.monotonic_ns()
            await send(message)
            if message["type"] == "http.response.start":
                kind = dict(message.get("headers", [])).get(b"content-type", b"")
                if kind.startswith(b"text/event-stream"):
                    stamp("head", start, 0)

        return sent

    def stamped(owner: str, **kinds: str):
        def timed(call, kind: str):
            def timed(*a, **k):
                start = time.monotonic_ns()
                got = call(*a, **k)
                stamp(kind, start, 0)
                return got

            return timed

        def patch(module) -> None:
            cls = getattr(module, owner)
            for name, kind in kinds.items():
                setattr(cls, name, timed(getattr(cls, name), kind))

        return patch

    def outputs(module) -> None:
        cls, releasing = module.CoreManager, threading.local()
        mark = cls._mark_seq_prefill_complete
        release = getattr(cls, "_release_terminal_seq", None)
        stamped(
            "CoreManager",
            add_request="send",
            _mark_seq_prefill_complete="out",
            _deliver_terminal_output="out",
        )(module)
        if release is None:
            return
        marked = cls._mark_seq_prefill_complete

        # A finished sequence's release calls `_mark_seq_prefill_complete`
        # again, for the row `_deliver_terminal_output` stamped: that call
        # stamps nothing, or each finished row would count twice in `hops`.
        def _mark_seq_prefill_complete(self, seq_id):
            on = getattr(releasing, "on", False)
            return (mark if on else marked)(self, seq_id)

        def _release_terminal_seq(self, seq):
            releasing.on = True
            try:
                return release(self, seq)
            finally:
                releasing.on = False

        cls._mark_seq_prefill_complete = _mark_seq_prefill_complete
        cls._release_terminal_seq = _release_terminal_seq

    def mooncake(module) -> None:
        cls, kind = module.MooncakeConnector, module.MSG_WRITE_REQUEST
        send, open_socket = cls._send_on_socket, module.zmq_socket_ctx

        def _send_on_socket(self, addr, parts, *a, **k):
            start = time.monotonic_ns()
            send(self, addr, parts, *a, **k)
            if parts[0] == kind:
                stamp("kvsend", start, 0)

        class Received:
            def __init__(self, sock):
                self.sock = sock

            def __getattr__(self, name):
                return getattr(self.sock, name)

            def recv_multipart(self, *a, **k):
                parts = self.sock.recv_multipart(*a, **k)
                if parts[1:2] == [kind]:
                    stamp("kvrecv", time.monotonic_ns(), 0)
                return parts

        @contextlib.contextmanager
        def zmq_socket_ctx(*a, **k):
            with open_socket(*a, **k) as sock:
                yield Received(sock)

        cls._send_on_socket, module.zmq_socket_ctx = _send_on_socket, zmq_socket_ctx

    # Each module is patched once it has run, before anything imports from it.
    patches = {
        "starlette.requests": requests,
        "starlette.applications": apps,
        "atom.entrypoints.openai.chat_encoders": encoders,
        "atom.model_engine.llm_engine": stamped(
            "InputOutputProcessor", preprocess_fanout="prep"
        ),
        "atom.model_engine.engine_core_mgr": outputs,
        "atom.kv_transfer.disaggregation.mooncake.mooncake_connector": mooncake,
    }

    class Patcher(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in patches:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            run = spec.loader.exec_module
            spec.loader.exec_module = lambda m: (run(m), patches[name](m))
            return spec

    sys.meta_path.insert(0, Patcher())
    # A spawned process installs this before it runs anything else.
    line, here = spawn.get_command_line, os.path.dirname(os.path.abspath(__file__))

    def get_command_line(**kwds) -> list[str]:
        argv = line(**kwds)
        i = argv.index("-c") + 1
        argv[i] = (
            f"import sys; sys.path.insert(0, {here!r}); import http_intake; "
            f"http_intake.install({stamps!r}, {local!r}); {argv[i]}"
        )
        return argv

    spawn.get_command_line = get_command_line


def _append(local: str, stamps: str, named: str) -> None:
    """Append the lines in `local` to `stamps` under an exclusive lock, so that
    no other server's lines land inside one, then remove `local` and the file
    `named` that names it; once only."""
    if not os.path.exists(named):
        return
    with open(local, "rb") as lines, open(stamps, "ab") as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        shutil.copyfileobj(lines, out)
        out.flush()
    os.remove(named)
    os.remove(local)


def _stopped(previous, local: str, stamps: str, named: str, signum, frame) -> None:
    """A SIGTERM: append the lines (`_append`), then `previous` takes it, the
    default delivered again so that the process ends of the signal."""
    try:
        _append(local, stamps, named)
    finally:
        signal.signal(signum, previous)
        if callable(previous):
            previous(signum, frame)
        else:
            os.kill(os.getpid(), signum)


#: The mount table `_local_dir` reads, and the file systems it refuses.
MOUNTINFO, NETWORK_FS = "/proc/self/mountinfo", ("nfs", "nfs4", "cifs", "smb3")


def _local_dir() -> str:
    """The temp directory, refused when `MOUNTINFO` puts it, or the upper
    directory of the overlay holding it, on a network file system: a line
    written there right after another waits for the first's round trip."""
    where = os.path.realpath(tempfile.gettempdir())
    point, fs, source, options = _mount(where)
    upper = dict(o.partition("=")[::2] for o in options.split(",")).get("upperdir")
    if fs not in NETWORK_FS and upper and _mount(upper)[0] != point:
        _, fs, source, _ = _mount(upper)
    if fs in NETWORK_FS:
        raise SystemExit(
            f"the stamp lines' temp directory {where} is on {fs} ({source}), where "
            "a line written right after another waits for the first's round trip; "
            "set TMPDIR to a directory on this host's own disk or a tmpfs"
        )
    return where


def _mount(path: str) -> tuple[str, str, str, str]:
    """The mount point, file system, source and options of the mount
    `MOUNTINFO` lists as holding `path`."""
    held = ("", "", "", "")
    with open(MOUNTINFO) as table:
        for line in table:
            left, _, right = line.partition(" - ")
            point = codecs.decode(left.split()[4], "unicode_escape")
            fs, source, options = (right.split() + ["", "", ""])[:3]
            inside = path == point or path.startswith(point.rstrip("/") + "/")
            if inside and len(point) >= len(held[0]):
                held = (point, fs, source, options)
    return held


def unstopped(stamps: str) -> None:
    """Refuse `stamps` while a ``<stamps>.<pid>.local`` names lines a server
    stamping into it has not appended: one that did not exit."""
    named = sorted(glob.glob(f"{glob.escape(stamps)}.*.local"))
    if named:
        raise SystemExit(
            f"{stamps}: the server that stamped into it did not exit, so its lines "
            f"are not in it; {named[0]} names the file that holds them, "
            f"{Path(named[0]).read_text().strip()}"
        )


def fit(stamps: str, n: int = 256, per_byte: float | None = None) -> dict:
    data = Path(stamps).read_bytes()
    rows = [line.split() for line in data.decode().splitlines()]
    reads = sorted((int(r[0]), int(r[3]), int(r[4])) for r in rows if r[2] == "body")
    t0 = min(start for _, start, _ in reads)
    sizes = [size for *_, size in reads[:n]]
    starts = sorted(int(r[3]) for r in rows if r[2] == "tmpl" and int(r[3]) >= t0)
    starts = starts[:n]
    if min(len(sizes), len(starts)) < n:
        raise SystemExit(
            f"{stamps}: {len(sizes)} bodies and {len(starts)} templates, not {n}"
        )
    gaps, nbytes = np.diff(starts) / 1e9, np.array(sizes[1:])
    if per_byte is None:
        per_byte = _theil_sen(nbytes, gaps)
    fixed = gaps.mean() - per_byte * nbytes.mean()
    return {
        "fixed_s": float(fixed),
        "per_byte_s": float(per_byte),
        "rms_s": float(np.sqrt(np.mean((fixed + per_byte * nbytes - gaps) ** 2))),
        "requests": n,
        "bytes": sum(sizes),
        "record": f"sha256:{hashlib.sha256(data).hexdigest()}",
    }


def floor(stamps: str, arrivals: str) -> dict:
    data, sent_data = Path(stamps).read_bytes(), Path(arrivals).read_bytes()
    rows = [line.split() for line in data.decode().splitlines()]
    calls = sorted(int(r[3]) for r in rows if r[2] == "app")
    sent = sorted(json.loads(sent_data)["sent_ns"])
    # One request in flight: each call falls between its send and the next.
    if len(calls) != len(sent) or not all(
        s < c < nxt for s, c, nxt in zip(sent, calls, sent[1:] + [float("inf")])
    ):
        raise SystemExit(
            f"{stamps}: {len(calls)} app calls, not one after each of {len(sent)} sends"
        )
    p10, median, p90 = np.percentile((np.array(calls) - sent) / 1e9, [10, 50, 90])
    return {
        "median_s": float(median),
        "p10_s": float(p10),
        "p90_s": float(p90),
        "requests": len(sent),
        "record": f"sha256:{hashlib.sha256(data).hexdigest()}",
        "arrivals": f"sha256:{hashlib.sha256(sent_data).hexdigest()}",
    }


def _alone(stamps: str) -> tuple[bytes, np.ndarray, np.ndarray]:
    """The stamp file, and each lone request's loop time in seconds and body
    bytes, in order: from its ASGI app call to its pool job's start and from
    the job's end to its engine send."""
    data = Path(stamps).read_bytes()
    rows = [line.split() for line in data.decode().splitlines()]
    calls = sorted(int(r[3]) for r in rows if r[2] == "app")
    jobs = sorted((int(r[3]), int(r[0])) for r in rows if r[2] == "prep")
    sends = sorted(int(r[0]) for r in rows if r[2] == "send")
    # One request at a time: its pool job and engine send come before the next call.
    after = calls[1:] + [float("inf")]
    if not len(calls) == len(jobs) == len(sends) or not all(
        c < j < e < s < nxt for c, (j, e), s, nxt in zip(calls, jobs, sends, after)
    ):
        raise SystemExit(
            f"{stamps}: {len(jobs)} pool jobs and {len(sends)} engine sends, "
            f"not one each after each of {len(calls)} app calls"
        )
    nbytes = [
        sum(int(r[4]) for r in rows if r[2] == "body" and c < int(r[3]) < j)
        for c, (j, _) in zip(calls, jobs)
    ]
    loop = [j - c + s - e for c, (j, e), s in zip(calls, jobs, sends)]
    return data, np.array(loop) / 1e9, np.array(nbytes)


def _theil_sen(nbytes: np.ndarray, took: np.ndarray) -> float:
    """The median slope of `took` on `nbytes` over pairs of unequal sizes."""
    i, j = np.triu_indices(len(took), 1)
    pair = nbytes[i] != nbytes[j]
    return float(np.median((took[j] - took[i])[pair] / (nbytes[j] - nbytes[i])[pair]))


def idle(stamps: str, per_byte: float = 0.0) -> dict:
    data, loop, nbytes = _alone(stamps)
    took = loop - per_byte * nbytes
    p10, median, p90 = np.percentile(took, [10, 50, 90])
    return {
        "idle_s": float(median),
        "p10_s": float(p10),
        "p90_s": float(p90),
        "per_byte_s": per_byte,
        "requests": len(loop),
        "record": f"sha256:{hashlib.sha256(data).hexdigest()}",
    }


def lone(stamps: str, passes: int = 1) -> dict:
    data, loop, nbytes = _alone(stamps)
    if passes < 1 or len(loop) % passes:
        raise SystemExit(f"{stamps}: {len(loop)} lone requests, not {passes} passes")
    n = len(loop) // passes
    slopes = [
        _theil_sen(nbytes[k * n : (k + 1) * n], loop[k * n : (k + 1) * n])
        for k in range(passes)
    ]
    p10, median, p90 = np.percentile(slopes, [10, 50, 90])
    return {
        "per_byte_s": float(median),
        "p10_s": float(p10),
        "p90_s": float(p90),
        "passes": slopes,
        "requests": len(loop),
        "bytes": int(nbytes.sum()),
        "record": f"sha256:{hashlib.sha256(data).hexdigest()}",
    }


def _hop(sent, got, name: str, alone: bool = True, returned=None) -> dict:
    """Message k's ``got[k] - sent[k]``, in order; with `alone`, no message
    is sent before the one ahead of it arrives; with `returned`, each send
    call's return, message k is timed from it, and left out when it arrived
    first."""
    sent, got = sorted(sent), sorted(got)
    after = sent[1:] + [float("inf")] if alone else [float("inf")] * len(sent)
    if len(got) != len(sent) or not all(
        s < g < nxt for s, g, nxt in zip(sent, got, after)
    ):
        raise SystemExit(
            f"{name}: {len(got)} arrivals, not one after each of {len(sent)} sends"
        )
    took = np.array(got) - sorted(sent if returned is None else returned)
    took = took[took > 0]
    p10, median, p90 = np.percentile(took / 1e9, [10, 50, 90])
    return {"median_s": median, "p10_s": p10, "p90_s": p90, "messages": len(took)}


def hops(stamps: str, handoff: str, arrivals: str, steps: str | None = None) -> dict:
    data, handoff_data = Path(stamps).read_bytes(), Path(handoff).read_bytes()
    sent_data = Path(arrivals).read_bytes()
    rows = [line.split() for line in data.decode().splitlines()]
    sends = [int(r[0]) for r in rows if r[2] == "send"]
    outs = [int(r[3]) for r in rows if r[2] == "out"]
    heads = [int(r[0]) for r in rows if r[2] == "head"]
    head_calls = [int(r[3]) for r in rows if r[2] == "head"]
    lines = [json.loads(line) for line in handoff_data.decode().splitlines()]
    recvs = [h["t_recv_ns"] for h in lines if "t_recv_ns" in h]
    # Outputs put from the first request on, each timed from its put: the
    # engine's send stamp is its output thread's next get, which can trail the
    # server's receipt. The server stamps each of a message's rows, and the
    # message arrived with its first.
    first = min(sends, default=0)
    put = sorted((h["t_out_put_ns"], h["rows"]) for h in lines if "rows" in h)
    put = [(t, n) for t, n in put if t > first]
    outs = sorted(t for t in outs if t > first)
    starts = np.cumsum([0] + [n for _, n in put])
    if starts[-1] != len(outs):
        raise SystemExit(
            f"output: {len(outs)} rows taken in, not the {starts[-1]} sent"
        )
    got = [outs[i] for i in starts[:-1]]
    admitted = json.loads(sent_data)["admitted_ns"]
    sent, recvs = sorted(sends)[1:], sorted(recvs)[1:]
    out = {
        "request": _hop(sent, recvs, "request"),
        "output": _hop([t for t, _ in put], got, "output", alone=False),
        "stream": _hop(head_calls, admitted, "stream", returned=heads),
        "record": f"sha256:{hashlib.sha256(data).hexdigest()}",
        "handoff": f"sha256:{hashlib.sha256(handoff_data).hexdigest()}",
        "arrivals": f"sha256:{hashlib.sha256(sent_data).hexdigest()}",
    }
    if steps is None:
        return out
    # A receipt between forwards waits on the step loop's GIL.
    steps_data = Path(steps).read_bytes()
    lines = [json.loads(line) for line in steps_data.decode().splitlines()]
    fw = np.array(sorted((s["t_enter_ns"], s["t_exit_ns"]) for s in lines))
    got = np.array(recvs)
    i = np.searchsorted(fw[:, 0], got, "right") - 1
    inside = (i >= 0) & (got <= fw[i, 1])
    out["request_forward"] = _hop(
        np.array(sent)[inside].tolist(), got[inside].tolist(), "request_forward"
    )
    out["steps"] = f"sha256:{hashlib.sha256(steps_data).hexdigest()}"
    return out


def pd(stamps: str, steps: str | None = None) -> dict:
    data = Path(stamps).read_bytes()
    rows = [line.split() for line in data.decode().splitlines()]
    # One decode rank writes to one prefill rank on one connection, which
    # delivers in order. Timed from the send call's start: its thread can
    # take the GIL back after prefill took the request in.
    sent = [int(r[3]) for r in rows if r[2] == "kvsend"]
    got = [int(r[0]) for r in rows if r[2] == "kvrecv"]
    out = {
        "kv_write_req": _hop(sent, got, "kv_write_req", alone=False),
        "record": f"sha256:{hashlib.sha256(data).hexdigest()}",
    }
    if steps is None:
        return out
    # Each receipt by prefill's state then: between forwards, or inside a
    # forward, and there inside its kernel launches or outside them.
    steps_data = Path(steps).read_bytes()
    lines = [json.loads(line) for line in steps_data.decode().splitlines()]
    fw = [(s["t_enter_ns"], s["t_exit_ns"], *s["t_launch_ns"]) for s in lines]
    by: dict[str, tuple[list, list]] = {}
    for s, g in zip(sorted(sent), sorted(got)):
        states = ["idle"]
        for enter, exit_, l0, l1 in fw:
            if enter <= g <= exit_:
                states = ["forward", "launch" if l0 <= g <= l1 else "outside"]
        for state in states:
            by.setdefault(state, ([], []))[0].append(s)
            by[state][1].append(g)
    out["by_state"] = {k: _hop(*v, k, alone=False) for k, v in sorted(by.items())}
    out["steps"] = f"sha256:{hashlib.sha256(steps_data).hexdigest()}"
    return out


if __name__ == "__main__":
    verb, stamps, *rest = sys.argv[1:]
    if verb != "serve":
        unstopped(stamps)
    if verb == "serve":
        serve(stamps, rest)
    elif verb == "floor":
        print(json.dumps(floor(stamps, *rest)))
    elif verb == "idle":
        print(json.dumps(idle(stamps, *map(float, rest))))
    elif verb == "lone":
        print(json.dumps(lone(stamps, *map(int, rest))))
    elif verb == "hops":
        print(json.dumps(hops(stamps, *rest)))
    elif verb == "pd":
        print(json.dumps(pd(stamps, *rest)))
    else:
        n, *per_byte = rest or ["256"]
        print(json.dumps(fit(stamps, int(n), *map(float, per_byte))))
