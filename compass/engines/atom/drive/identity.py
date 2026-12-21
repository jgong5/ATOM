# SPDX-License-Identifier: MIT
"""run.json's identity: what a command records about the run it made, so that a
consumer can tell two runs' source, host, device and stack apart and refuse a
mix of them.

The device and the stack are recorded as a machine spec states them: each GPU's
name and arch, the cards' one PTL state, and ROCm's version, aiter's commit,
RCCL's version and torch's. Each GPU also names its card's PCI bus, which no
key or fit reads; a cost report names by it the cards each DP rank ran on.

It holds no workload: no command starts the client, and which requests a server
served is read from its step record.
"""

import json
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

from compass.cost.artifacts.provenance import git_tree_root, module_root
from compass.cost.node import GpuRefusal, _device, _ptl, _stack, smi
from compass.engines.atom.run import host_key_of
from compass.engines.atom.run.step_grid import keyed_of

FORMAT_VERSION = 2
#: Seconds between the readings `ptl_changes` takes.
PTL_POLL_S = 1.0


def identity(
    engine_file: Path, model: str, argv: Sequence[str], gpus: tuple[int, ...] = ()
) -> dict:
    """The identity entries of run.json for a command line `argv` serving the
    model `model` names, on `gpus`, which is empty for a command that uses no
    GPU. `engine_file` is the `dp<r>.engine.json` the run's engine wrote, so a
    command calls this once its server stops."""
    engine = json.loads(Path(engine_file).read_text())
    keyed = keyed_of(engine)
    return {
        "format_version": FORMAT_VERSION,
        "argv": list(argv),
        "source": git_tree_root("atom", module_root("atom")).as_json(),
        "host_key": host_key_of(model, keyed),
        "device": _device(gpus),
        "ptl": _ptl(gpus),
        "stack": _stack(),
        "profiled": False,  # a command that profiles ops sets it
    }


@contextmanager
def ptl_changes(gpus: tuple[int, ...], ready: Path):
    """A list naming each change of `gpus`' PTL state, read every `PTL_POLL_S`
    from when the file `ready` exists and once more as the block ends, as
    {"at": its UTC time, "from": a state, "to": a state}; cards that disagree
    read as ``mixed``. A reading that failed raises as the block ends."""
    changes, failed, stop = [], [], threading.Event()

    def read(buses):
        try:
            return _ptl(gpus, buses)
        except GpuRefusal:
            return "mixed"

    def watch():
        try:
            while not ready.exists():
                if stop.wait(PTL_POLL_S):
                    return
            buses = json.loads(smi("--showbus", "--json"))
            last, stopping = read(buses), False
            while not stopping:
                stopping = stop.wait(PTL_POLL_S)
                if (now := read(buses)) != last:
                    at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    changes.append({"at": at, "from": last, "to": now})
                    last = now
        except Exception as error:  # noqa: BLE001 - raised as the block ends
            failed.append(error)

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield changes
    finally:
        stop.set()
        thread.join()
    if failed:
        raise failed[0]


@contextmanager
def phase(phases: dict, name: str):
    """Record the start and, once it ends, the end of the phase `name` in
    `phases`, each in wall and monotonic seconds."""
    edges = phases[name] = {"start": _now()}
    yield
    edges["end"] = _now()


def _now() -> dict:
    return {"wall": time.time(), "monotonic": time.monotonic()}


def clock_ns() -> list[int]:
    """This host's wall clock and monotonic nanoseconds, read together: the
    pair that places a wall clock time on the clock a step record reads."""
    return [time.time_ns(), time.monotonic_ns()]
