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
import os
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

import torch

from atom.compass.artifacts.keys import NO_PTL
from atom.compass.artifacts.provenance import _run, git_tree_root, module_root
from atom.compass.drive.gpu import GpuRefusal, smi
from atom.compass.run import api_server_count_of, host_key_of
from atom.compass.run.step_grid import keyed_of

FORMAT_VERSION = 2
#: rocm-smi's series is this brand and then the model a machine spec names.
BRAND = "AMD Instinct "
#: The model a machine spec names for each PCI device id (rocm-smi's model),
#: for a card whose series is not the brand and a model.
MODELS = {"0x75a3": "MI355X", "0x75c7": "MI455X"}
#: The hex digits of aiter's commit a machine spec pins; git's own default
#: follows the checkout's object count, and a shallow clone reads fewer.
AITER_ABBREV = 9
#: Where a card's PCI device is, by bus; `/sys/class/drm/card<n>/device` links here.
PCI = "/sys/bus/pci/devices"
#: run.json's entry naming each change of its cards' PTL state while the
#: command served (`ptl_changes`); a run whose cards changed none has none.
PTL_CHANGES = "ptl_changes"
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
    # ATOM's arguments, after the command's own and its ``--``.
    atom_args = argv[len(argv) - argv[::-1].index("--") :] if "--" in argv else argv
    return {
        "format_version": FORMAT_VERSION,
        "argv": list(argv),
        "source": git_tree_root("atom", module_root("atom")).as_json(),
        "host_key": host_key_of(model, keyed, api_server_count_of(atom_args)),
        "device": _device(gpus),
        "ptl": _ptl(gpus),
        "stack": _stack(),
        "profiled": False,  # a command that profiles ops sets it
    }


def _stack() -> dict:
    """The stack this process runs, as a machine spec pins it: ROCm's version,
    aiter's commit, RCCL's version and torch's. It needs no engine, so a
    command can read it before it starts one."""
    rocm = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / ".info" / "version"
    return {
        "rocm": rocm.read_text().strip(),
        "aiter": _commit(module_root("aiter")),
        "rccl": ".".join(map(str, torch.cuda.nccl.version())),
        "torch": torch.__version__,
    }


def _device(gpus: tuple[int, ...]) -> list[dict]:
    """Each GPU's index, and its name and arch as a machine spec states them,
    from rocm-smi's series and gfx version, or `MODELS` when the series is not
    the brand and a model; a GPU it does not list or a model `MODELS` lacks
    refuses. Each also names its card's PCI bus as rocm-smi's bus listing
    names it, in the lower case of its sysfs directory."""
    if not gpus:
        return []
    cards = json.loads(smi("--showproductname", "--json"))
    missing = [gpu for gpu in gpus if f"card{gpu}" not in cards]
    if missing:
        raise GpuRefusal(f"rocm-smi lists no GPU {missing}; it lists {list(cards)}")
    buses = json.loads(smi("--showbus", "--json"))
    return [
        {
            "index": gpu,
            "name": _model(gpu, cards[f"card{gpu}"]),
            "arch": cards[f"card{gpu}"]["GFX Version"],
            "bus": buses[f"card{gpu}"]["PCI Bus"].lower(),
        }
        for gpu in gpus
    ]


def _ptl(gpus: tuple[int, ...], buses=None) -> str:
    """The PTL state of `gpus`' cards, each read from `ptl_enable` under its
    PCI device, as `buses`, rocm-smi's bus listing, names it, read when not
    given, and `NO_PTL` for a card with no `ptl` directory; cards that disagree
    refuse, naming each."""
    buses = buses or (json.loads(smi("--showbus", "--json")) if gpus else {})
    read = {}
    for gpu in gpus:
        ptl = Path(PCI) / buses[f"card{gpu}"]["PCI Bus"].lower() / "ptl"
        read[gpu] = (ptl / "ptl_enable").read_text().strip() if ptl.is_dir() else NO_PTL
    if len(set(read.values())) > 1:
        cards = ", ".join(f"GPU {gpu} {ptl}" for gpu, ptl in read.items())
        raise GpuRefusal(f"the cards of this run disagree on PTL: {cards}")
    return next(iter(read.values()), NO_PTL)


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


def _model(gpu: int, card: dict) -> str:
    """The model a machine spec names GPU `gpu` by, from its rocm-smi `card`."""
    series, model = card["Card Series"], card.get("Card Model")
    if series.startswith(BRAND):
        return series.removeprefix(BRAND)
    if model in MODELS:
        return MODELS[model]
    raise GpuRefusal(
        f"GPU {gpu} is {series} with model {model}, which no machine spec names"
    )


def _commit(root: str) -> str:
    """The commit of the checkout at `root` in `AITER_ABBREV` hex digits, and
    `-dirty` when a tracked file differs: with every tag excluded, `git
    describe` names the commit itself. A root git cannot name refuses."""
    argv = ["git", "-C", root, "describe", "--always", "--dirty", "--exclude=*"]
    code, commit, error = _run([*argv, f"--abbrev={AITER_ABBREV}"])
    if code or not commit:
        raise ValueError(f"git names no commit at {root}: {error or 'no output'}")
    return commit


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
