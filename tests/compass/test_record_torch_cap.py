# SPDX-License-Identifier: MIT
"""A recording runner's cap on torch's caching allocator (`torch_cap.ENV`,
ROCm/ATOM#4375's cap): the fraction and its refusals, the recording runners'
room and their cap once their graphs are captured, and a record stating the
headroom, which no key takes.

The runners run over a stand-in for ATOM's, in a process of their own, as
`test_key_quantization_remap.py` builds one: importing ATOM's needs a driver.
Its device reads the 12-15 PCP record's figures (#4627, ``server.log``, GiB as
ATOM logs them): after init 253.17 of 287.98 in use, 244.64 reserved; where the
KV budget read the device a peak of 83.76, and 80.75 live, the 242.51 allocated
after init less the KV pools' 153.77 and 7.97 and the graphs' 0.02.
"""

import json
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from test_drive_identity import GIT
from test_drive_record import planted_gpu  # noqa: F401

from atom.compass import cli
from compass.engines.atom.bench.ops import _child
from compass.engines.atom.parity import torch_cap
from compass.engines.atom.run.step_grid import keyed_env

GIB = 1 << 30
TOTAL, IN_USE, RESERVED, PEAK, LIVE = (
    round(gib * GIB) for gib in (287.98, 253.17, 244.64, 83.76, 80.75)
)
FREE = TOTAL - IN_USE
OUTSIDE = TOTAL - FREE - RESERVED
#: The fraction leaving 6 GiB free beside the memory outside torch.
SIX = (TOTAL - OUTSIDE - 6 * GIB) / TOTAL


def test_the_cap_leaves_the_headroom_beside_what_is_outside_torch():
    f = torch_cap.cap_fraction(TOTAL, FREE, RESERVED, 6 * GIB, PEAK - LIVE)

    assert f == SIX == pytest.approx(0.9495, abs=1e-4)


def test_no_cap_where_torch_could_not_grow_by_its_room_or_none_was_profiled():
    room = TOTAL - OUTSIDE - 6 * GIB - RESERVED
    assert torch_cap.cap_fraction(TOTAL, FREE, RESERVED, 6 * GIB, room) == SIX
    assert torch_cap.cap_fraction(TOTAL, FREE, RESERVED, 6 * GIB, room + 1) is None
    assert torch_cap.cap_fraction(TOTAL, FREE, RESERVED, 6 * GIB) is None


@pytest.mark.parametrize("headroom", [None, "0"])
def test_no_headroom_sets_nothing(monkeypatch, headroom):
    monkeypatch.delenv(torch_cap.ENV, raising=False)
    if headroom is not None:
        monkeypatch.setenv(torch_cap.ENV, headroom)
    seen = []
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", seen.append)

    assert torch_cap.apply(1) is None
    assert seen == []


def test_a_refused_cap_lifts_an_earlier_one(monkeypatch):
    monkeypatch.setenv(torch_cap.ENV, "6")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (FREE, TOTAL))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: RESERVED)
    seen = []
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", seen.append)

    assert torch_cap.apply(PEAK - LIVE) == SIX
    assert torch_cap.apply(PEAK) is None
    assert seen == [SIX, 1.0]


def _captured(mixed: bool) -> dict:
    """In a process of its own, on the 12-15 figures: each fraction the
    recording runner sets once its KV budget read the device and its graphs
    are captured, and the RapidServe one's, whose decode process reads none;
    the refusal in place of a runner's under `mixed`."""
    held = types.ModuleType("atom.model_engine.model_runner")

    class Runner:
        def _read_device_memory(self):
            return SimpleNamespace(peak_torch=PEAK)

        def capture_cudagraph(self):
            return "captured"

    held.ModelRunner = held.RapidServeModelRunner = Runner
    sys.modules[held.__name__] = held
    stats = {"allocated_bytes.all.current": LIVE}
    torch.cuda.memory_stats = lambda: stats
    torch.cuda.mem_get_info = lambda: (FREE, TOTAL)
    torch.cuda.memory_reserved = lambda: RESERVED
    from compass.engines.atom.parity import runner

    seen = {}
    for cls, reads in (
        (runner.RecordingModelRunner, True),
        (runner.RecordingRapidServeModelRunner, False),
    ):
        recording = cls.__new__(cls)
        recording.config = SimpleNamespace(enable_mixed_prefill_decode=mixed)
        torch.cuda.set_per_process_memory_fraction = seen.setdefault(
            cls.__name__, []
        ).append
        try:
            if reads:
                recording._read_device_memory()
            assert recording.capture_cudagraph() == "captured"
        except ValueError as refused:
            seen[cls.__name__] = str(refused)
    return seen


@pytest.mark.parametrize("headroom", [None, "6"])
def test_the_recording_runner_caps_torch_once_its_graphs_are_captured(
    monkeypatch, headroom
):
    """The room is the peak above the live bytes where the KV budget read the
    device: neither 0, which caps nothing, nor the whole peak, which leaves no
    cap at 6 GiB."""
    monkeypatch.delenv(torch_cap.ENV, raising=False)
    if headroom is not None:
        monkeypatch.setenv(torch_cap.ENV, headroom)

    seen = _child(_captured, False)

    runners = ("RecordingModelRunner", "RecordingRapidServeModelRunner")
    held = ([], []) if headroom is None else ([SIX], [1.0])
    assert seen == dict(zip(runners, held))


def test_the_mixed_sweep_refuses_the_cap(monkeypatch):
    monkeypatch.setenv(torch_cap.ENV, "6")

    seen = _child(_captured, True)

    assert seen["RecordingModelRunner"].startswith(f"{torch_cap.ENV} leaves torch")


#: Put before the planted server: the headroom its environment holds, written
#: where ``PLANTED_SEEN`` points.
SEES = f"""\
import os
open(os.environ["PLANTED_SEEN"], "w").write(repr(os.environ.get({torch_cap.ENV!r})))
"""


@pytest.mark.skipif(GIT is None, reason="needs git")
def test_a_record_states_the_headroom_its_server_ran_under_and_no_key_takes_it(
    tmp_path, planted_gpu, monkeypatch  # noqa: F811
):
    """run.json's ``env`` states the headroom the server's environment held;
    unset, it states none (`test_drive_record.py`)."""
    keyed = keyed_env()
    server = tmp_path / "server.py"
    server.write_text(SEES + server.read_text())
    monkeypatch.setenv("PLANTED_SEEN", str(tmp_path / "seen"))
    monkeypatch.setenv(torch_cap.ENV, "6")
    out = tmp_path / "out"
    cli.main(f"record --gpu 7 --out {out} -- --model {planted_gpu}".split())

    assert (tmp_path / "seen").read_text() == repr("6")
    assert json.loads((out / "run.json").read_text())["env"][torch_cap.ENV] == "6"
    assert keyed_env() == keyed
