# SPDX-License-Identifier: MIT
"""A simulated start under --enable-mixed-prefill-decode, its KV pool sized from
the eager mixed prefill/decode sweep's readings.

A real start sizes its pool by the larger of each peak read before the sweep and
the sweep's own (`ModelRunner._read_mixed_memory`). `compass measure memory`
writes the sweep's readings in each member, the readings' key states the flag,
and the simulated runner answers the sweep from them, or refuses where they
state none. ATOM's runner modules load against `tests/aiter_stub.py`'s
stand-ins: their import needs a driver otherwise.
"""

import json
import shutil
import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from test_drive_run import stub
from test_key_compute_hash import fitted_on, refusal
from test_memory_readings import DOCUMENT, READINGS, meta_tree, publish_readings
from test_run_lacking import checked, lacked, served
from test_run_step_grid import deployment

from atom.compass.artifacts import Kind
from atom.compass.drive import measure_memory
from atom.compass.memory import (
    MemoryReadings,
    MemoryRefusal,
    ModelTerms,
    device_readings,
    reserves,
)
from atom.compass.memory.readings import MIXED_ACTIVATION, MIXED_NON_TORCH
from atom.compass.run import memory
from atom.compass.runner.overrides import RunnerRefusal, install_device_readings
from atom.compass.spec import MachineSpec

GIB = 1 << 30
#: The card: DOCUMENT's capacity; the meta build's parameter storages and its
#: rotary table (`meta_tree`); what is allocated once they load, where the KV
#: budget reads the device and at warmup's peak; and the non-torch reading.
TOTAL = 288_000_000_000
PARAMETERS, BUFFERS = 40 * GIB, 262_144 * 64 * 2
LOADED, CURRENT, PEAK = 42 * GIB, 45 * GIB, 50 * GIB
NON_TORCH = 4 * GIB
#: The sweep's torch peak and non-torch reading, each above the first.
SWEEP_PEAK, SWEEP_NON_TORCH = PEAK + 7 * GIB, NON_TORCH + 6 * GIB
#: A one-GiB PAGE: 0.9 of TOTAL less the peaks, the non-torch reading and the 2%
#: margin, in whole GiB; the sweep's peaks take 13 more.
BLOCKS = {False: 182, True: 169}
SWEEP = {MIXED_ACTIVATION: 2 * GIB, MIXED_NON_TORCH: 3 * GIB}


@pytest.fixture
def engine():
    """ATOM's runner module, `compass measure memory`'s runner over it, and the
    simulated runner's, loaded against the stand-ins. The two runners live in
    the `compass` package, which `atom_under_stubs` keeps: they are dropped
    here, or the next case's would subclass this case's `ModelRunner`."""
    held = {name for name in sys.modules if name.startswith("compass.")}
    try:
        with atom_under_stubs() as load:
            yield SimpleNamespace(
                atom=load("atom.model_engine.model_runner"),
                reading=load("atom.compass.drive.memory_runner"),
                compass=load("atom.compass.runner.model_runner"),
            )
    finally:
        for name in [n for n in sys.modules if n.startswith("compass.")]:
            if name not in held:
                sys.modules.pop(name)


def _config(tmp_path, mixed):
    config = deployment(tmp_path).config
    vars(config).update(
        enable_mixed_prefill_decode=mixed,
        enforce_eager=True,
        max_num_seqs=4,
        max_model_len=64,
        is_multinode_tp=False,
        enable_rapidserve=False,
        disagg_is_decode=False,
    )
    return config


def _runner(cls, config):
    """A `cls` holding what `get_num_blocks` reads besides the device: one PAGE
    class of a GiB and no state transfer."""
    from atom.model_engine.state_runtime import DEFAULT_STATE_RUNTIME
    from atom.model_ops.attentions.pool_layout.sub_pool_spec import PoolPlan, page_pool

    runner = object.__new__(cls)
    runner.device, runner.block_size, runner.rank, runner.config = "cpu", 4, 0, config
    runner.pool_plan, runner.state_runtime = PoolPlan.empty(), DEFAULT_STATE_RUNTIME
    runner._sub_pool_specs = lambda: [page_pool(GIB)]
    runner.attn_metadata_builder = SimpleNamespace(
        state_owner=None,
        state_transfer_slots=lambda: 0,
        state_transfer=lambda: DEFAULT_STATE_RUNTIME.transfer,
        sub_pool_specs=runner._sub_pool_specs,
        keeps_request_state=lambda: False,
    )
    return runner


def _device(monkeypatch, engine, card):
    """Each device reading answers off `card`, or raises without one."""

    def read(answer):
        def reading(*args, **kwargs):
            if card is None:
                raise AssertionError("a simulated start read the device")
            return answer

        return reading

    stats = {"allocated_bytes.all.peak": PEAK, "allocated_bytes.all.current": CURRENT}
    monkeypatch.setattr(torch.cuda, "memory_stats", read(stats))
    monkeypatch.setattr(torch.cuda, "memory_reserved", read(CURRENT))
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", read((TOTAL - CURRENT - NON_TORCH, TOTAL))
    )
    sweep = read((SWEEP_PEAK, SWEEP_NON_TORCH))
    monkeypatch.setattr(engine.atom, "profile_mixed_memory", lambda runner: sweep())
    monkeypatch.setattr(engine.atom, "daemon_load_extra", lambda: 0)
    factory = engine.atom.KVConnectorFactory
    monkeypatch.setattr(factory, "kv_budget_reserve_bytes", lambda config: 0)


def _simulated(engine, config, member):
    """A simulated runner of `config`, its readings off `member`."""
    read = MemoryReadings.from_member(member, "the test's member")
    runner = _runner(engine.compass.CompassModelRunner, config)
    install_device_readings(
        runner,
        device_readings(
            MachineSpec.from_mapping(DOCUMENT),
            memory=read,
            tp_width=1,
            model=ModelTerms.from_tree(
                meta_tree(PARAMETERS), activations=read.activations()
            ),
            cudagraph_overhead=reserves(enforce_eager=True),
        ),
    )
    return runner


@pytest.mark.parametrize("mixed", [False, True], ids=["plain", "mixed"])
def test_a_simulated_start_sizes_the_pool_its_measured_start_sized(
    engine, tmp_path, monkeypatch, mixed
):
    """The real start runs through `compass measure memory`'s runner, which
    writes its member; the simulated start, its readings off that member and
    the card unread, sizes the same pool, and its record subtracts what ATOM
    did."""
    config = _config(tmp_path, mixed)
    _device(monkeypatch, engine, card=True)
    real = _runner(engine.reading.MemoryReadingModelRunner, config)
    real._read = {"loaded": LOADED, "weights": PARAMETERS + BUFFERS}
    real._read |= {"parameters": PARAMETERS, "warmup_tokens": 8192}
    monkeypatch.setenv(measure_memory.OUT_ENV, str(tmp_path))
    measured = real.get_num_blocks()["num_kvcache_blocks"]
    (written,) = tmp_path.glob("readings.*.json")
    member = json.loads(written.read_text())["readings"]
    member["record"] = "sha256:" + "e" * 64

    _device(monkeypatch, engine, card=None)
    simulated = _simulated(engine, config, member)
    blocks = simulated.get_num_blocks()["num_kvcache_blocks"]

    assert (MIXED_ACTIVATION in member, MIXED_NON_TORCH in member) == (mixed, mixed)
    assert measured == blocks == BLOCKS[mixed]
    peaks = (SWEEP_PEAK, SWEEP_NON_TORCH) if mixed else (PEAK, NON_TORCH)
    assert simulated.kv_pool_sizing.subtracted_bytes == sum(peaks)


def test_a_simulated_mixed_start_on_readings_without_the_sweep_refuses_naming_them(
    engine, tmp_path, monkeypatch
):
    _device(monkeypatch, engine, card=None)
    runner = _simulated(engine, _config(tmp_path, True), READINGS[1])

    with pytest.raises(RunnerRefusal) as refused:
        runner.get_num_blocks()

    assert f"state no {MIXED_ACTIVATION} or {MIXED_NON_TORCH}" in str(refused.value)
    assert "compass measure memory" in str(refused.value)


@pytest.mark.parametrize(
    "held",
    [{MIXED_ACTIVATION: 1}, {MIXED_NON_TORCH: 1}, SWEEP | {MIXED_ACTIVATION: -1}],
    ids=["activation-alone", "non-torch-alone", "negative"],
)
def test_a_member_states_both_sweep_readings_in_whole_bytes_or_neither(held):
    with pytest.raises(MemoryRefusal):
        MemoryReadings.from_member({**READINGS[1], **held}, "member")
    read = MemoryReadings.from_member({**READINGS[1], **SWEEP}, "member")
    assert read.term("sweep", MIXED_NON_TORCH).nbytes == SWEEP[MIXED_NON_TORCH]


def test_the_readings_key_states_the_flag_and_moves_no_other_key(tmp_path):
    config = deployment(tmp_path).config
    unset = memory.key_fields(config)
    config.enable_mixed_prefill_decode = False
    assert memory.key_fields(config) == unset

    config.enable_mixed_prefill_decode = True
    engine = json.loads(memory.key_fields(config)["engine_config"])

    assert engine.pop("enable_mixed_prefill_decode") is True
    assert engine == json.loads(unset["engine_config"])


def test_a_mixed_run_refuses_a_step_law_fitted_without_the_flag_naming_it(
    tmp_path, monkeypatch
):
    run = fitted_on(tmp_path, deployment(tmp_path))
    mixed = deployment(tmp_path, enable_mixed_prefill_decode=True)

    named = refusal(tmp_path, monkeypatch, run, mixed)

    assert "enable_mixed_prefill_decode None in the law and True here" in named


@pytest.mark.parametrize(
    "mixed, member, lacks",
    [
        (True, READINGS[1], ["memory readings: stale"]),
        (True, READINGS[1] | SWEEP, []),
        (False, READINGS[1], []),
    ],
    ids=["mixed-without", "mixed-with", "plain"],
)
def test_check_lists_mixed_readings_without_the_sweep_as_stale(
    tmp_path, monkeypatch, capsys, mixed, member, lacks
):
    r = deployment(tmp_path, enable_mixed_prefill_decode=mixed)
    shutil.rmtree(tmp_path / "store" / Kind.MEMORY_READINGS.value)
    publish_readings(tmp_path / "store", r.config, readings=member)
    served(monkeypatch, r.config)

    assert checked(tmp_path, "--step-stub", stub(tmp_path)) == (1 if lacks else 0)

    out = capsys.readouterr().out
    assert lacked(out) == lacks
    if lacks:
        assert f"states no {MIXED_ACTIVATION} or {MIXED_NON_TORCH}" in out
        assert "made by: compass measure memory --gpu G --out D --store " in out
