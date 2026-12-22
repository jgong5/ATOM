# SPDX-License-Identifier: MIT
"""`compass run --kv-blocks-factor F`, or ``prefill=F,decode=G`` on a
prefill-decode deployment, the run file's ``kv_blocks_factor``: each engine's
KV pool, the block count ATOM's budget arithmetic gives over the substituted
readings, times its factor; a side not named keeps its own.

The runner is `NonAllocatingRunner` over a stand-in for ATOM's
`get_num_blocks`: ATOM's own `plan_pools` of a paged class and a request's
state slot over the free bytes of the readings the runner substitutes, the
plan kept as ATOM keeps it (`test_runner_size_record`'s ``Atom`` keeps a fixed
one). Each runner reads the run file `runfile.deployment`, or `runfile.build`
for a single server, writes, through `run.spec`, as a server's worker does.
"""

import copy
import json
import re

import pytest
from conftest import MockConfig
from test_deployment_router_hop import deployed
from test_drive_runfile import build
from test_memory_readings import CONFIG_JSON, DOCUMENT, readings_at
from transformers import PretrainedConfig

from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.scheduler import Scheduler
from atom.model_ops.attentions.pool_layout.sub_pool_spec import (
    page_pool,
    plan_pools,
    state_pool,
)
from compass.cost.spec import MachineSpec
from compass.engines.atom import run as compass_run
from compass.engines.atom.runner import overrides
from compass.engines.atom.runner.overrides import (
    KV_BLOCKS,
    NonAllocatingRunner,
    RunnerRefusal,
    install_device_readings,
)

KEY = compass_run.KV_BLOCKS_FACTOR
#: A paged block's bytes and a state slot's, large enough that the pool holds
#: some hundreds of blocks.
BLOCK, SLOT = 2**28, 2**20
SLOTS = 4
ROLES = {"P": "kv_producer", "D": "kv_consumer"}


class Atom:
    """ATOM's `get_num_blocks` in brief: its plan (`plan_pools`) over the free
    bytes the substituted readings state, kept as the runner's `pool_plan`."""

    def get_num_blocks(self):
        free = overrides._installed_readings(self).free.total
        specs = [
            page_pool(BLOCK),
            state_pool(STATE_SLOT_CLASS, SLOT, entries_per_req=1),
        ]
        self.pool_plan = plan = plan_pools(specs, free, self.config.max_num_seqs)
        return {
            "num_kvcache_blocks": plan.paged_entries,
            "pool_entries": dict(plan.entries),
            "pool_entry_bytes": dict(plan.entry_bytes),
            "pool_entries_per_req": dict(plan.entries_per_req),
            "state_runtime": {"transfer": {}, "checkpoint_spec": None},
        }


class Sized(NonAllocatingRunner, Atom):
    pass


@pytest.fixture(scope="module")
def readings():
    qwen = PretrainedConfig.from_dict(
        json.loads(CONFIG_JSON.read_text())["text_config"]
    )
    return readings_at(MachineSpec.from_mapping(copy.deepcopy(DOCUMENT)), qwen, 1)


def engine(readings, side=None):
    """A runner of the P/D `side` named, or of a single server, over `readings`."""
    r = object.__new__(Sized)
    kv = {"kv_connector": "compass", "kv_role": ROLES[side]} if side else {}
    r.config = MockConfig(
        max_num_seqs=SLOTS, disagg_is_decode=False, kv_transfer_config=kv
    )
    install_device_readings(r, readings)
    return r


def served(tmp_path, monkeypatch, run):
    """`run` as the server hands it to its workers (`run.spec`)."""
    (tmp_path / "run_file.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run_file.json"))


@pytest.fixture
def sized(readings, monkeypatch):
    """The paged count ATOM's plan gives over `readings` with no run file."""
    monkeypatch.delenv(compass_run.ENV, raising=False)
    monkeypatch.delenv(KV_BLOCKS, raising=False)
    count = engine(readings).get_num_blocks()["num_kvcache_blocks"]
    assert count > 100
    return count


# --- each engine's pool ---------------------------------------------------------


@pytest.mark.parametrize(
    "given, factors",
    [
        ("10", {"P": 10, "D": 10}),
        ("decode=4", {"P": 1, "D": 4}),
        ("prefill=0.5,decode=4", {"P": 0.5, "D": 4}),
    ],
    ids=["whole", "decode", "both"],
)
@pytest.mark.parametrize("side", ["P", "D"])
def test_each_side_s_pool_is_the_sized_count_times_its_factor(
    tmp_path, monkeypatch, readings, sized, given, factors, side
):
    served(
        tmp_path, monkeypatch, deployed(tmp_path, 1, 1, [], "--kv-blocks-factor", given)
    )
    r = engine(readings, side)

    reply = r.get_num_blocks()

    blocks = round(sized * factors[side])
    assert reply["num_kvcache_blocks"] == blocks
    # Only the paged class grows: a request's state slots stay as sized.
    assert reply["pool_entries"] == {STATE_SLOT_CLASS: SLOTS, "kv": blocks}
    assert r.kv_pool_sizing.num_kvcache_blocks == blocks


def test_a_single_server_s_pool_is_the_sized_count_times_its_bare_factor(
    tmp_path, monkeypatch, readings, sized
):
    served(
        tmp_path,
        monkeypatch,
        build(tmp_path, "--step-roofline", "--kv-blocks-factor", "10"),
    )

    assert engine(readings).get_num_blocks()["num_kvcache_blocks"] == 10 * sized


def test_an_engine_with_no_side_refuses_a_side_s_factor_by_name(
    tmp_path, monkeypatch, readings
):
    """No flag writes it: `build` refuses ``--kv-blocks-factor decode=4``."""
    served(tmp_path, monkeypatch, {"bound_s": 1.0, KEY: {"decode": 4.0}})

    with pytest.raises(ValueError, match=r"names a side, and a single server has none"):
        engine(readings).get_num_blocks()


@pytest.mark.parametrize(
    "held,named",
    [
        ({}, "kv_blocks_factor is {}; it maps prefill, decode or both to a factor"),
        ({"middle": 2}, "kv_blocks_factor names 'middle'; it takes prefill and"),
    ],
    ids=["empty", "another-key"],
)
def test_a_side_s_engine_refuses_a_mapping_of_no_side_by_name(
    tmp_path, monkeypatch, readings, held, named
):
    """No flag writes it: a hand-written or edited run file can."""
    served(tmp_path, monkeypatch, {**deployed(tmp_path, 1, 1, []), KEY: held})

    with pytest.raises(ValueError, match=f"^{re.escape(named)}"):
        engine(readings, "D").get_num_blocks()


def test_the_factor_multiplies_the_pinned_count(tmp_path, monkeypatch, readings, sized):
    served(
        tmp_path, monkeypatch, deployed(tmp_path, 1, 1, [], "--kv-blocks-factor", "2")
    )
    monkeypatch.setenv(KV_BLOCKS, str(sized - 100))

    assert engine(readings, "D").get_num_blocks()["num_kvcache_blocks"] == 2 * (
        sized - 100
    )


def test_a_factor_that_leaves_no_block_refuses(tmp_path, monkeypatch, readings, sized):
    served(tmp_path, monkeypatch, {"bound_s": 1.0, KEY: 0.1 / sized})

    with pytest.raises(RunnerRefusal, match=f"leaves no block of the {sized} sized"):
        engine(readings).get_num_blocks()


def test_the_scheduler_s_block_manager_holds_the_scaled_pool(
    tmp_path, monkeypatch, readings, sized
):
    """The reply as `EngineCore.__init__` takes it into its config."""
    served(
        tmp_path,
        monkeypatch,
        deployed(tmp_path, 1, 1, [], "--kv-blocks-factor", "decode=4"),
    )
    reply = engine(readings, "D").get_num_blocks()

    config = MockConfig(
        max_num_seqs=SLOTS,
        num_kvcache_blocks=reply["num_kvcache_blocks"],
        pool_entries=reply["pool_entries"],
        pool_entries_per_req=reply["pool_entries_per_req"],
    )

    assert Scheduler(config).block_manager.kv.num_blocks == 4 * sized


# --- a what-if ------------------------------------------------------------------


def test_the_deployment_s_run_states_the_key_and_the_graders_refuse_it(tmp_path):
    run = deployed(tmp_path, 1, 1, [], "--kv-blocks-factor", "decode=4,prefill=2")

    assert compass_run.what_if(run) == {KEY: {"prefill": 2.0, "decode": 4.0}}
    assert (
        f"{KEY} {json.dumps({'prefill': 2.0, 'decode': 4.0})}"
        in compass_run.what_if_refusal(run)
    )
