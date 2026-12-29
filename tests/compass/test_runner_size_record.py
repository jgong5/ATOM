# SPDX-License-Identifier: MIT
"""A start's size record: each rank's KV pool, and under a sizing probe its
side's designed steps priced by the backend its run installed; and each
engine's prompt ceiling, written when ATOM's scheduler binds its block manager
to the simulated connector.

The runner is `NonAllocatingRunner` over a stand-in for ATOM's
`get_num_blocks`, which keeps its plan and replies, with the step-stub
backend that keeps each view it priced (`test_dp_step_max.Recording`), or a
step linear law with decode vectors at graph rungs alone; a DP group is two
threads on a real gloo group (`test_dp_step_max.dp2`).
"""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import MockConfig
from test_backend_step_linear import TRIANGLE, law
from test_dp_step_max import Recording, dp2  # noqa: F401 - dp2 is a fixture
from test_memory_readings import CONFIG_JSON, DOCUMENT, readings_at
from transformers import PretrainedConfig

from atom.model_engine.block_manager import BlockManager
from atom.model_ops.attentions.pool_layout.sub_pool_spec import PoolPlan
from compass.cost.resolver import CostRefused, Refusal
from compass.cost.shape import RequestShape
from compass.cost.spec import MachineSpec
from compass.engines.atom import run
from compass.engines.atom.kv.connector import SimulatedKVConnectorScheduler
from compass.engines.atom.runner.overrides import (
    CEILING_RECORD,
    SIZE_PROBE,
    NonAllocatingRunner,
    designed_prices,
    install_cost_backend,
    install_device_readings,
)
from compass.pricing import BatchView, StepLinearBackend, StepLinearLaw
from compass.pricing.step.step_stub import Coefficients, StepStubBackend

PLAN = PoolPlan(
    entries={"kv": 900, "state": 8},
    entry_bytes={"kv": 4096, "state": 512},
    reserved_bytes={"kv": 900 * 4096, "state": 8 * 512},
    entries_per_req={"state": 1},
    paged_class="kv",
)
REPLY = {
    "num_kvcache_blocks": 900,
    "pool_entries": PLAN.entries,
    "pool_entry_bytes": PLAN.entry_bytes,
    "pool_entries_per_req": PLAN.entries_per_req,
    "state_runtime": {"transfer": {}, "checkpoint_spec": None},
}
KIMI = SimpleNamespace(model_type="kimi_linear", linear_attn_config={"kda_layers": [0]})


class Atom:
    """ATOM's `get_num_blocks`, which keeps its plan and replies."""

    def get_num_blocks(self):
        self.pool_plan = PLAN
        return copy.deepcopy(REPLY)


class Sized(NonAllocatingRunner, Atom):
    pass


class Narrow(Recording):
    """The stub, refusing a step of more than two requests."""

    def price(self, batch_view):
        if len(batch_view.requests) > 2:
            raise CostRefused(batch_view, [Refusal("narrow", "over two rows")])
        return super().price(batch_view)


@pytest.fixture(scope="module")
def readings():
    qwen = PretrainedConfig.from_dict(
        json.loads(CONFIG_JSON.read_text())["text_config"]
    )
    return readings_at(MachineSpec.from_mapping(copy.deepcopy(DOCUMENT)), qwen, 1)


def sized(readings, backend, role, dp=1, dp_rank=0, drafts=0, **config):
    """TP rank 0 of a DP rank of a `role` side, four slots and 128-token
    chunks, under an MTP drafter of `drafts` where it states one."""
    spec = SimpleNamespace(num_speculative_tokens=drafts, draft_model_hf_config=None)
    r = object.__new__(Sized)
    r.config = MockConfig(
        kv_cache_block_size=16,
        max_num_seqs=4,
        max_num_batched_tokens=128,
        disagg_is_decode=False,
        kv_transfer_config={"kv_connector": "compass", "kv_role": role},
        speculative_config=spec if drafts else None,
        parallel_config=SimpleNamespace(
            data_parallel_size=dp, data_parallel_rank=dp_rank, pipeline_parallel_rank=0
        ),
        **config,
    )
    r.rank, r.enforce_eager, r.tbo_decode_graphs = 0, True, False
    r.capture_sizes_np = np.array([0], dtype=np.int32)
    r.running_tokens_per_dp_rank = np.full(dp, 7, dtype=np.int32)
    r.attn_metadata_builder = SimpleNamespace(step_needs_eager=lambda batch: False)
    if drafts:
        r.drafter = SimpleNamespace(is_block_drafter=False, step=object(), mtp_k=drafts)
    install_device_readings(r, readings)
    install_cost_backend(r, backend)
    return r


def record(tmp_path, monkeypatch, runner, probe=None):
    """`runner`'s reply to `get_num_blocks` on engine P's clock file, and the
    record it wrote, under a probe of `probe` where given."""
    monkeypatch.setenv(run.NOW_ENV, str(tmp_path / "now-engine-P.bin"))
    monkeypatch.delenv(SIZE_PROBE, raising=False)
    if probe is not None:
        (tmp_path / "probe.json").write_text(json.dumps(probe))
        monkeypatch.setenv(SIZE_PROBE, str(tmp_path / "probe.json"))
    reply = runner.get_num_blocks()
    return reply, json.loads((tmp_path / "now-engine-P.0.size.json").read_text())


def test_with_no_probe_a_rank_records_its_pool_alone(tmp_path, monkeypatch, readings):
    backend = Recording()
    reply, written = record(
        tmp_path, monkeypatch, sized(readings, backend, "kv_producer")
    )

    assert reply == REPLY
    assert written == {
        "side": "P",
        "dp_rank": 0,
        "tp_rank": 0,
        "stage": 0,
        "blocks": 900,
        "block_size": 16,
        "block_bytes": 4096,
        "pool_entries": {"kv": 900, "state": 8},
        "pool_entry_bytes": {"kv": 4096, "state": 512},
        "pool_entries_per_req": {"state": 1},
        "checkpoint_units": 0,
        "dp": 1,
        "dcp": 1,
        "max_num_seqs": 4,
    }
    assert backend.views == []


def test_a_rank_records_the_paged_blocks_a_state_checkpoint_takes(
    tmp_path, monkeypatch, readings
):
    image = {"page_unit_bytes": 4096, "slot_bytes": 9000, "image_bytes": 8193}
    spec = {**image, "layout_id": "kda"}
    pipelined = {**spec, "pipeline_units": 5, "pipeline_op_bytes": 20000}
    for wire, units in ((spec, 3), (pipelined, 5)):
        monkeypatch.setitem(REPLY, "state_runtime", {"checkpoint_spec": wire})
        runner = sized(readings, Recording(), "kv_producer")
        assert record(tmp_path, monkeypatch, runner)[1]["checkpoint_units"] == units


def test_a_prefill_side_prices_each_chunk_of_its_prompt_as_its_backend_does(
    tmp_path, monkeypatch, readings
):
    backend = Recording()
    probe = {"8": {"prompt": 300, "context": 1}, "2": {"prompt": 100.4, "context": 1}}
    _, written = record(
        tmp_path, monkeypatch, sized(readings, backend, "kv_producer"), probe
    )

    chunks = [(100, 100, True), (128, 128, False), (128, 256, False), (44, 300, True)]
    assert [(v.requests, v.produces_output) for v in backend.views] == [
        ((RequestShape(q, c, False),), out) for q, c, out in chunks
    ]
    steps = [*written["steps"]["2"], *written["steps"]["8"]]
    assert [(s["rows"], s["query"], s["context"]) for s in steps] == [
        (1, q, c) for q, c, _ in chunks
    ]
    stub = StepStubBackend()
    assert [s["seconds"] for s in steps] == [
        stub.price(v).seconds for v in backend.views
    ]
    assert written["backend"] == backend.describe()


def test_an_mtp_decode_side_s_views_carry_their_verify_tokens_and_drafter_fields(
    tmp_path, monkeypatch, readings
):
    backend = Recording(Coefficients(draft_step=1e-4))
    runner = sized(readings, backend, "kv_consumer", drafts=2, hf_config=KIMI)
    _, written = record(
        tmp_path, monkeypatch, runner, {"4": {"prompt": 1, "context": 500}}
    )

    assert [v.requests for v in backend.views] == [
        (RequestShape(3, 500, True),) * b for b in range(1, 5)
    ]
    assert [(v.draft_bs, v.recurrent_state) for v in backend.views] == [
        (b, (b, 0, 0, 0)) for b in range(1, 5)
    ]
    stub = StepStubBackend(Coefficients(draft_step=1e-4))
    assert [s["seconds"] for s in written["steps"]["4"]] == [
        stub.price(v).seconds for v in backend.views
    ]
    assert {s["draft_s"] for s in written["steps"]["4"]} == {1e-4}
    assert written["side"] == "D"


def test_a_dp_side_s_ranks_walk_one_list_of_steps_with_the_group_s_moe_rows(
    readings, dp2  # noqa: F811 - the fixture
):
    backends = [Recording(), Recording()]
    ranks = [
        sized(readings, b, "kv_consumer", dp=2, dp_rank=r)
        for r, b in enumerate(backends)
    ]
    workload = {"2": {"context": 300}}

    prices = dp2(
        *(
            lambda r=r, b=b: designed_prices(r, b, "D", workload)
            for r, b in zip(ranks, backends)
        )
    )

    assert prices[0] == prices[1]
    for b in backends:
        assert [v.moe_routed_rows for v in b.views] == [
            2 * rows for rows in range(1, 5)
        ]
    # Every rank decoding settles the group's running tokens; they are put back.
    assert [r.running_tokens_per_dp_rank.tolist() for r in ranks] == [[7, 7], [7, 7]]


def test_a_designed_step_replays_no_record_and_leaves_the_requests_their_own(readings):
    backend = Recording()
    runner = sized(readings, backend, "kv_consumer")
    replay = {"replayssm": True, "replayssm_cache_len": 16}
    builder = SimpleNamespace(**vars(runner.attn_metadata_builder), **replay)
    builder.replayssm_max_query_len = 4
    runner.attn_metadata_builder = builder
    runner._replay_records = {0: 12, 1: 4}  # a designed step's request ids too

    designed_prices(runner, backend, "D", {"2": {"context": 300}})

    assert [v.replayssm for v in backend.views] == [(0, 0)] * 4
    assert runner._replay_records == {0: 12, 1: 4}


def test_a_refused_view_names_its_step_in_the_record(tmp_path, monkeypatch, readings):
    runner = sized(readings, Narrow(), "kv_consumer")
    _, written = record(tmp_path, monkeypatch, runner, {"2": {"context": 50}})

    steps = written["steps"]["2"]
    assert [s.get("refused") for s in steps] == [None, None] + [
        "cost:narrow: over two rows"
    ] * 2
    assert steps[2] == {
        "rows": 3,
        "query": 1,
        "context": 50,
        "refused": "cost:narrow: over two rows",
    }


def graphed_decode(readings, capture_sizes, eager=False):
    """A decode side of four slots priced by a step linear law with decode
    vectors at rungs 2 and 4 alone, none at eager, its runner capturing
    `capture_sizes` unless `eager`."""
    rungs = law(**{"4": TRIANGLE})
    del rungs["decode"]["eager"]
    backend = StepLinearBackend(StepLinearLaw(rungs))
    runner = sized(readings, backend, "kv_consumer", capture_sizes=capture_sizes)
    runner.enforce_eager = eager
    return runner, backend


def test_a_decode_side_on_a_law_of_graph_rungs_alone_prices_every_step_at_its_rung(
    tmp_path, monkeypatch, readings
):
    # Four slots narrow the declared ladder to 2 and 4.
    runner, backend = graphed_decode(readings, [8, 4, 2])
    _, written = record(tmp_path, monkeypatch, runner, {"4": {"context": 100}})

    steps, row = written["steps"]["4"], RequestShape(1, 100, True)
    assert [s.get("refused") for s in steps] == [None] * 4
    assert [s["seconds"] for s in steps] == [
        backend.price(BatchView((row,) * b, graph_rows=rung)).seconds
        for b, rung in ((1, 2), (2, 2), (3, 4), (4, 4))
    ]
    # Until capture, the runner dispatches by its construction-time ladder.
    assert (runner.capture_sizes_np.tolist(), runner.tbo_decode_graphs) == ([0], False)


@pytest.mark.parametrize(
    "capture_sizes, eager, rows", [([2], False, [3, 4]), ([2, 4], True, [1, 2, 3, 4])]
)
def test_a_decode_step_no_replayed_graph_holds_is_priced_eager(
    tmp_path, monkeypatch, readings, capture_sizes, eager, rows
):
    runner, _ = graphed_decode(readings, capture_sizes, eager)
    _, written = record(tmp_path, monkeypatch, runner, {"4": {"context": 100}})

    refused = {s["rows"]: s["refused"] for s in written["steps"]["4"] if "refused" in s}
    assert refused == dict.fromkeys(
        rows, "cost:step-linear: no decode vector for rung eager"
    )


@pytest.mark.parametrize("dcp", [1, 2])
def test_an_engine_s_prompt_ceiling_is_its_block_manager_s_max_pool_tokens(
    tmp_path, monkeypatch, dcp
):
    monkeypatch.setenv(run.NOW_ENV, str(tmp_path / "now-engine-D.dp0.bin"))
    monkeypatch.delenv(SIZE_PROBE, raising=False)
    config = MockConfig(
        num_kvcache_blocks=10, kv_cache_block_size=16, decode_context_parallel_size=dcp
    )
    manager = BlockManager(config)
    scheduler = object.__new__(SimulatedKVConnectorScheduler)
    scheduler.is_producer, scheduler._answers = False, None
    at = tmp_path / f"now-engine-D.dp0{CEILING_RECORD}"

    # A run sizing reads none of, under no probe, writes none.
    scheduler.bind_block_manager(manager)
    assert not at.exists()
    monkeypatch.setenv(SIZE_PROBE, str(tmp_path / "probe.json"))
    scheduler.bind_block_manager(manager)

    written = json.loads(at.read_text())
    assert written == {"side": "D", "max_pool_tokens": manager.max_pool_tokens}
    # Token by token over the DCP ranks, each holds a share of a prompt.
    assert written["max_pool_tokens"] == manager.kv.num_usable_blocks * 16 * dcp
