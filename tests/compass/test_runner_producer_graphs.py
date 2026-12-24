# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated P/D producer that keeps its drafter runs a decode eagerly where
ATOM's capture recorded no graph at its request bucket, as a real one does:
capture records each ladder size at the drafter's query lengths, and every
decode a producer runs, its DP dummy among them, is q=1.

ATOM's `dummy_execution`, `_producer_graph_shapes`, `_dspark_capture_q_buckets`
and `_tr_hybrid_active` run from its source under `CompassModelRunner`, as
`test_dp_step_max.py` runs `dummy_execution`, and each rank keeps its step
record.
"""

import ast
import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import MockConfig
from test_dp_step_max import Recording, dp2  # noqa: F401 -- dp2 is a fixture
from test_runner_non_allocating import ATOM_RUNNER, PACKAGE, _classes

from atom.model_engine.scheduler import ScheduledBatch
from atom.utils.forward_context import request_bucket
from compass.engines.atom import parity
from compass.engines.atom import run as compass_run
from compass.engines.atom.runner.overrides import (
    NonAllocatingRunner,
    install_cost_backend,
)
from compass.engines.atom.runner.step_output import DeferredTokenStream
from compass.pricing.step.step_linear import EAGER

#: x8_c1228_r8's prefill ladder.
LADDER = [1, 2, 4, 8, 16, 24, 32, 40, 48, 64]
ATOM = (
    "dummy_execution",
    "_producer_graph_shapes",
    "_dspark_capture_q_buckets",
    "_tr_hybrid_active",
)
#: The DSpark drafter of width 5 a `runner` keeps, as a speculative config states it.
DSPARK = SimpleNamespace(
    method="dspark", num_speculative_tokens=5, use_dspark=lambda: True
)


def _runner_class():
    atom_runner = _classes(ATOM_RUNNER)["ModelRunner"]
    atom_runner.body = [
        n for n in atom_runner.body if isinstance(n, ast.FunctionDef) and n.name in ATOM
    ]
    namespace = {
        "np": np,
        "torch": torch,
        "logger": logging.getLogger("atom"),
        "ScheduledBatch": ScheduledBatch,
        "NonAllocatingRunner": NonAllocatingRunner,
    }
    exec(ast.unparse(atom_runner), namespace)  # noqa: S102
    compass_runner = _classes(PACKAGE / "model_runner.py")["CompassModelRunner"]
    exec(ast.unparse(compass_runner), namespace)  # noqa: S102
    return namespace["CompassModelRunner"]


CompassModelRunner = _runner_class()


def runner(dp_rank, producer=True, drafter=True, q_buckets="", tr_hybrid=False):
    """A DP-2 rank as ATOM's `__init__` leaves it, holding a DSpark drafter
    (`mtp_k` 5) whose confidence schedule captures `q_buckets`, if any."""
    r = object.__new__(CompassModelRunner)
    r.config = MockConfig(
        parallel_config=SimpleNamespace(
            data_parallel_size=2, data_parallel_rank=dp_rank
        ),
        capture_sizes=list(LADDER),
        max_num_seqs=max(LADDER),
        max_num_batched_tokens=4096,
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(uses_tr_hybrid=lambda: tr_hybrid)
        ),
        dspark=SimpleNamespace(
            confidence_schedule=bool(q_buckets), ragged=False, q_buckets=q_buckets
        ),
        disagg_is_decode=False,
        # The engine fields a step record states.
        enforce_eager=False,
        kv_cache_dtype="bf16",
        quant_config=SimpleNamespace(compute_hash=lambda: "q"),
        tensor_parallel_size=1,
    )
    r.rank, r.enforce_eager, r.req_graph = 0, False, None
    r.capture_sizes_np = np.asarray([0], dtype=np.int32)
    r.running_tokens_per_dp_rank = np.zeros(2, dtype=np.int32)
    r.tbo_decode_graphs = False
    r.attn_metadata_builder = SimpleNamespace(
        step_needs_eager=lambda batch: False, supports_token_graph=False
    )
    r.tokenID_processor = SimpleNamespace(is_pd_producer=producer)
    if drafter:
        r.drafter = SimpleNamespace(
            mtp_k=DSPARK.num_speculative_tokens,
            is_block_drafter=True,
            uses_confidence_schedule=bool(q_buckets),
        )
    r._token_stream = DeferredTokenStream([0])
    install_cost_backend(r, Recording())
    return r


def dummy_lines(dp2, tmp_path, monkeypatch, captured=True, **kwargs):  # noqa: F811
    """Each rank's step line for the group's dummy step, after capture."""
    monkeypatch.setenv(parity.ENV, str(tmp_path))
    ranks = [runner(rank, **kwargs) for rank in (0, 1)]
    for r in ranks:
        if captured:
            assert r.capture_cudagraph() == (0.0, [], 0)
        else:
            r.capture_sizes_np = np.asarray(LADDER, dtype=np.int32)
    dp2(ranks[0].dummy_execution, ranks[1].dummy_execution)
    files = [tmp_path / f"dp{rank}.jsonl" for rank in (0, 1)]
    return [json.loads(line) for f in files for line in f.read_text().splitlines()]


def test_a_producer_keeping_its_drafter_runs_its_dummy_eagerly(
    dp2, tmp_path, monkeypatch  # noqa: F811
):
    """r8's real prefill0 lines: `rung` None, the inputs padded to one row."""
    lines = dummy_lines(dp2, tmp_path, monkeypatch)
    fields = ("rows", "rung", "moe_rows", "target_bs", "moe_tokens")
    assert [{f: line.get(f) for f in fields} for line in lines] == [
        {"rows": [[1, 1, True]], "rung": None, "moe_rows": 2}
        | {"target_bs": 1, "moe_tokens": 0}
    ] * 2


@pytest.mark.parametrize(
    "kwargs, rows",
    [
        ({"producer": False}, [[6, 6, True]]),
        ({"drafter": False}, [[1, 1, True]]),
        ({"q_buckets": "1"}, [[1, 1, True]]),
        ({"captured": False}, [[1, 1, True]]),
    ],
    ids=["not-a-producer", "no-drafter", "q1-bucket-recorded", "never-captured"],
)
def test_every_other_runner_replays_its_dummy_at_rung_1(
    dp2, tmp_path, monkeypatch, kwargs, rows  # noqa: F811
):
    lines = dummy_lines(dp2, tmp_path, monkeypatch, **kwargs)
    assert [(line["rows"], line["rung"], "target_bs" in line) for line in lines] == [
        (rows, 1, False)
    ] * 2


@pytest.mark.parametrize(
    "kwargs, q_lengths",
    [
        ({}, [6]),
        ({"q_buckets": "1,3"}, [1, 3, 6]),
        ({"drafter": False}, None),
        ({"tr_hybrid": True}, None),
    ],
    ids=["mtp_k-5", "dspark-q-buckets", "no-drafter", "tr-hybrid"],
)
def test_capture_states_the_decode_buckets_atom_records(kwargs, q_lengths):
    """Each ladder size at each query length; none where nothing reads them
    (no drafter) or ATOM records none (TR_HYBRID)."""
    r = runner(0, **kwargs)
    r.capture_cudagraph()
    if q_lengths is None:
        assert r.req_graph is None
    else:
        assert r.req_graph == {
            request_bucket(bs, q) for q in q_lengths for bs in LADDER
        }


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"producer": False},
        {"drafter": False},
        {"q_buckets": "1"},
        {"tr_hybrid": True},
    ],
    ids=["producer", "not-a-producer", "no-drafter", "q1-bucket-recorded", "tr-hybrid"],
)
def test_the_idle_dummy_rule_names_the_rung_the_dummy_runs_at(
    dp2, tmp_path, monkeypatch, kwargs  # noqa: F811
):
    """`run.idle_group_s` reads the rung off the config, before any capture:
    the config stating the runner's KV role and drafter, a law holding no
    vector and no term is refused at the rung each rank's dummy line states."""
    (rung,) = {
        line["rung"] for line in dummy_lines(dp2, tmp_path, monkeypatch, **kwargs)
    }
    config = runner(0, **kwargs).config
    vars(config).update(
        enable_dp_attention=True,
        kv_transfer_config=(
            {"kv_role": "kv_producer"} if kwargs.get("producer", True) else {}
        ),
        speculative_config=DSPARK if kwargs.get("drafter", True) else None,
    )

    with pytest.raises(ValueError, match=f"at rung {rung or EAGER}, where"):
        compass_run.idle_group_s({}, config)
