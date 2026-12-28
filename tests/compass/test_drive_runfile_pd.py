# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The run file `drive.runfile` builds for a prefill-decode deployment."""

import argparse
import dataclasses
import json

import platforms
import pytest
from test_memory_readings import DOCUMENT

from compass.core.runfile import SERVED_MODEL_NAME
from compass.engines.atom import run as compass_run
from compass.engines.atom import topology
from compass.engines.atom.drive import runfile
from compass.pricing.step.step_stub import Coefficients


@pytest.mark.parametrize(
    "given,written",
    [
        ("10", 10.0),
        ("decode=4", {"decode": 4.0}),
        ("decode=4,prefill=0.5", {"prefill": 0.5, "decode": 4.0}),
    ],
    ids=["whole", "decode", "both"],
)
def test_a_prefill_decode_run_file_holds_the_kv_blocks_factor_whole_or_by_side(
    tmp_path, given, written
):
    stub = tmp_path / "stub.json"
    stub.write_text(json.dumps(dataclasses.asdict(Coefficients())))
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)
    flags = ["--step-stub", str(stub), "--kv-blocks-factor", given]
    flags += platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)
    args = parser.parse_args([*flags, "--store", str(tmp_path / "store")])
    model = ["--model", str(tmp_path)]

    run = runfile.prefill_decode(args, model, model, "intra_node")

    # In prefill, decode order whatever the flag's.
    held = run[compass_run.KV_BLOCKS_FACTOR]
    assert json.dumps(held) == json.dumps(written)


def test_a_prefill_decode_run_file_reads_each_side_s_width_and_the_router_s_cost(
    tmp_path,
):
    stub = tmp_path / "stub.json"
    stub.write_text(json.dumps(dataclasses.asdict(Coefficients())))
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)
    flags = ["--step-stub", str(stub), *platforms.network(DOCUMENT, tmp_path)]
    flags += platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)
    args = parser.parse_args([*flags, "--store", str(tmp_path / "store")])
    model = ["--model", str(tmp_path)]

    run = runfile.prefill_decode(
        args, [*model, "-tp", "2", "--enable-dp-attention"], model, "inter_node"
    )

    assert "data_parallel_size" not in run
    assert topology._widths(run) == (2, 1)
    # No host laws state the router's hop: it takes the floor.
    assert run["router_s"] is None
    assert run["kv_link"] == "inter_node"
    table = compass_run.channel_table(run)
    lps = {lp.name for lp in table.registry.ids()}
    assert lps == {"traffic", "frontend-P", "engine-P", "frontend-D", "engine-D"}
    write = [f"engine-D->engine-P:kv_write_req#dp0.dp{p}" for p in (0, 1)]
    assert [table.lookahead(c) for c in write] == [topology.HOP_FLOOR_S] * 2
    relay = table.lookahead("frontend-P->frontend-D:relay")
    assert relay == topology.HOP_FLOOR_S


def _stubbed(tmp_path):
    stub = tmp_path / "stub.json"
    stub.write_text(json.dumps(dataclasses.asdict(Coefficients())))
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)
    flags = [
        "--step-stub",
        str(stub),
        *platforms.flags(tmp_path / "store", DOCUMENT, tmp_path),
    ]
    return parser.parse_args([*flags, "--store", str(tmp_path / "store")])


@pytest.mark.parametrize(
    "prefill, decode",
    [
        (None, None),
        ("/models/m", "/models/m"),
        ("/models/m", None),
        (None, "/models/m"),
        ("/models/m", "/models/n"),
    ],
    ids=["neither", "both", "prefill-only", "decode-only", "two"],
)
def test_a_prefill_decode_run_file_states_the_one_name_both_sides_serve_under(
    tmp_path, prefill, decode
):
    """The client names one model and each side answers 400 to another: the
    sides give one --served-model-name, which the run file states, or none.
    Two, or one and none, refuse naming both."""
    model = ["--model", str(tmp_path)]
    named = [
        [*model, *(("--served-model-name", n) if n else ())] for n in (prefill, decode)
    ]
    if prefill != decode:
        with pytest.raises(ValueError, match="the prefill instance gives") as refused:
            runfile.prefill_decode(_stubbed(tmp_path), *named, "intra_node")
        message = str(refused.value)
        for n in (prefill, decode):
            assert (f"--served-model-name {n}" if n else "none") in message
        return

    run = runfile.prefill_decode(_stubbed(tmp_path), *named, "intra_node")

    assert run.get(SERVED_MODEL_NAME) == prefill
    assert (SERVED_MODEL_NAME in run) is (prefill is not None)
