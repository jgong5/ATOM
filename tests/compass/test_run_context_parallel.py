# SPDX-License-Identifier: MIT
"""A ``-pcp 2`` or ``-dcp 2`` engine in a run: it reads the memory readings of
its own layout, and a step grid bundle, which states no context-parallel width,
refuses it by name. A step linear law states each context-parallel width in its
engine config above one (`step_grid.keyed`), the prefill width with whether the
routed experts shard over its group, so it runs at the width it was fitted
at and refuses another by name. Under prefill context
parallelism the walk holds one unclassified module named for it, so the step
roofline refuses each step by that name.

The deployment is `test_run_step_grid`'s Qwen3.8-27B worker on the suite's
machine document.
"""

import json

import pytest
import torch
from test_backend_step_linear import law, view
from test_backend_step_roofline import MACHINE
from test_memory_readings import META_8B
from test_run_step_grid import deployment, publish, run_file
from test_vertical_slice import _run_file

from atom.compass import run as compass_run
from atom.compass.artifacts import ArtifactRefusal
from atom.compass.backends import CostRefused
from atom.compass.backends.step_roofline import StepRooflineBackend
from atom.compass.run.modules import walk
from atom.compass.run.step_grid import keyed
from atom.distributed import pcp_utils

PCP2 = {"prefill_context_parallel_size": 2}
#: The module a walk under prefill context parallelism holds.
PCP = (
    "prefill context parallelism (each rank's share of a split prefill and the "
    "gathers over its group)"
)
DCP2 = {
    "tensor_parallel_size": 2,
    "tp_world_size": 2,
    "decode_context_parallel_size": 2,
}


def test_a_pcp2_engine_with_only_the_width_one_entry_refuses_naming_pcp(
    tmp_path, monkeypatch
):
    r = deployment(tmp_path)
    vars(r.config).update(PCP2)
    monkeypatch.setenv(compass_run.ENV, str(_run_file(tmp_path)))

    with pytest.raises(ArtifactRefusal) as refused:
        compass_run.runner(r, META_8B)
    print(f"\n{refused.value}")
    assert "no entry for memory_readings(" in str(refused.value)
    assert "the nearest entry differs in pcp" in str(refused.value)


@pytest.mark.parametrize("width", [PCP2, DCP2], ids=["pcp2", "dcp2"])
def test_a_context_parallel_engine_starts_on_its_own_layouts_entry(
    tmp_path, monkeypatch, width
):
    r = deployment(tmp_path, **width)
    monkeypatch.setenv(compass_run.ENV, str(_run_file(tmp_path)))

    compass_run.runner(r, META_8B)

    assert r.compass_readings.non_torch.total == 970_000_000


def _at(tmp_path, **width):
    """`deployment` at `width`, in a directory of its own."""
    tmp_path.mkdir(exist_ok=True)
    return deployment(tmp_path, **width)


def test_keyed_states_the_decode_width_and_its_knobs_only_above_one(tmp_path):
    one, two = _at(tmp_path / "one"), _at(tmp_path / "two", **DCP2)

    assert not {"decode_context_parallel_size", "dcp_config"} & set(keyed(one.config))
    assert keyed(two.config)["decode_context_parallel_size"] == 2
    assert keyed(two.config)["dcp_config"] == {
        "interleave_size": 1,
        "enable_query_replication": True,
        "enable_project_before_merge": True,
        "comm_backend": "auto",
    }


@pytest.mark.parametrize("merge", ["1", "0"])
def test_keyed_states_the_prefill_width_and_its_moe_merge_only_above_one(
    tmp_path, monkeypatch, merge
):
    monkeypatch.setenv("ATOM_PCP_MOE_MERGE", merge)
    one, two = _at(tmp_path / "one"), _at(tmp_path / "two", **PCP2)

    assert not {"prefill_context_parallel_size", "pcp_merge"} & set(keyed(one.config))
    assert keyed(two.config)["prefill_context_parallel_size"] == 2
    assert keyed(two.config)["pcp_merge"] is (merge == "1")


def _law_run(tmp_path, monkeypatch, fitted_at) -> None:
    """Point the run at a run file holding a step linear law fitted under
    `fitted_at`'s engine config."""
    run = json.loads(_run_file(tmp_path).read_text())
    del run["step_stub"]
    stated = law() | {"engine_config": keyed(fitted_at.config)}
    (tmp_path / "run.json").write_text(json.dumps(run | {"step_linear": stated}))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))


@pytest.mark.parametrize("width", [DCP2, PCP2], ids=["dcp2", "pcp2"])
def test_a_step_linear_law_runs_at_the_context_parallel_width_it_was_fitted_at(
    tmp_path, monkeypatch, width
):
    r = deployment(tmp_path, **width)
    _law_run(tmp_path, monkeypatch, r)

    compass_run.runner(r, META_8B)

    assert r.compass_readings.non_torch.total == 970_000_000


@pytest.mark.parametrize(
    "fitted, here",
    [(DCP2, {}), ({}, DCP2), (PCP2, {}), ({}, PCP2)],
    ids=["dcp2-1", "dcp1-2", "pcp2-1", "pcp1-2"],
)
def test_a_step_linear_law_refuses_another_context_parallel_width_by_name(
    tmp_path, monkeypatch, fitted, here
):
    r = deployment(tmp_path, **here)
    _law_run(tmp_path, monkeypatch, _at(tmp_path / "fit", **fitted))

    with pytest.raises(ValueError) as refused:
        compass_run.runner(r, META_8B)
    print(f"\n{refused.value}")
    assert "fitted under another engine config" in str(refused.value)
    name = next(n for n in (fitted or here) if "context" in n)
    stated = (2, None) if fitted else (None, 2)
    assert "{} {!r} in the law and {!r} here".format(name, *stated) in str(
        refused.value
    )


# A step linear law states each width (above); a bundle states neither.
@pytest.mark.parametrize("width", [PCP2, DCP2], ids=["pcp2", "dcp2"])
def test_a_step_grid_bundle_refuses_a_context_parallel_engine_by_name(
    tmp_path, monkeypatch, width
):
    r = deployment(tmp_path, **width)
    publish(tmp_path, r)
    run_file(tmp_path, monkeypatch)

    with pytest.raises(ValueError) as refused:
        compass_run.runner(r, META_8B)
    print(f"\n{refused.value}")
    name, value = next((n, v) for n, v in width.items() if "context" in n)
    backend = compass_run.STEP_GRID
    assert f"run file's {backend} is measured at context-parallel width 1" in str(
        refused.value
    )
    assert f"{name} {value}" in str(refused.value)


def _linear():
    """A tree of one bf16 linear, which the step roofline prices alone."""
    linear = torch.nn.Linear(16, 32, dtype=torch.bfloat16, device="meta")
    return torch.nn.Sequential(linear)


@pytest.mark.parametrize("pcp", [False, True], ids=["pcp1", "pcp2"])
def test_a_walk_holds_a_module_named_for_prefill_context_parallelism_under_it_alone(
    monkeypatch, pcp
):
    monkeypatch.setattr(pcp_utils, "pcp_is_enabled", lambda: pcp)

    modules = walk(_linear())

    named = [(PCP, "unclassified")] if pcp else []
    assert [(m.name, m.kind) for m in modules] == [("0", "gemm"), *named]


@pytest.mark.parametrize(
    "batch",
    [view((4096, 4096, False)), view((1, 900, True))],
    ids=["prefill", "decode"],
)
def test_under_prefill_context_parallelism_the_roofline_refuses_each_step_by_name(
    monkeypatch, batch
):
    monkeypatch.setattr(pcp_utils, "pcp_is_enabled", lambda: True)
    roofline = StepRooflineBackend(MACHINE, walk(_linear()))

    with pytest.raises(CostRefused) as refused:
        roofline.price(batch)
    print(f"\n{refused.value}")
    assert str(refused.value).endswith(f"unclassified modules: {PCP})")
