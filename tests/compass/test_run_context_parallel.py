# SPDX-License-Identifier: MIT
"""A ``-pcp 2`` or ``-dcp 2`` engine in a run: it reads the memory readings of
its own layout, and a step grid bundle, which states no context-parallel width,
refuses it by name. A step linear law states either context-parallel width in
its engine config (`step_grid.keyed`), and with the prefill width the MoE merge
switch where off its default, so it runs at the width it was fitted at and
refuses another width, or the other merge, by name; the host laws' and memory
readings' keys tell them apart too. Under prefill context parallelism the walk
holds one unclassified module named for it, so the step roofline refuses each
step by that name.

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

from atom.distributed import pcp_utils
from compass.cost.artifacts import ArtifactRefusal
from compass.engines.atom import run as compass_run
from compass.engines.atom.run import memory
from compass.engines.atom.run.modules import walk
from compass.engines.atom.run.step_grid import keyed
from compass.pricing import CostRefused
from compass.pricing.roofline.step_roofline import StepRooflineBackend

PCP2 = {"prefill_context_parallel_size": 2}
#: ATOM's switch that splits a MoE's experts over the PCP group too, on by default.
MERGE = "ATOM_PCP_MOE_MERGE"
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


def _law_run(tmp_path, monkeypatch, fitted_at) -> None:
    """Point the run at a run file holding a step linear law fitted under
    `fitted_at`'s engine config."""
    run = json.loads(_run_file(tmp_path).read_text())
    del run["step_stub"]
    stated = law() | {"engine_config": keyed(fitted_at.config)}
    (tmp_path / "run.json").write_text(json.dumps(run | {"step_linear": stated}))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))


def test_a_step_linear_law_runs_at_the_decode_width_it_was_fitted_at(
    tmp_path, monkeypatch
):
    r = deployment(tmp_path, **DCP2)
    _law_run(tmp_path, monkeypatch, r)

    compass_run.runner(r, META_8B)

    assert r.compass_readings.non_torch.total == 970_000_000


@pytest.mark.parametrize("fitted, here", [(DCP2, {}), ({}, DCP2)], ids=["2-1", "1-2"])
def test_a_step_linear_law_refuses_another_decode_width_by_name(
    tmp_path, monkeypatch, fitted, here
):
    r = deployment(tmp_path, **here)
    _law_run(tmp_path, monkeypatch, _at(tmp_path / "fit", **fitted))

    with pytest.raises(ValueError) as refused:
        compass_run.runner(r, META_8B)
    print(f"\n{refused.value}")
    assert "fitted under another engine config" in str(refused.value)
    stated = (2, None) if fitted else (None, 2)
    assert "decode_context_parallel_size {!r} in the law and {!r} here".format(
        *stated
    ) in str(refused.value)


def _merge(monkeypatch, value) -> None:
    """This process's `MERGE`: `value`, or unset at None."""
    if value is None:
        monkeypatch.delenv(MERGE, raising=False)
    else:
        monkeypatch.setenv(MERGE, value)


def test_keyed_states_the_prefill_width_only_above_one_and_the_merge_only_off(
    tmp_path, monkeypatch
):
    _merge(monkeypatch, None)
    one, two = _at(tmp_path / "one"), _at(tmp_path / "two", **PCP2)
    plain, default = keyed(one.config), keyed(two.config)
    _merge(monkeypatch, "1")
    stated_default = keyed(two.config)
    _merge(monkeypatch, "0")
    off = keyed(two.config)

    assert "prefill_context_parallel_size" not in plain
    assert default == plain | PCP2
    assert stated_default == default
    assert off == default | {"env": default["env"] | {MERGE: "0"}}


def test_the_host_and_memory_keys_tell_the_prefill_width_and_the_merge_apart(
    tmp_path, monkeypatch
):
    _merge(monkeypatch, None)
    one, two = _at(tmp_path / "one"), _at(tmp_path / "two", **PCP2)
    keys = [
        (compass_run.host_key(r.config), memory.key_fields(r.config))
        for r in (one, two)
    ]
    _merge(monkeypatch, "0")
    keys.append((compass_run.host_key(two.config), memory.key_fields(two.config)))
    (host_one, mem_one), (host_two, mem_two), (host_off, mem_off) = keys

    assert host_two == host_one | {"engine": host_one["engine"] | PCP2}
    engines = [json.loads(m.pop("engine_config")) for m in (mem_one, mem_two, mem_off)]
    assert engines[1] == engines[0] | PCP2
    assert mem_two == mem_one | {"pcp": 2}
    off = engines[1] | {"env": engines[1]["env"] | {MERGE: "0"}}
    assert host_off == host_two | {"engine": host_two["engine"] | {"env": off["env"]}}
    assert (engines[2], mem_off) == (off, mem_two)


def test_a_step_linear_law_runs_at_the_prefill_width_it_was_fitted_at(
    tmp_path, monkeypatch
):
    r = deployment(tmp_path, **PCP2)
    _law_run(tmp_path, monkeypatch, r)

    compass_run.runner(r, META_8B)

    assert r.compass_readings.non_torch.total == 970_000_000


@pytest.mark.parametrize("fitted, here", [(PCP2, {}), ({}, PCP2)], ids=["2-1", "1-2"])
def test_a_step_linear_law_refuses_another_prefill_width_by_name(
    tmp_path, monkeypatch, fitted, here
):
    r = deployment(tmp_path, **here)
    _law_run(tmp_path, monkeypatch, _at(tmp_path / "fit", **fitted))

    with pytest.raises(ValueError) as refused:
        compass_run.runner(r, META_8B)
    print(f"\n{refused.value}")
    assert "fitted under another engine config" in str(refused.value)
    stated = (2, None) if fitted else (None, 2)
    assert "prefill_context_parallel_size {!r} in the law and {!r} here".format(
        *stated
    ) in str(refused.value)


@pytest.mark.parametrize("fitted, here", [(None, "0"), ("0", None)], ids=["1-0", "0-1"])
def test_a_step_linear_law_at_pcp_2_refuses_the_other_moe_merge_by_name(
    tmp_path, monkeypatch, fitted, here
):
    _merge(monkeypatch, fitted)
    _law_run(tmp_path, monkeypatch, _at(tmp_path / "fit", **PCP2))
    _merge(monkeypatch, here)
    r = deployment(tmp_path, **PCP2)

    with pytest.raises(ValueError) as refused:
        compass_run.runner(r, META_8B)
    print(f"\n{refused.value}")
    assert "fitted under another engine config" in str(refused.value)
    assert f"env {MERGE} {fitted!r} in the law and {here!r} here" in str(refused.value)


# A step linear law states either width (above); a bundle states neither.
@pytest.mark.parametrize(
    "width", [PCP2, DCP2], ids=["step_grid-pcp2", "step_grid-dcp2"]
)
def test_a_measured_backend_refuses_a_context_parallel_engine_by_name(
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
