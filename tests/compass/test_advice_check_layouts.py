# SPDX-License-Identifier: MIT
"""Phase one of a budget space, `compass advice SPACE OUT --layouts`: each
side's layouts resolved once, many a child, ATOM's refusals verbatim, the
layouts ATOM resolves alike one, then each judged once: under the step
roofline its readings first and the meta build's classification only where
they are at their key, under step linear laws as an instance is judged; all
written into ``layouts.json`` and printed, nothing started or simulated.

The configuration and the start stub are `test_advice_check`'s, the walk of
the model's modules `test_advice_roofline`'s; ATOM's resolution is a stand-in
that runs TP alone, refusing every other width, and reads no variable.
"""

import itertools
import json
from types import SimpleNamespace

import platforms
import pytest
from test_advice_check import starts, stubbed  # noqa: F401  (a fixture)
from test_advice_roofline import walked  # noqa: F401  (a fixture)
from test_backend_step_roofline_v4 import EP_OFF
from test_memory_readings import publish_readings
from test_run_lacking import A0, B0, OVERLAPPED, TBO, WHOLE
from test_run_step_grid import DOCUMENT

from compass.cost import node
from compass.cost.artifacts import ArtifactStore
from compass.cost.spec import MachineSpec
from compass.engines.atom import run as compass_run
from compass.engines.atom.advice import check
from compass.engines.atom.drive import lacking, reuse, runfile
from compass.engines.atom.drive import run as drive_run
from compass.pricing.roofline.step_roofline import Module
from compass.tools import cli
from compass.tools.advice import layouts, simulate, space

#: Why the stand-in refuses a layout, as ATOM's config would.
REFUSED = "this model runs TP alone"


def tp_alone(config, atom_args):
    """`config` at the TP ATOM's arguments state; any other width refused."""
    given = runfile._engine_args(atom_args)
    widths = (
        given.pipeline_parallel_size,
        given.prefill_context_parallel_size,
        given.decode_context_parallel_size,
    )
    if given.enable_dp_attention or given.enable_expert_parallel or max(widths) > 1:
        raise ValueError(REFUSED)
    tp = given.tensor_parallel_size
    return SimpleNamespace(
        **vars(config) | {"tensor_parallel_size": tp, "tp_world_size": tp}
    )


@pytest.fixture
def resolving(stubbed, walked, monkeypatch):  # noqa: F811
    """Each resolution `tp_alone`'s, its calls by ATOM's arguments, and each
    child the check hands many layouts, by the layouts it takes."""
    held = SimpleNamespace(resolved=[], children=[], walked=walked)
    # As a side's start runs, and its readings were published under.
    monkeypatch.setenv("AITER_LOG_LEVEL", "WARNING")

    def resolve(atom_args, arch):
        held.resolved.append(tuple(atom_args))
        return tp_alone(stubbed.config, atom_args)

    here = node._child

    def child(fn, *args):
        if fn is check._resolving_many:
            held.children.append(len(args[1]))
        return here(fn, *args)

    monkeypatch.setattr(drive_run, "_declared", resolve)
    monkeypatch.setattr(node, "_child", child)
    return held


def budget_space(tmp_path, backend=compass_run.STEP_ROOFLINE, **fields) -> dict:
    """A budget space of 3 GPUs on one node, so each layout takes at most 2,
    on the suite's platform; its file in ``space.json``."""
    flags = platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)
    given = {
        "model": str(tmp_path),
        "machine": {"device": flags[1], "ptl": flags[3]},
        "store": str(tmp_path / "store"),
        "backend": backend,
        "workload": {
            "traces": str(tmp_path / "traces.jsonl"),
            "select": "agentx",
            "concurrency": [8],
        },
        "budget": {"gpus": 3, "nodes": 1},
        "common": {"basis": "a recipe"},
    } | fields
    (tmp_path / "space.json").write_text(json.dumps(given))
    return given


def listed(tmp_path) -> dict:
    """`compass advice SPACE OUT --layouts`; the layouts it writes."""
    cli.main(
        ["advice", str(tmp_path / "space.json"), str(tmp_path / "out"), "--layouts"]
    )
    return json.loads((tmp_path / "out" / check.LAYOUTS).read_text())


def _named(laid: list) -> dict:
    return {one["name"]: one for one in laid}


def test_each_layout_is_resolved_once_and_judged_readings_first_on_the_roofline(
    tmp_path, stubbed, resolving, capsys  # noqa: F811
):
    budget_space(tmp_path)
    publish_readings(tmp_path / "store", tp_alone(stubbed.config, ["-tp", "1"]))

    held = listed(tmp_path)

    expansion = space.expand(tmp_path / "space.json")
    generated = sum(len(v) for v in expansion["layouts"].values())
    # Each layout resolved once, the layouts of one side and variables a child.
    assert len(resolving.resolved) == generated
    assert sorted(resolving.children) == sorted(
        sum(1 for o in laid if bool(o["env"]) is icp)
        for laid in held["sides"].values()
        for icp in (False, True)
    )
    for laid in held["sides"].values():
        named = _named(laid)
        assert named["TP1"]["state"] == "searchable", named["TP1"]["why"]
        assert named["TP1.ICP"]["state"] == "the same as"
        assert named["TP1.ICP"]["same_as"] == ["TP1", False]
        assert named["TP2"]["state"] == "lacking readings"
        (command,) = named["TP2"]["made_by"]
        assert "compass measure memory --gpu G --out D --store " in command
        assert named["TP2.ICP"]["same_as"] == ["TP2", False]
        assert named["DEP1"]["state"] == "refused"
        assert named["DEP1"]["why"] == [f"ATOM's config: ValueError: {REFUSED}"]
        assert named["TP2"]["args"][-2:] == ["--tensor-parallel-size", "2"]
        assert named["TP1.ICP"]["env"] == {layouts.INDEXER_CP: "1"}
    # The meta build only where the readings are at their key: TP1, a side.
    assert len(resolving.walked.calls) == 2
    # Nothing started or simulated.
    out = tmp_path / "out"
    assert starts(tmp_path) == [] and not (out / simulate.SIMULATED).exists()
    said = capsys.readouterr().out.splitlines()
    assert said[0] == held["rule"]
    assert "  searchable: TP1" in said
    assert any(line.startswith("  lacking readings: TP2: ") for line in said)
    assert f"  refused: ATOM's config: ValueError: {REFUSED}: " in "\n".join(said)
    assert any(
        line.startswith("  the same as another: TP1.ICP as TP1") for line in said
    )
    assert held["pairs"] == {}


def test_a_layout_lacking_readings_is_never_built_on_the_meta_device(
    tmp_path, resolving
):
    budget_space(tmp_path)

    held = listed(tmp_path)

    states = [o["state"] for laid in held["sides"].values() for o in laid]
    for laid in held["sides"].values():
        assert _named(laid)["TP2"]["state"] == "lacking readings"
    built = resolving.walked.calls
    tp2 = ("--tensor-parallel-size", "2")
    assert not [a for a in built if tp2 in itertools.pairwise(a)]
    assert len(built) == states.count("searchable")


def test_a_layout_measured_into_out_s_readings_store_is_searchable_from_there(
    tmp_path, stubbed, resolving  # noqa: F811
):
    budget_space(tmp_path)
    publish_readings(tmp_path / "store", tp_alone(stubbed.config, ["-tp", "1"]))
    # TP2's readings where a printed command measures them past a stale entry.
    measured = tmp_path / "out" / check.CAL / f"{check.READINGS}@0" / "store"
    publish_readings(measured, tp_alone(stubbed.config, ["-tp", "2"]))

    held = listed(tmp_path)

    for laid in held["sides"].values():
        named = _named(laid)
        assert (named["TP1"]["state"], named["TP2"]["state"]) == ("searchable",) * 2
        assert named["TP2"]["made_by"] == []


def test_a_side_with_no_speculative_words_takes_the_recipe_s_mtp_each_layout_once(
    tmp_path, stubbed, resolving  # noqa: F811
):
    # The prefill side states speculative words, the decode side none: each
    # side's layouts are listed once, with them.
    rule = {"when": {"side": "prefill", "mtp": True}, "args": {"--max-num-seqs": 64}}
    budget_space(tmp_path, layouts=[rule])
    publish_readings(tmp_path / "store", tp_alone(stubbed.config, ["-tp", "1"]))

    held = listed(tmp_path)

    for laid in held["sides"].values():
        assert {o["mtp"] for o in laid} == {True}
        assert len(_named(laid)) == len(laid)
    decode = _named(held["sides"]["decode"])
    assert decode["TP1"]["state"] == "searchable"
    assert decode["TP1.ICP"]["same_as"] == ["TP1", True]


def test_a_layout_the_roofline_leaves_unclassified_is_refused_with_its_line(
    tmp_path, stubbed, resolving  # noqa: F811
):
    from test_advice_roofline import LEFT

    from compass.pricing.roofline.step_roofline import UNCLASSIFIED, Module

    budget_space(tmp_path)
    publish_readings(tmp_path / "store", tp_alone(stubbed.config, ["-tp", "1"]))
    resolving.walked.modules.append(Module("Mystery at b", UNCLASSIFIED))

    held = listed(tmp_path)

    for laid in held["sides"].values():
        tp1 = _named(laid)["TP1"]
        assert (tp1["state"], tp1["why"]) == ("refused", [LEFT])


@pytest.fixture
def fp32(resolving):
    """An fp32 product in the walk; the line refusing it on `A0` and the suite's."""
    from compass.pricing.roofline.step_roofline import Module

    resolving.walked.modules.append(Module("gemm at b", "gemm", (8, 8), "fp32"))
    return (
        "the step roofline refuses steps it is asked for: gemm reads "
        "device.compute.fp32_flops, device.compute.derate.fp32, which the machine "
        "spec does not state"
    )


def test_a_layout_the_platform_states_no_rate_for_is_refused_naming_it(
    tmp_path, stubbed, fp32  # noqa: F811
):
    budget_space(tmp_path)
    publish_readings(tmp_path / "store", tp_alone(stubbed.config, ["-tp", "1"]))

    for laid in listed(tmp_path)["sides"].values():
        tp1 = _named(laid)["TP1"]
        assert (tp1["state"], tp1["why"]) == ("refused", [fp32])


def test_an_instance_looked_up_on_two_platforms_takes_a_verdict_on_each(tmp_path, fp32):
    one, seen = {"args": ["--model", str(tmp_path)], "env": {}}, {}
    said = []
    for document in (A0, B0):
        store = ArtifactStore(tmp_path / document["name"])
        given = store, MachineSpec.from_mapping(document), None, seen, (None,) * 4
        law, _ = check._judged(*given, True, "server", one)
        said.append(law["reason"])

    assert said == [fp32, check.CLASSIFIED]


def test_an_instance_on_each_transport_takes_a_verdict_of_its_own(
    tmp_path, stubbed, resolving, monkeypatch  # noqa: F811
):
    dims = (*EP_OFF[:7], 1, *EP_OFF[8:])
    low, seen, said = ["--all2all-backend", "low-latency"], {}, []

    def walk(atom_args, arch, stage=0):
        split = dims if low[1] in atom_args else EP_OFF
        return [Module("experts", "moe", split, "fp4", ranks=2, layer=0)]

    monkeypatch.setattr("compass.engines.atom.run.modules.walked", walk)
    vars(stubbed.config).update(vars(WHOLE) | TBO)
    given = ArtifactStore(tmp_path / "b0"), MachineSpec.from_mapping(B0), None, seen
    for args in ([], low):
        one = {"args": ["--model", str(tmp_path), *args], "env": {}}
        law, _ = check._judged(*given, (None,) * 4, True, "server", one)
        said.append(law["reason"])

    assert said == [check.CLASSIFIED, OVERLAPPED]


def test_under_step_linear_laws_a_layout_lacks_its_law_with_its_side_s_fits(
    tmp_path, stubbed, resolving  # noqa: F811
):
    budget_space(tmp_path, backend=compass_run.STEP_LINEAR)
    publish_readings(tmp_path / "store", tp_alone(stubbed.config, ["-tp", "1"]))

    held = listed(tmp_path)

    for side, laid in held["sides"].items():
        tp1 = _named(laid)["TP1"]
        assert tp1["state"] == "lacking a law"
        assert tp1["made_by"] == [
            lacking.SIDE_LAW.format(fit=f, side=side) for f in lacking.FITS.values()
        ]
        tp2 = _named(laid)["TP2"]
        assert tp2["state"] == "lacking a law" and len(tp2["made_by"]) == 3
    assert resolving.walked.calls == []


def test_a_tree_that_is_not_the_head_refuses_every_layout(
    tmp_path, resolving, monkeypatch
):
    budget_space(tmp_path)
    taken = reuse.head()
    monkeypatch.setattr(reuse, "head", lambda commit=None: taken | {"atom": "0" * 64})

    held = listed(tmp_path)

    whys = {w for laid in held["sides"].values() for o in laid for w in o["why"]}
    assert len(whys) == 1 and "only the head is supported" in whys.pop()
    assert resolving.resolved == []


def test_a_space_with_no_budget_refuses_layouts_by_name(
    tmp_path, stubbed  # noqa: F811
):
    given = budget_space(tmp_path)
    del given["budget"]
    given["dimensions"] = {"config": {"a": {"deployment": "1p1d"}}}
    given["slo"] = {}
    (tmp_path / "space.json").write_text(json.dumps(given))

    with pytest.raises(SystemExit, match="--layouts: .* states no budget"):
        listed(tmp_path)

    assert not (tmp_path / "out").exists()
