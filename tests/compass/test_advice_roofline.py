# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass advice` on a space naming the step roofline its backend: no law is
judged and no calibration named, readings are judged as under a law, a module
the roofline leaves unclassified refuses its candidate with `compass run
--check`'s line, and each start runs a command whose flags `runfile.build`, or
on xPyD `runfile.deployment`, reads as a run priced by the step roofline alone.

The configuration and the recording stub are `test_advice_check`'s, with no
law anywhere; the walk of the model's modules is a stand-in, read in this
process.
"""

import argparse
import json
from types import SimpleNamespace

import platforms
import pytest
from test_advice_check import NETWORK, starts, stubbed  # noqa: F401  (a fixture)
from test_advice_results import COVERAGE, made
from test_memory_readings import publish_readings
from test_run_step_grid import DOCUMENT

from compass.cost import node
from compass.engines.atom import run as compass_run
from compass.engines.atom import topology
from compass.engines.atom.advice import check
from compass.engines.atom.drive import runfile
from compass.pricing.roofline.step_roofline import UNCLASSIFIED, Module
from compass.tools import cli
from compass.tools.advice import dashboard, results, space

FLOOR = topology.HOP_FLOOR_S
#: What `lacking` prints of the stand-in's unclassified module.
LEFT = (
    "the step roofline refuses each step it is asked for, leaving these modules "
    "unclassified: Mystery at b"
)


@pytest.fixture
def walked(stubbed, monkeypatch):  # noqa: F811
    """The stand-in walk of each build, its calls recorded, its module
    priced on the suite's platform, here with a kernel floor, and each a test
    adds beside it; every child in this process."""
    monkeypatch.setitem(DOCUMENT["device"], "kernel_floor_s", 1.5e-6)
    held = SimpleNamespace(calls=[], modules=[Module("gemm at a", "gemm", (8, 8))])

    def walk(atom_args, arch, stage=0):
        held.calls.append(atom_args)
        return held.modules

    monkeypatch.setattr("compass.engines.atom.run.modules.walked", walk)
    monkeypatch.setattr(node, "_child", lambda fn, *args: fn(*args))
    return held


def advise(tmp_path, dimensions: dict, **machine) -> dict:
    """`compass advice` on `dimensions`' candidates at concurrencies 1 and 4,
    the step roofline the backend, on the suite's platform with `machine`'s
    fields; the states it writes."""
    flags = platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)
    given = {
        "model": str(tmp_path),
        "machine": {"device": flags[1], "ptl": flags[3]} | machine,
        "store": str(tmp_path / "store"),
        "backend": compass_run.STEP_ROOFLINE,
        "workload": {
            "traces": str(tmp_path / "traces.jsonl"),
            "select": "agentx",
            "concurrency": [1, 4],
        },
        "slo": {},
        "common": {"basis": "a recipe"},
        "dimensions": {"config": dimensions},
    }
    (tmp_path / "space.json").write_text(json.dumps(given))
    cli.main(["advice", str(tmp_path / "space.json"), str(tmp_path / "out")])
    return json.loads((tmp_path / "out" / check.STATES).read_text())


def small(tmp_path, **fields) -> dict:
    """The expansion of a one-candidate space with `fields`."""
    given = {
        "model": "/m",
        "machine": {"device": "mi355x", "ptl": "disabled"},
        "store": "/s",
        "workload": {"traces": "/t.jsonl", "select": "agentx", "concurrency": [1]},
        "slo": {},
        "common": {"basis": "a recipe"},
        "dimensions": {"config": {"a": {}}},
    } | fields
    (tmp_path / "space.json").write_text(json.dumps(given))
    return space.expand(tmp_path / "space.json")


@pytest.mark.parametrize(
    "backend", [None, compass_run.STEP_LINEAR, compass_run.STEP_ROOFLINE]
)
def test_a_space_names_its_backend_and_one_naming_none_takes_step_linear_laws(
    tmp_path, backend
):
    given = {"backend": backend} if backend else {}

    assert small(tmp_path, **given)["backend"] == (backend or compass_run.STEP_LINEAR)


@pytest.mark.parametrize("backend", ["op_graph", True])
def test_another_backend_is_refused_by_name(tmp_path, backend):
    with pytest.raises(ValueError) as refused:
        small(tmp_path, backend=backend)

    assert str(refused.value).endswith(
        "space.json: backend takes step_linear or step_roofline"
    )


def test_under_the_step_roofline_no_law_is_judged_and_each_start_takes_it_alone(
    tmp_path, stubbed, walked, capsys  # noqa: F811
):
    store, out = tmp_path / "store", tmp_path / "out"

    found = advise(tmp_path, {"a": {"per_concurrency": {"--max-model-len": 512}}})

    # With no law anywhere, which step linear laws would send to calibrate.
    a = found["a"]
    assert (a["state"], a["points"]["a-c4"]["state"]) == ("searchable", "searchable")
    measure = f"compass measure memory --gpu G --out D --store {store} -- --model "
    measure += f"{tmp_path} --max-model-len 512"
    c1 = a["points"]["a-c1"]
    assert (c1["state"], c1["made_by"]) == ("missing readings", [measure])
    assert "no entry for memory_readings" in c1["why"][0]
    judged = json.loads((out / check.REUSE).read_text())["candidates"]["a"]
    classified = {"verdict": "classified", "requirement": None}
    classified["reason"] = check.CLASSIFIED
    for verdicts in judged["points"].values():
        assert verdicts["law"] == {}
        assert verdicts[check.ROOFLINE] == {"server": classified}
    # One walk an instance: each point's own --max-model-len.
    assert len(walked.calls) == 2
    machine = json.loads((out / "candidates.json").read_text())["machine"]
    (call,) = starts(tmp_path)
    assert call["argv"] == [
        *("run", "--device", machine["device"], "--ptl", machine["ptl"]),
        *("--store", str(store), "--step-roofline"),
        *("--out", str(out / "starts/a-c4"), "--", "--model", str(tmp_path)),
        *("--max-model-len", "2048"),
    ]
    printed = capsys.readouterr().out
    assert f"  roofline server: classified: {check.CLASSIFIED}\n" in printed
    for written in (printed, *(p.read_text() for p in out.glob("*.json"))):
        assert "calibrate.sh" not in written and "law server" not in written


def test_a_module_the_roofline_leaves_unclassified_refuses_with_the_check_s_line(
    tmp_path, stubbed, walked, capsys  # noqa: F811
):
    walked.modules.append(Module("Mystery at b", UNCLASSIFIED))

    found = advise(tmp_path, {"a": {}})

    assert found["a"] == {
        "state": "refused",
        "why": [LEFT],
        "made_by": [],
        "points": {},
    }
    assert f"  roofline server: refused: {LEFT}\n" in capsys.readouterr().out
    assert starts(tmp_path) == []


def deployed(argv: list) -> tuple:
    """The flags `deploy.sh run`'s `argv` parses into and the run file it
    builds, as the script hands them and each instance's ATOM arguments to
    `runfile.deployment`, its KV over the network on this node."""
    flags = argv[2 : argv.index("--prefill")]
    flags.remove("--kv-over-network")
    sides, side = {"prefill": [], "decode": []}, None
    for word in argv[argv.index("--prefill") : argv.index("--router")]:
        if word in ("--prefill", "--decode"):
            side = word[2:]
            sides[side].append(None)
        elif sides[side][-1] is not None:
            sides[side][-1].append(word)
        elif word == "--":
            sides[side][-1] = []
    named = {s: [(f"{s}{k}", None) for k in range(len(v))] for s, v in sides.items()}
    router = argv[argv.index("--router") + 2 :]
    args = runfile.deployment_parser().parse_args(flags)
    given = sides["prefill"][0], sides["decode"][0], "inter_node", named, router
    return args, runfile.deployment(args, *given, True)


def test_each_start_s_flags_build_a_run_file_priced_by_the_step_roofline_alone(
    tmp_path, stubbed, walked, monkeypatch  # noqa: F811
):
    # A side's readings key holds the AITER_LOG_LEVEL deploy.sh sets.
    monkeypatch.setenv("AITER_LOG_LEVEL", "WARNING")
    publish_readings(tmp_path / "store", stubbed.config)
    shapes = {"single": {}} | {s: {"deployment": s} for s in ("1p1d", "2p1d")}

    found = advise(tmp_path, shapes, network=NETWORK)

    assert [found[s]["state"] for s in shapes] == ["searchable"] * 3
    calls = {call["argv"][0]: call["argv"] for call in starts(tmp_path)}
    one = calls.pop("run")
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)
    args = parser.parse_args(one[1 : one.index("--out")])
    built = {"single": (args, runfile.build(args, one[one.index("--") + 1 :]))}
    for at, argv in calls.items():
        built[at.rsplit("/", 1)[1].split("-")[0]] = deployed(argv)
    stated = runfile._stated({compass_run.STEP_ROOFLINE: True})
    for shape, (args, run) in built.items():
        assert runfile.named_backend(args) == compass_run.STEP_ROOFLINE, shape
        assert (run["step_roofline"], run["backend"]) == (True, stated), shape
        assert not run.keys() & {"step_linear", "host"}, shape
        assert run.get("router_s") is None, shape
    _, run = built["2p1d"]
    assert (run["prefill_instances"], run["router_in_s"]) == (2, FLOOR / 2)
    assert compass_run.ROUTER in compass_run.channel_table(run).registry.ids()


def test_the_results_and_dashboard_name_the_backend_and_a_coverage_report_no_command(
    tmp_path,
):
    expansion = small(
        tmp_path,
        backend=compass_run.STEP_ROOFLINE,
        dimensions={"config": {"a": {}, "p": {"deployment": "1p1d"}}},
    )
    out = tmp_path / "out"
    (out / "runs").mkdir(parents=True)
    classified = {"verdict": "classified", "requirement": None, "reason": ""}
    judged, found = {"candidates": {}}, {}
    for p in expansion["points"]:
        priced = dict.fromkeys(p["instances"], classified)
        verdicts = {"law": {}, check.ROOFLINE: priced, "readings": {}}
        judged["candidates"][p["candidate"]] = {"points": {p["name"]: verdicts}}
        searchable = {"state": "searchable"}
        found[p["candidate"]] = searchable | {"points": {p["name"]: searchable}}
    sides = {"prefill": (1, 1), "decode": (1, 1)}
    runs = {
        "a-c1": made(out / "runs/a-c1", 1, tp=2),
        "p-c1": made(out / "runs/p-c1", 1, sides=sides, summary=COVERAGE),
    }
    outcome = {"points": {}}
    for name, run in runs.items():
        outcome["points"][name] = {"state": "finished", "run": str(run), "tries": 1}
    head = {"commit": "c0ffee", "ref": "origin/main", "atom": "d1"}
    (out / check.REUSE).write_text(json.dumps({"head": head, "refused": None}))
    written = out / "candidates.json"
    written.write_text(json.dumps(expansion))

    held = results.results(expansion, judged, found, outcome, out)

    assert held["backend"] == compass_run.STEP_ROOFLINE
    # No bound: both meet the SLO, the coverage report's mark beside its refusal.
    assert [r["slo_mark"] for r in held["rows"]] == ["met", "met"]
    p = held["rows"][1]
    assert p["refusal"].startswith("coverage report: ") and p["made_by"] == []
    assert {s["covered"] for s in p["shares"].values()} == {None}
    page = dashboard.write(out, written).read_text()
    assert "<tr><th>backend</th><td>step_roofline</td></tr>" in page
