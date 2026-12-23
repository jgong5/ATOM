# SPDX-License-Identifier: MIT
"""`compass advice` on a space holding a `pd` candidate: the replay's lanes
and its probe file before the check, its point's one start 1P1D under the
probe, its inputs read from that start's records, its rounds simulated as P/D
points, its search in ``sizing.json`` and its lines.

The check is `test_advice_roofline`'s, on the step roofline with the model's
readings published; each start is `test_advice_check`'s stub, and a start
under the probe leaves the size records `test_advice_size_inputs` writes, each
side's pool far wider than the replay's sessions, so 1P1D is stable. The
simulation is a stand-in that serves each point as `check.serving` does and
leaves `test_advice_results`' run at the scale its shape takes (`SCALES`), so
its TTFT p90 is that many times `TTFT`.
"""

import json
import shlex
import shutil

import platforms
import pytest
from test_advice_check import NETWORK, starts, stubbed  # noqa: F401  the fixture
from test_advice_replay import _one_chain
from test_advice_results import TTFT, made
from test_advice_roofline import LEFT, walked  # noqa: F401  the fixture
from test_advice_size_inputs import chunks, rank, rows, written
from test_memory_readings import publish_readings
from test_run_step_grid import DOCUMENT

from compass.engines.atom import run as compass_run
from compass.engines.atom.advice import check
from compass.engines.atom.kv import fabric
from compass.engines.atom.runner.overrides import SIZE_PROBE
from compass.pricing.roofline.step_roofline import UNCLASSIFIED, Module
from compass.tools import cli
from compass.tools.advice import __main__ as advice
from compass.tools.advice import replay, results, simulate, size

#: The concurrency the size records' designed steps are priced at.
C = 8
#: Each shape's run, as a multiple of `TTFT`.
SCALES = {"1p1d": 4, "2p1d": 2, "1p2d": 4, "3p1d": 1, "2p2d": 4, "1p3d": 4}


@pytest.fixture
def sizing(tmp_path, stubbed, walked, monkeypatch):  # noqa: F811
    """The check's starts, each under the probe leaving its ranks' size
    records unless ``records`` is unset; the simulation's stand-in, its calls
    in ``ran`` and each point's command in ``served``."""
    monkeypatch.setenv("AITER_LOG_LEVEL", "WARNING")
    publish_readings(tmp_path / "store", stubbed.config)
    (tmp_path / "traces.jsonl").write_text(json.dumps(_one_chain(50)) + "\n")
    held, start = {"ran": [], "served": {}, "records": True}, check._started

    def started(command, env, at):
        said = start(command, env, at)
        if SIZE_PROBE in env and held["records"]:
            wide = {"blocks": 10**7, "max_num_seqs": 64}
            ranks = [rank("P", chunks(1e-6), **wide), rank("D", rows(1e-3), **wide)]
            (tmp_path / "records").mkdir(exist_ok=True)
            records = written(tmp_path / "records" / at.name, ranks, {0: (4096, 512)})
            shutil.copytree(records, at, dirs_exist_ok=True)
        return said

    def simulated(expansion, judged, found, out):
        held["ran"].append([p["name"] for p in expansion["points"]])
        outcome = {"host_cpu": "a stub", "cpus": 1, "at_once": 1, "points": {}}
        candidates = {c["name"]: c for c in expansion["candidates"]}
        for p in expansion["points"]:
            name, at = p["name"], out / simulate.RUNS / p["name"]
            verdicts = judged["candidates"][p["candidate"]]
            given = candidates[p["candidate"]], p, verdicts["points"][name]
            served = check.serving(expansion["machine"], *given, verdicts["store"], at)
            held["served"][name] = served
            shape = "{prefill}p{decode}d".format(**p["counts"])
            sides = {"prefill": (1, 1), "decode": (1, 1)}
            made(at, p["concurrency"], SCALES.get(shape, 1), sides=sides)
            done = {"state": "finished", "run": str(at), "cpu_s": 1.0, "tries": 1}
            outcome["points"][name] = done | {"skipped": False}
        return outcome

    monkeypatch.setattr(check, "_started", started)
    monkeypatch.setattr(simulate, "simulate", simulated)
    return held


def advise(tmp_path, dimensions: dict, slo: float) -> dict:
    """`compass advice` on `dimensions`' candidates at concurrency `C` on the
    step roofline, TTFT p90 at most `slo` times `TTFT`, into ``out``; the
    results it writes."""
    flags = platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)
    space = {
        "model": str(tmp_path),
        "machine": {"device": flags[1], "ptl": flags[3], "network": NETWORK},
        "store": str(tmp_path / "store"),
        "backend": compass_run.STEP_ROOFLINE,
        "workload": {
            "traces": str(tmp_path / "traces.jsonl"),
            "select": "agentx",
            "concurrency": [C],
        },
        "slo": {"max_ttft_p90_s": slo * TTFT},
        "common": {"basis": "a recipe"},
        "dimensions": {"config": dimensions},
    }
    (tmp_path / "space.json").write_text(json.dumps(space))
    cli.main(["advice", str(tmp_path / "space.json"), str(tmp_path / "out")])
    return json.loads((tmp_path / "out" / results.RESULTS).read_text())


def sized_lines(printed: str) -> list[str]:
    """The pd point's lines, from ``sizing s-c8:`` to the SLO's line, which
    opens the result table after them."""
    said = printed.splitlines()
    first = said.index(f"sizing s-c{C}:")
    last = next(k for k in range(first, len(said)) if said[k].startswith("SLO: "))
    return said[first:last]


def test_a_pd_point_is_sized_from_its_start_and_simulated_in_rounds_then_bracketed(
    tmp_path, sizing, capsys
):
    out = tmp_path / "out"
    dimensions = {"l": {"deployment": "1p1d"}, "s": {"deployment": "pd"}}

    held = advise(tmp_path, dimensions, slo=2.5)

    # The probe: the replay's lanes at the point's concurrency, before any start.
    expansion = json.loads((out / advice.CANDIDATES).read_text())
    probe = out / advice.PROBES / "s.json"
    assert [c.get("size_probe") for c in expansion["candidates"]] == [None, str(probe)]
    lanes = replay.lanes(replay.chains(tmp_path / "traces.jsonl"), C)
    assert json.loads(probe.read_text()) == json.loads(json.dumps(size.probe(lanes)))
    # Its one start, 1P1D under the probe, named in its state; the listed one's not.
    listed, priced = starts(tmp_path)
    assert SIZE_PROBE not in listed["env"] and priced["env"][SIZE_PROBE] == str(probe)
    assert (priced["argv"].count("--prefill"), priced["argv"].count("--decode")) == (
        1,
        1,
    )
    found = json.loads((out / check.STATES).read_text())
    assert found["s"]["points"][f"s-c{C}"]["start"] == str(out / check.STARTS / "s-c8")
    # The listed point, then each round's points, each served at its counts.
    round1, round2 = ["s-1p1d-c8", "s-2p1d-c8", "s-1p2d-c8"], ["s-3p1d-c8", "s-2p2d-c8"]
    assert sizing["ran"] == [["l-c8"], round1, round2]
    for name in round1 + round2:
        command, env = sizing["served"][name]
        x, y = name.split("-")[1].removesuffix("d").split("p")
        counted = command.count("--prefill"), command.count("--decode")
        assert counted == (int(x), int(y)) and SIZE_PROBE not in env
    assert [r["point"] for r in held["rows"]] == ["l-c8", *round1, *round2]
    shapes = ["1p1d", "1p1d", "2p1d", "1p2d", "3p1d", "2p2d"]
    assert [r["shape"] for r in held["rows"]] == shapes
    assert json.loads((out / simulate.SIMULATED).read_text())["points"].keys() == {
        "l-c8",
        *round1,
        *round2,
    }
    # sizing.json: every judged row, N* and the rounds, no metric.
    searched = json.loads((out / results.SIZING).read_text())
    record = searched[f"s-c{C}"]
    assert record["nstar"] == 2
    assert record["rounds"] == [
        [["1P1D", "stable at N*"], ["2P1D", "one larger"], ["1P2D", "one larger"]],
        [["3P1D", "step up"], ["2P2D", "step up"]],
    ]
    judged = {r["deployment"] for r in record["rows"]}
    assert {"1P1D", "2P1D", "1P2D", "3P1D", "2P2D"} <= judged
    assert all(r["binds"] in r["ratios"] and "stable" in r for r in record["rows"])
    text = json.dumps(searched)
    assert not [m for m in [*results.METRICS, "slo_mark", "slo_met"] if m in text]
    # Its lines: the inputs' sources, each check, each simulated point and its
    # mark, and the smallest meeting the SLO, bracketed by 1P1D missing it.
    said = sized_lines(capsys.readouterr().out)
    assert any(
        line.startswith("  prefill kv: ") and "size records" in line for line in said
    )
    assert "  1P1D, 2 GPUs: hit " in "\n".join(said)
    assert "N* 2 GPUs" in said
    joined = [line for line in said if line.startswith("  s-")]
    assert [line.split(",")[0].strip() for line in joined] == round1 + round2
    assert joined[1].startswith("  s-2p1d-c8, 3 GPUs: throughput per GPU ")
    assert joined[1].endswith("; SLO mark met")
    assert " SLO mark p90 TTFT " in joined[0]
    assert said[-1] == (
        "the smallest simulated deployment meeting the SLO: s-2p1d-c8, 3 GPUs, "
        "bracketed, not at the top edge"
    )
    words = "\n".join(said).lower()
    assert not [w for w in ("answer", "recommend", "runner-up") if w in words]
    # The dashboard draws the listed candidate's line, and one a planned shape.
    page = (out / "dashboard.html").read_text()
    assert ">l</text>" in page and ">s 2p1d</text>" in page and ">s</text>" not in page


def test_a_pd_candidate_s_router_words_reach_its_estimate_and_its_rounds_points(
    tmp_path, sizing
):
    router = ["--dp-aware", "--cache-threshold", "0.5"]

    advise(tmp_path, {"s": {"deployment": "pd", "router": router}}, slo=2.5)

    searched = json.loads((tmp_path / "out" / results.SIZING).read_text())
    given = searched[f"s-c{C}"]["inputs"]
    assert given["threshold"] == {"value": 0.5, "source": "router --cache-threshold"}
    assert given["dp_aware"] == {"value": True, "source": "router --dp-aware"}
    assert sizing["served"]
    for command, _ in sizing["served"].values():
        assert command[command.index("--router") + 2 :] == [*check.ROUTER, *router]


def test_with_no_simulated_deployment_meeting_the_slo_the_lines_say_so(
    tmp_path, sizing, capsys
):
    advise(tmp_path, {"s": {"deployment": "pd"}}, slo=0.5)

    # Nothing meets after the first round, so the step up comes from 2P1D
    # and 1P2D, and the walk ends with no pivot.
    every = [name for ran in sizing["ran"] for name in ran]
    assert every == ["s-1p1d-c8", "s-2p1d-c8", "s-1p2d-c8"] + [
        "s-3p1d-c8",
        "s-2p2d-c8",
        "s-1p3d-c8",
    ]
    assert len(every) <= size.POINTS
    said = sized_lines(capsys.readouterr().out)
    assert said[-1] == "no simulated deployment meets the SLO"


def test_a_start_that_wrote_no_size_record_refuses_its_candidate_and_runs_nothing(
    tmp_path, sizing
):
    sizing["records"] = False

    held = advise(tmp_path, {"s": {"deployment": "pd"}}, slo=2.5)

    (row,) = held["rows"]
    args = shlex.join(["--model", str(tmp_path)])
    start = tmp_path / "out" / check.STARTS / f"s-c{C}"
    refused = f"refused: prefill side {args}: pool record: the start wrote none"
    assert row["refusal"] == f"{refused}; see {start}.log"
    assert sizing["ran"] == [[]]
    assert json.loads((tmp_path / "out" / results.SIZING).read_text()) == {}


def test_a_pd_point_under_a_placement_switch_is_refused_naming_pd(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(check, "switches", lambda *_: {fabric.NIC_ENV: "1"})
    one = {"args": ["--model", "/m"], "env": {}}
    point = {"name": "s-c8", "candidate": "s", "concurrency": 8, "counts": None}
    point["instances"] = {"prefill": one, "decode": one}
    candidate = {"name": "s", "deployment": "pd", "size_probe": "/probe.json"}
    machine = {"device": "mi355x", "ptl": "disabled"}

    with pytest.raises(ValueError) as refused:
        check.serving(machine, candidate, point, {"law": {}}, "/s", tmp_path / "at")

    assert str(refused.value).startswith(
        f"candidate s is pd, and its side pair's run switches turn {fabric.NIC_ENV} on"
    )


def test_an_slo_only_rerun_simulates_only_what_the_rounds_planned_again_add(
    tmp_path, sizing, capsys
):
    out = tmp_path / "out"
    dimensions = {"s": {"deployment": "pd"}}
    advise(tmp_path, dimensions, slo=2.5)
    started, ran = len(starts(tmp_path)), len(sizing["ran"])
    capsys.readouterr()

    held = advise(tmp_path, dimensions, slo=1.5)

    printed = capsys.readouterr().out
    assert "nothing checked, each pd point's rounds planned again" in printed
    assert len(starts(tmp_path)) == started
    # Nothing meets after round 1, so the step up comes from 2P1D and 1P2D:
    # 3P1D and 2P2D ran before, and 1P3D alone runs now.
    assert sizing["ran"][ran:] == [["s-1p3d-c8"]]
    record = json.loads((out / results.SIZING).read_text())[f"s-c{C}"]
    assert record["rounds"][1] == [["3P1D", "step up"], ["2P2D", "step up"]] + [
        ["1P3D", "step up"]
    ]
    assert [r["point"] for r in held["rows"]][-1] == "s-1p3d-c8"
    assert sized_lines(printed)[-1] == (
        "the smallest simulated deployment meeting the SLO: s-3p1d-c8, 4 GPUs, "
        "bracketed, at the top edge"
    )


def test_a_pd_side_the_roofline_cannot_price_refuses_its_candidate_before_a_start(
    tmp_path, sizing, walked  # noqa: F811
):
    walked.modules.append(Module("Mystery at b", UNCLASSIFIED))

    held = advise(tmp_path, {"s": {"deployment": "pd"}}, slo=2.5)

    args = shlex.join(["--model", str(tmp_path)])
    found = json.loads((tmp_path / "out" / check.STATES).read_text())
    assert found["s"]["why"] == [
        f"{side} side {args}: no step price: {LEFT}" for side in ("prefill", "decode")
    ]
    assert starts(tmp_path) == []
    (row,) = held["rows"]
    assert row["point"] == f"s-c{C}" and row["refusal"].startswith("refused: prefill")
    assert json.loads((tmp_path / "out" / results.SIZING).read_text()) == {}


def test_a_space_with_no_pd_candidate_starts_nothing_for_sizing(tmp_path, sizing):
    advise(tmp_path, {"l": {"deployment": "1p1d"}}, slo=2.5)

    out = tmp_path / "out"
    assert [SIZE_PROBE in call["env"] for call in starts(tmp_path)] == [False]
    assert not (out / results.SIZING).exists() and not (out / advice.PROBES).exists()
    assert sizing["ran"] == [["l-c8"]]


def test_each_planned_point_offloading_to_an_lmcache_server_takes_a_port_of_its_own():
    point = {"name": "s-c8", "candidate": "s", "concurrency": 8, "counts": None}
    point |= {"instances": {}, "lmcache_port": 5555}
    ports = {5555, 5556}

    planned = [advice._planned(point, d, ports) for d in ((1, 1), (2, 1))]

    assert [(p["name"], p["lmcache_port"]) for p in planned] == [
        ("s-1p1d-c8", 5557),
        ("s-2p1d-c8", 5558),
    ]
    assert planned[1]["counts"] == {"prefill": 2, "decode": 1}
