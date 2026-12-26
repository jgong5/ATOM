# SPDX-License-Identifier: MIT
"""`compass advice SPACE OUT`'s results: each point's metrics from its client
export, its SLO mark, the frontier and the result table, recommending none.

Each run's client export is `test_validate_curves`' `RECORDS`, every time
scaled by the run's ``scale`` (`_run`, `_deployment`), with
``usage_prompt_cache_read_tokens`` added to each record unless a test says
otherwise, and its aiperf export states `AIPERF` unless a test says
otherwise. At scale 1 its profiling records serve `TOKENS` tokens over 11.65 s
at p90 interactivity `I` and p90 TTFT `TTFT`; their p90 end-to-end latency is
`E2E`, worked by hand below.
"""

import json
import os
import shlex
import subprocess
import sys
from types import SimpleNamespace

import platforms
import pytest
from test_advice_cell import AIPERF
from test_advice_check import NETWORK, resolved, starts
from test_advice_reuse import law, law_file
from test_advice_simulate import searched, simulating, stubbed  # noqa: F401
from test_calibrate import _path, _tree
from test_memory_readings import publish_readings
from test_run_step_grid import DOCUMENT
from test_validate_curves import INFERENCEX, _deployment, _run

from compass.cost.cost import GROUPS
from compass.cost.records import EXPORT, SIDE_LAW
from compass.engines.atom.advice import check
from compass.engines.atom.drive import lacking
from compass.tools import cli
from compass.tools.advice import results, simulate
from compass.tools.advice.space import expand
from compass.tools.report import curves

TOKENS, CACHED = 127300 + 693, 1000
I, TTFT = INFERENCEX["p90 interactivity"], INFERENCEX["p90 TTFT"]
# The eight profiling records' request latencies, 0.35 to 7.5 s: rank 6.3.
E2E = 5.75 + 0.3 * (7.5 - 5.75)
#: A run summary priced 75% estimated and 25% unvalidated, 3 of 40 steps
#: extrapolated, and with no refusal.
SHARES = dict.fromkeys(GROUPS, 0.0) | {"estimated": 0.75, "unvalidated": 0.25}
SUMMARY = {
    "coverage_report": False,
    "schedule": {
        "seconds_by_method": {
            g: {"steps": 1, "fraction_of_predicted_seconds": s}
            for g, s in SHARES.items()
        },
        "extrapolated_steps": 3,
        "refusals": {"steps": 40, "reasons": []},
    },
}
REFUSED = "cost:step-linear: no decode vector for rung 384"
COVERAGE = SUMMARY | {
    "coverage_report": True,
    "schedule": SUMMARY["schedule"]
    | {"refusals": {"steps": 40, "reasons": [[REFUSED, 3]]}},
}
LAW = "/laws/law.json"


def made(
    d,
    concurrency,
    scale=1.0,
    tp=1,
    sides=None,
    cached=True,
    itl=True,
    summary=SUMMARY,
    client=AIPERF,
):
    """A simulated run of the export at `scale` at `d`, on `tp` GPUs or a
    deployment's (tensor parallel, data parallel) `sides`, its run summary
    `summary` where given; every record states its cached tokens if `cached`,
    and none its inter-token latency unless `itl`; its aiperf export states
    the aiperf version `client`, none where None."""
    if sides:
        _deployment(d, concurrency, scale, server=False, **sides)
    else:
        _run(d, concurrency, scale, server=False, tp=tp)
    records = [
        json.loads(line) for line in (d / curves.RECORDS).read_text().splitlines()
    ]
    for r in records:
        if cached:
            r["metrics"][results.CACHED] = {"value": CACHED, "unit": "tokens"}
        if not itl:
            r["metrics"].pop("inter_token_latency", None)
    (d / curves.RECORDS).write_text("".join(json.dumps(r) + "\n" for r in records))
    stated = {"aiperf_version": client} if client else {}
    (d / EXPORT).write_text(json.dumps({"schema_version": "1.4"} | stated))
    if summary:
        (d / "summary.json").write_text(json.dumps(summary))
    return d


def search(tmp_path, configs: dict, concurrency: list, points: dict, slo: dict):
    """`results.results` over `configs`, each name to its block, at
    `concurrency`: each point of `points` a run it is made into, `made`'s
    arguments, else a state it is left out in, ``failed`` naming its tries."""
    space = {
        "model": "/model",
        "machine": {"device": "mi355x", "ptl": "disabled"},
        "store": "/store",
        "workload": {"traces": "/traces.jsonl", "select": "agentx"},
        "slo": slo,
        "common": {"basis": "a recipe"},
        "dimensions": {"config": configs},
    }
    space["workload"]["concurrency"] = concurrency
    (tmp_path / "space.json").write_text(json.dumps(space))
    expansion, out = expand(tmp_path / "space.json"), tmp_path / "out"
    out.mkdir()
    judged, found, outcome = {"candidates": {}}, {}, {"points": {}}
    for p in expansion["points"]:
        name, c = p["name"], p["candidate"]
        reuse = {
            "verdict": "reuse",
            "requirement": None,
            "reason": "",
            "run": [LAW] * 2,
        }
        law = dict.fromkeys(p["instances"], reuse)
        judged["candidates"].setdefault(c, {"points": {}})["points"][name] = {
            "law": law
        }
        state = found.setdefault(c, {"state": "searchable", "points": {}})
        given = points[name]
        if isinstance(given, dict) and "state" in given:
            held = {"why": [], "made_by": []} | given
            if held["state"] == "failed":
                outcome["points"][name] = held
                held = {"state": "searchable"}
            elif held.pop("candidate", False):
                found[c] = held | {"points": {}}
                continue
            state["points"][name] = held
            continue
        state["points"][name] = {"state": "searchable"}
        run = made(out / "runs" / name, p["concurrency"], **given)
        outcome["points"][name] = {"state": "finished", "run": str(run), "tries": 1}
    return results.results(expansion, judged, found, outcome, out)


def rows(held: dict) -> dict:
    return {r["point"]: r for r in held["rows"]}


def test_inferencex_metrics_are_curves_and_the_search_s_own_come_from_the_same_export(
    tmp_path,
):
    deployment = {"deployment": "1p1d"}
    sides = {"prefill": (1, 8), "decode": (4, 1)}

    held = rows(
        search(
            tmp_path,
            {"a": {}, "p": deployment, "n": {}},
            [4],
            {
                "a-c4": {"tp": 4},
                "p-c4": {"sides": sides},
                "n-c4": {"tp": 4, "cached": False},
            },
            {},
        )
    )

    for point, gpus in (("a-c4", 4), ("p-c4", 12)):
        row, run = held[point], tmp_path / "out" / "runs" / point
        theirs = curves.metrics(run, simulated=True)
        assert {k: row[k] for k in results.INFERENCEX} == {
            k: theirs[k] for k in results.INFERENCEX
        }
        assert row["throughput per GPU"] == pytest.approx(TOKENS / 11.65 / gpus)
        # Eight profiling records, each with 1000 cached tokens.
        computed = (TOKENS - 8 * CACHED) / 11.65 / gpus
        assert row["computed throughput per GPU"] == pytest.approx(computed, rel=1e-12)
        assert row["p90 E2E latency"] == pytest.approx(E2E, rel=1e-12)
        assert row["method_shares"] == SHARES
        assert row["extrapolated_share"] == 3 / 40
        assert (row["grading"], row["refusal"]) == ("ungraded", None)
        assert row["laws"] == {side: [LAW, LAW] for side in row["laws"]}
    assert list(held["p-c4"]["laws"]) == ["prefill", "decode"]
    # A record that states no cached tokens: the computed throughput has no value.
    assert held["n-c4"]["computed throughput per GPU"] is None
    assert held["n-c4"]["throughput per GPU"] == held["a-c4"]["throughput per GPU"]


def test_a_row_keeps_the_aiperf_version_its_export_states_and_reads_it_again(
    tmp_path,
):
    configs = {"a": {}, "b": {}, "n": {}}
    given = {"a-c4": {}, "b-c4": {"client": "0.12.0"}, "n-c4": {"client": None}}

    held = rows(search(tmp_path, configs, [4], given, {}))

    stated = {"a-c4": AIPERF, "b-c4": "0.12.0", "n-c4": None}
    assert {p: r["client"] for p, r in held.items()} == stated
    # A row written with no client field: read again from its run's export.
    unwritten = {
        p: {k: v for k, v in r.items() if k != "client"} for p, r in held.items()
    }
    assert {p: results.client(r) for p, r in unwritten.items()} == stated
    # A seeded point: its seeds' client where they state one, else none.
    runs = {p: results._measured(tmp_path / "out" / "runs" / p) for p in stated}
    for p, r in runs.items():
        r["run"] = str(tmp_path / "out" / "runs" / p)
    same = results._pooled({0: runs["a-c4"], 1: runs["a-c4"]})
    apart = results._pooled({0: runs["a-c4"], 1: runs["b-c4"]})
    assert (same["client"], apart["client"]) == (AIPERF, None)
    assert results.client({"run": None} | same) == AIPERF
    assert results.client({"run": None} | apart) is None


#: The points: (throughput per GPU, p90 interactivity) at scale s on tp GPUs
#: is (TOKENS / 11.65 / (s tp), I / s), so a-c1 and e-c1 are (T/2, I), b-c2
#: (T/4, 2I) and c-c2 (T/1.5, I/1.5), which no other dominates; b-c1, at
#: (T/3, I), only a-c1 and e-c1 do, by throughput alone. d-c1, whose (2T, 4I)
#: would dominate them all, is a coverage report, d-c2 failed, and e-c2's
#: records state no inter-token latency, so it has no interactivity.
POINTS = {
    "a-c1": {"scale": 1.0, "tp": 2},
    "a-c2": {"scale": 2.0, "tp": 1},
    "b-c1": {"scale": 1.0, "tp": 3},
    "b-c2": {"scale": 0.5, "tp": 8},
    "c-c1": {"scale": 4.0, "tp": 1},
    "c-c2": {"scale": 1.5, "tp": 1},
    "d-c1": {"scale": 0.25, "sides": {"prefill": (1, 1), "decode": (1, 1)}}
    | {"summary": COVERAGE},
    "d-c2": {"state": "failed", "tries": 2, "why": ["client.sh exited 1"]},
    "e-c1": {"scale": 1.0, "tp": 2},
    "e-c2": {"scale": 1.0, "tp": 8, "itl": False},
}
CONFIGS = {"a": {}, "b": {}, "c": {}, "d": {"deployment": "1p1d"}, "e": {}}


def test_the_frontier_holds_exactly_the_points_no_other_dominates(tmp_path):
    held = search(tmp_path, CONFIGS, [1, 2], POINTS, {})

    assert rows(held)["e-c2"]["p90 interactivity"] is None
    placed = [
        r
        for r in held["rows"]
        if r["grading"] == "ungraded" and r["p90 interactivity"] is not None
    ]
    brute = {
        r["point"]
        for r in placed
        if not any(
            o["throughput per GPU"] >= r["throughput per GPU"]
            and o["p90 interactivity"] >= r["p90 interactivity"]
            and (o["throughput per GPU"], o["p90 interactivity"])
            != (r["throughput per GPU"], r["p90 interactivity"])
            for o in placed
        )
    }
    assert brute == {"a-c1", "b-c2", "c-c2", "e-c1"}
    assert {r["point"] for r in held["rows"] if r["frontier"]} == brute
    d = rows(held)["d-c1"]
    assert d["throughput per GPU"] == pytest.approx(2 * TOKENS / 11.65)
    assert d["grading"] == "coverage report"
    assert d["refusal"] == f"coverage report: {REFUSED}, 3 times"
    # A 1P1D point's: a record of the deployment, then each side's fits.
    assert d["made_by"] == [
        SIDE_LAW.format(fit=f, side=s)
        for s in ("prefill", "decode")
        for f in lacking.FITS.values()
    ]


#: The SLO the marks below are read against: a-c2 and c-c1 miss both bounds,
#: e-c2, with no interactivity, misses that one, and every other point meets it.
SLO = {"max_ttft_p90_s": 1.7, "min_interactivity_p90": 23}


@pytest.mark.parametrize(
    "slo",
    [SLO, {"max_ttft_p90_s": 1.2}, {}, {"min_interactivity_p90": 2.1 * I}],
)
def test_a_point_meets_the_slo_when_it_meets_each_bound_and_its_mark_says_so(
    tmp_path, slo
):
    held = search(tmp_path, CONFIGS, [1, 2], POINTS, slo)

    assert set(held) == {"slo", "backend", "rows"}
    for r in held["rows"]:
        if r["grading"]:
            meets = r["p90 TTFT"] <= slo.get("max_ttft_p90_s", 1e9)
            if (lowest := slo.get("min_interactivity_p90")) is not None:
                got = r["p90 interactivity"]
                meets = meets and got is not None and got >= lowest
            assert r["slo_met"] == meets, r["point"]
            assert (r["slo_mark"] == "met") == meets, r["point"]
    # d-c2 failed: no metrics, so no mark.
    assert rows(held)["d-c2"]["slo_met"] is rows(held)["d-c2"]["slo_mark"] is None


def test_each_row_s_mark_names_each_bound_it_misses_with_its_value(tmp_path):
    held = search(tmp_path, CONFIGS, [1, 2], POINTS, SLO)

    # Values as the table shows them: a-c2 at scale 2 and c-c1 at 4, so I/2,
    # 2 TTFT and I/4, 4 TTFT.
    under, over = "tok/s/user under 23 tok/s/user", "s over 1.7 s"
    assert {r["point"]: r["slo_mark"] for r in held["rows"]} == {
        "a-c1": "met",
        "a-c2": f"p90 interactivity 19.23 {under}; p90 TTFT 2.230 {over}",
        "b-c1": "met",
        "b-c2": "met",
        "c-c1": f"p90 interactivity 9.62 {under}; p90 TTFT 4.460 {over}",
        "c-c2": "met",
        # A coverage report: its mark beside its refusal.
        "d-c1": "met",
        "d-c2": None,
        "e-c1": "met",
        "e-c2": "p90 interactivity no value, bound 23 tok/s/user",
    }
    assert rows(held)["d-c1"]["refusal"] == f"coverage report: {REFUSED}, 3 times"


@pytest.mark.parametrize(
    "slo, said",
    [
        (SLO, "SLO: p90 interactivity at least 23 tok/s/user, p90 TTFT at most 1.7 s"),
        ({"max_ttft_p90_s": 1.2}, "SLO: p90 TTFT at most 1.2 s"),
    ],
)
def test_the_lines_are_the_slo_the_table_with_each_mark_and_each_command(
    tmp_path, slo, said
):
    held = search(tmp_path, CONFIGS, [1, 2], POINTS, slo)

    printed = results.lines(held)
    assert printed[0] == said
    assert printed[1] == " | ".join(results.COLUMNS.values())
    marked = results.COLUMNS["slo_mark"]
    at = printed[1].split(" | ").index(marked)
    table = printed[2 : 2 + len(held["rows"])]
    assert [line.split(" | ")[at] for line in table] == [
        r["slo_mark"] or "-" for r in held["rows"]
    ]
    # Then each command that makes what d-c1 lacks, and nothing after them.
    made = rows(held)["d-c1"]["made_by"]
    assert printed[2 + len(held["rows"]) :] == [
        f"d at concurrency 1, made by: {c}" for c in made
    ]
    assert json.loads((tmp_path / "out" / results.RESULTS).read_text()) == held


def test_each_point_not_simulated_is_left_out_with_its_reason_and_command(tmp_path):
    calibrate, measure = "calibrate.sh OUT/cal/e", "compass measure memory -- f"
    points = {
        "e-c1": {"state": "missing a law", "candidate": True}
        | {"why": ["no decode vector for rung eager"], "made_by": [calibrate]},
        "f-c1": {"state": "missing readings", "why": ["no entry"]}
        | {"made_by": [measure]},
        "f-c2": {"state": "failed", "tries": 0, "why": [simulate.UNSET]},
        "g-c1": {"state": "refused", "candidate": True, "why": ["RunnerRefusal: no"]},
    }

    held = search(
        tmp_path, {"e": {}, "f": {}, "g": {}}, [1], points, {"max_ttft_p90_s": 5}
    )

    assert [(r["point"], r["refusal"], r["made_by"]) for r in held["rows"]] == [
        ("e-c1", "missing a law: no decode vector for rung eager", [calibrate]),
        ("f-c1", "missing readings: no entry", [measure]),
        ("g-c1", "refused: RunnerRefusal: no", []),
    ]
    assert all(r[k] is None for r in held["rows"] for k in results.METRICS)
    assert all(r["slo_met"] is r["slo_mark"] is None for r in held["rows"])
    printed = results.lines(held)
    assert f"e at concurrency 1, made by: {calibrate}" in printed
    assert f"f at concurrency 1, made by: {measure}" in printed


SERVER = """#!{python}
import json, os, signal, sys, time
from pathlib import Path

argv = sys.argv[1:]
at, stub = Path(argv[argv.index("--out") + 1]), Path(os.environ["STUB_DIR"])
with open(os.environ["STUB_CALLS"], "a") as calls:
    calls.write(json.dumps({{"argv": argv}}) + "\\n")
at.mkdir(parents=True)
def stop(*_):
    summaries = json.loads((stub / "summaries.json").read_text())
    summary = summaries.get(at.name, summaries["*"])
    (at / "summary.json").write_text(json.dumps(summary))
    (at / "run_file.json").write_text((stub / "run_file.json").read_text())
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
(at / "server.json").write_text(json.dumps({{"pid": os.getpid()}}))
while True:
    time.sleep(0.05)
"""
CLIENT = """#!{python}
import json, os, shutil, signal, sys, time
from pathlib import Path

at = Path(sys.argv[1])
with open(os.environ["STUB_CALLS"], "a") as calls:
    calls.write(json.dumps({{"client": sys.argv[1:]}}) + "\\n")
shutil.copytree(Path(os.environ["STUB_DIR"]) / "made" / at.name, at, dirs_exist_ok=True)
pid = json.loads((at / "server.json").read_text())["pid"]
os.kill(pid, signal.SIGTERM)
stat = Path(f"/proc/{{pid}}/stat")
while stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] != "Z":
    time.sleep(0.05)
"""


def test_a_search_ends_in_its_results_and_a_changed_slo_simulates_nothing(
    tmp_path, simulating, monkeypatch, capsys  # noqa: F811
):
    """`compass advice` on a, b and m, the check finding m missing a law: each
    point the client stub runs copies its export from ``made/``, and the server
    stub writes its run summary, b-c4's a coverage report, and a run file whose
    machine is the suite's spec."""
    for name, text in (("server", SERVER), ("client", CLIENT)):
        (tmp_path / name).write_text(text.format(python=sys.executable))
        (tmp_path / name).chmod(0o755)
    monkeypatch.setattr(check, "COMPASS", tmp_path / "server")
    monkeypatch.setattr(simulate, "CLIENT", tmp_path / "client")
    monkeypatch.setenv("STUB_DIR", str(tmp_path))
    summaries = {"*": SUMMARY, "b-c4": COVERAGE}
    (tmp_path / "summaries.json").write_text(json.dumps(summaries))
    (tmp_path / "run_file.json").write_text(json.dumps({"machine": DOCUMENT}))
    # (throughput per GPU, p90 interactivity, p90 TTFT) over (T, I, TTFT):
    # a-c1 (1, 1, 1), a-c4 (1/1.5, 1/1.5, 1.5), b-c1 (1/1.6, 1.25, 0.8), and
    # b-c4 (2, 2, 0.5), a coverage report.
    for point, scale, tp in (("a-c1", 1, 1), ("a-c4", 1.5, 1), ("b-c1", 0.8, 2)):
        made(tmp_path / "made" / point, int(point[-1]), scale, tp, summary=None)
    made(tmp_path / "made" / "b-c4", 4, 0.5, summary=None)
    flags = platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)
    space = {
        "model": str(tmp_path),
        "machine": {"device": flags[1], "ptl": flags[3]},
        "store": str(tmp_path / "store"),
        "workload": {"traces": str(tmp_path / "traces.jsonl"), "select": "agentx"},
        "common": {"basis": "a recipe"},
        "dimensions": {"config": {"a": {}, "b": {"args": {"--max-num-seqs": 8}}}},
    }
    space["workload"]["concurrency"] = [1, 4]
    space["dimensions"]["config"]["m"] = {"args": {"--max-num-seqs": 12}}
    out = tmp_path / "out"

    def advise(slo: dict) -> dict:
        (tmp_path / "space.json").write_text(json.dumps(space | {"slo": slo}))
        cli.main(["advice", str(tmp_path / "space.json"), str(out)])
        return json.loads((out / results.RESULTS).read_text())

    first = advise({"max_ttft_p90_s": 2})

    held = rows(first)
    assert set(first) == {"slo", "backend", "rows"}
    marks = [r["slo_mark"] for r in first["rows"]]
    assert marks == ["met", "met", "met", "met", None, None]
    assert held["a-c1"]["throughput per GPU"] == pytest.approx(TOKENS / 11.65)
    assert held["b-c4"]["refusal"] == f"coverage report: {REFUSED}, 3 times"
    (calibration,) = held["b-c4"]["made_by"]
    assert f"TRACES={tmp_path / 'traces.jsonl'} " in calibration
    assert f"calibrate.sh {out / 'cal' / 'b'} " in calibration
    (missing,) = held["m-c1"]["made_by"]
    assert held["m-c1"]["refusal"].startswith("missing a law: ")
    assert f"calibrate.sh {out / 'cal' / 'm'} " in missing
    capsys.readouterr()
    ran = len(starts(tmp_path))

    second = advise({"max_ttft_p90_s": 1, "min_interactivity_p90": 30})

    printed = capsys.readouterr().out
    assert (
        "only in its SLO: its results again, nothing checked or simulated\n" in printed
    )
    assert len(starts(tmp_path)) == ran
    met = [r["slo_met"] for r in second["rows"]]
    assert met == [False, False, True, True, None, None]
    # a-c1's TTFT over the new bound; a-c4, at scale 1.5, misses both.
    under = "p90 interactivity 25.64 tok/s/user under 30 tok/s/user"
    assert [r["slo_mark"] for r in second["rows"]] == [
        "p90 TTFT 1.115 s over 1 s",
        f"{under}; p90 TTFT 1.672 s over 1 s",
        "met",
        "met",
        None,
        None,
    ]
    # Printed as the lines, then where the results and the dashboard are.
    said = "\n".join(results.lines(second))
    assert f"{said}\nthe results in {out / results.RESULTS}\n" in printed

    again = advise({"max_ttft_p90_s": 1, "min_interactivity_p90": 30})

    # The same SLO: the whole search again, each finished point skipped.
    assert len(starts(tmp_path)) > ran
    assert not [c for c in starts(tmp_path)[ran:] if "client" in c]
    assert again == second

    def stopped(*_):
        raise SystemExit("compass advice: stopped by signal 15")

    with monkeypatch.context() as stopping, pytest.raises(SystemExit):
        stopping.setattr(simulate, "simulate", stopped)
        advise({"max_ttft_p90_s": 1, "min_interactivity_p90": 30})
    ran = len(starts(tmp_path))

    advise({"max_ttft_p90_s": 2})

    # A search stopped before its outcomes: the next is whole, SLO changed or not.
    assert len(starts(tmp_path)) > ran
    assert "only in its SLO" not in capsys.readouterr().out
    ran = len(starts(tmp_path))
    space["dimensions"]["config"]["m"]["args"]["--max-num-seqs"] = 16

    changed = advise({"max_ttft_p90_s": 1, "min_interactivity_p90": 30})

    # The SLO and a block's arguments changed in one edit: the whole search.
    assert len(starts(tmp_path)) > ran
    assert "only in its SLO" not in capsys.readouterr().out
    assert "--max-num-seqs 16" in rows(changed)["m-c1"]["made_by"][0]


def _calibrated(tmp_path, command: str, **env) -> tuple[int, list[str]]:
    """The printed calibrate.sh `command` run in `test_calibrate`'s stub tree,
    under its variables and `env`: its exit status and the commands it ran."""
    if not (tmp_path / "ATOM").exists():
        _tree(tmp_path)
    words = shlex.split(command.split("\n")[0])
    at = words.index(str(lacking.CALIBRATE))
    log = tmp_path / "log"
    log.unlink(missing_ok=True)
    path = _path(tmp_path)
    given = dict(w.split("=", 1) for w in words[:at]) | env
    r = subprocess.run(
        ["bash", str(tmp_path / "ATOM" / "scripts" / "compass" / "calibrate.sh")]
        + words[at + 1 :],
        cwd=tmp_path,
        env=os.environ | {"PATH": path, "LOG": str(log)} | given,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return r.returncode, log.read_text().splitlines() if log.exists() else []


def test_a_calibrated_candidate_s_coverage_command_resumes_it_or_says_why_none(
    tmp_path, simulating, monkeypatch  # noqa: F811
):
    """b's one point a coverage report under the suite's law file: its
    calibrate.sh command, run in the stub tree into the shared store and failed
    at its last record, is printed again with that store, and takes only that
    record and the fits; once that calibration has ended, why no command can."""
    for name, text in (("server", SERVER), ("client", CLIENT)):
        (tmp_path / name).write_text(text.format(python=sys.executable))
        (tmp_path / name).chmod(0o755)
    monkeypatch.setattr(check, "COMPASS", tmp_path / "server")
    monkeypatch.setattr(simulate, "CLIENT", tmp_path / "client")
    monkeypatch.setenv("STUB_DIR", str(tmp_path))
    monkeypatch.setenv("AIPERF_PYTHON", "/real/python")
    (tmp_path / "summaries.json").write_text(json.dumps({"*": COVERAGE}))
    (tmp_path / "run_file.json").write_text(json.dumps({"machine": DOCUMENT}))
    made(tmp_path / "made" / "b-c1", 1, summary=None)
    flags = platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)
    space = {
        "model": str(tmp_path),
        "machine": {"device": flags[1], "ptl": flags[3]},
        "store": str(tmp_path / "store"),
        "workload": {"traces": str(tmp_path / "traces.jsonl"), "select": "agentx"},
        "slo": {},
        "common": {"basis": "a recipe"},
        "dimensions": {"config": {"b": {"args": {"--max-num-seqs": 8}}}},
    }
    space["workload"]["concurrency"] = [1]
    (tmp_path / "space.json").write_text(json.dumps(space))
    out, store = tmp_path / "out", str((tmp_path / "store").resolve())

    def coverage() -> list[str]:
        cli.main(["advice", str(tmp_path / "space.json"), str(out)])
        return rows(json.loads((out / results.RESULTS).read_text()))["b-c1"]["made_by"]

    (first,) = coverage()
    words, script = shlex.split(first.split("\n")[0]), f" {lacking.CALIBRATE} "
    names = [
        (
            f"trace{k}-c{r.split()[1]}"
            if r.startswith("trace ")
            else f"cal{k}-c{r.split()[0]}"
        )
        for k, r in enumerate(words[words.index(script.strip()) + 2 :], 1)
    ]
    # The last first-turn record fails; the stub's trace runs end done when stopped.
    left = names[max(k for k, n in enumerate(names) if n.startswith("cal")) :]
    assert _calibrated(tmp_path, first, STORE=store, CLIENT_FAIL=left[0])[0] == 1

    (command,) = coverage()

    assert command == first.replace(script, f" STORE={shlex.quote(store)}{script}")
    status, log = _calibrated(tmp_path, command)
    assert status == 0
    served = [line.split(" --out ")[1] for line in log if line.startswith("record ")]
    assert served == [str(out / "cal" / "b" / n) for n in left]
    ran = [line.split()[0] for line in log]
    assert ran == ["record", "client"] * len(left) + ["fit", "fit"]
    (why,) = coverage()
    assert why.startswith(
        f"no calibrate.sh command: the calibration in {out / 'cal' / 'b'} has ended"
    )


def test_a_coverage_report_s_command_reads_the_candidate_s_latest_calibration(
    tmp_path, simulating, monkeypatch  # noqa: F811
):
    """b's one point a coverage report under the suite's law file, with its
    first calibration, ``cal/b``, and its next, ``cal/b+2``, both ended: why
    no command serves names the latter, whose records the law was fitted on."""
    for name, text in (("server", SERVER), ("client", CLIENT)):
        (tmp_path / name).write_text(text.format(python=sys.executable))
        (tmp_path / name).chmod(0o755)
    monkeypatch.setattr(check, "COMPASS", tmp_path / "server")
    monkeypatch.setattr(simulate, "CLIENT", tmp_path / "client")
    monkeypatch.setenv("STUB_DIR", str(tmp_path))
    (tmp_path / "summaries.json").write_text(json.dumps({"*": COVERAGE}))
    (tmp_path / "run_file.json").write_text(json.dumps({"machine": DOCUMENT}))
    made(tmp_path / "made" / "b-c1", 1, summary=None)
    flags = platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)
    space = {
        "model": str(tmp_path),
        "machine": {"device": flags[1], "ptl": flags[3]},
        "store": str(tmp_path / "store"),
        "workload": {"traces": str(tmp_path / "traces.jsonl"), "select": "agentx"},
        "slo": {},
        "common": {"basis": "a recipe"},
        "dimensions": {"config": {"b": {"args": {"--max-num-seqs": 8}}}},
    }
    space["workload"]["concurrency"] = [1]
    (tmp_path / "space.json").write_text(json.dumps(space))
    out = tmp_path / "out"
    for name in ("b", "b+2"):
        (out / "cal" / name).mkdir(parents=True)
        ended = "2026-11-24T07:00:00Z end calibration 0.20 node-hours\n"
        (out / "cal" / name / "status").write_text(ended)

    cli.main(["advice", str(tmp_path / "space.json"), str(out)])

    (why,) = rows(json.loads((out / results.RESULTS).read_text()))["b-c1"]["made_by"]
    assert why.startswith(
        f"no calibrate.sh command: the calibration in {out / 'cal' / 'b+2'} has ended"
    )


#: Two candidates at one law key, as the DeepSeek-V4-Pro template's S2 and S5,
#: whose LMCache no law key holds: the --max-model-len the stubbed resolution
#: reads keys S5's readings, and no law.
S2 = {"args": {"--max-num-seqs": 8}}
S5 = {"args": S2["args"] | {"--max-model-len": 512}}


@pytest.mark.parametrize(
    "started, ended",
    [(None, False), ("own", False), ("own", True), ("shared", False), ("shared", True)],
    ids=[
        "not started",
        "started into its own store",
        "ended into its own store",
        "started into the shared store",
        "ended into the shared store",
    ],
)
def test_two_coverage_reports_at_one_law_key_print_one_calibration(
    tmp_path, simulating, monkeypatch, capsys, started, ended  # noqa: F811
):
    """S2's and S5's one point each a coverage report under the suite's law
    file, both looked up in the shared store, with S2's calibration in OUT as
    `started` and `ended` say: S2's row gives its own answer, and S5's names
    S2's calibration, with the command measuring S5's readings into the store
    that calibration publishes into unless that is the shared one; there, once
    that calibration has ended, S2's answer."""
    for name, text in (("server", SERVER), ("client", CLIENT)):
        (tmp_path / name).write_text(text.format(python=sys.executable))
        (tmp_path / name).chmod(0o755)
    monkeypatch.setattr(check, "COMPASS", tmp_path / "server")
    monkeypatch.setattr(simulate, "CLIENT", tmp_path / "client")
    monkeypatch.setenv("STUB_DIR", str(tmp_path))
    (tmp_path / "summaries.json").write_text(json.dumps({"*": COVERAGE}))
    (tmp_path / "run_file.json").write_text(json.dumps({"machine": DOCUMENT}))
    for point in ("S2-c1", "S5-c1"):
        made(tmp_path / "made" / point, 1, summary=None)
    store, out = tmp_path / "store", tmp_path / "out"
    flags = platforms.flags(store, DOCUMENT, tmp_path)
    space = {
        "model": str(tmp_path),
        "machine": {"device": flags[1], "ptl": flags[3]},
        "store": str(store),
        "workload": {"traces": str(tmp_path / "traces.jsonl"), "select": "agentx"},
        "slo": {},
        "common": {"basis": "a recipe"},
        "dimensions": {"config": {"S2": S2, "S5": S5}},
    }
    space["workload"]["concurrency"] = [1]
    (tmp_path / "space.json").write_text(json.dumps(space))
    args5 = ["--max-num-seqs", "8", "--max-model-len", "512"]
    publish_readings(store, resolved(simulating.config, args5))
    cal = out / "cal" / "S2"
    if started:
        cal.mkdir(parents=True)
        named = f"store {store}\n" if started == "shared" else ""
        (cal / "inputs").write_text(f"tree c0ffee\nrecord 1\n{named}")
    if ended:
        (cal / "status").write_text("2026-11-24T00:00:00Z end calibration 0.50\n")

    cli.main(["advice", str(tmp_path / "space.json"), str(out)])

    held = rows(json.loads((out / results.RESULTS).read_text()))
    (answer,) = held["S2-c1"]["made_by"]
    if ended:
        why = f"no calibrate.sh command: the calibration in {cal} has ended"
        assert answer.startswith(why)
    else:
        assert f"calibrate.sh {cal} " in answer
        given = f" STORE={shlex.quote(str(store))} " in answer
        assert given == (started == "shared")
    into = str(store if started == "shared" else cal / "store")
    borrowed = [check.BORROWED.format("S2", cal, into)]
    if started == "shared":
        # S5 was looked up in the store S2's calibration publishes into.
        assert held["S5-c1"]["made_by"] == ([answer] if ended else borrowed)
    else:
        measure = f"compass measure memory --gpu G --out D --store {into} -- "
        measure += " ".join(["--model", str(tmp_path), *args5])
        measured = check.PENDING.format(into, "S2", cal) if not started else measure
        assert held["S5-c1"]["made_by"] == [*borrowed, measured]
    printed = capsys.readouterr().out
    assert printed.count(f"{lacking.CALIBRATE} ") == (0 if ended else 1)
    for line in held["S5-c1"]["made_by"]:
        assert f"S5 at concurrency 1, made by: {line}\n" in printed


def test_a_coverage_report_s_command_runs_under_the_candidate_s_own_variables(
    tmp_path, simulating, monkeypatch  # noqa: F811
):
    """b's one point a coverage report under the suite's law file, b under a
    variable no law key states: its calibrate.sh command sets that variable."""
    for name, text in (("server", SERVER), ("client", CLIENT)):
        (tmp_path / name).write_text(text.format(python=sys.executable))
        (tmp_path / name).chmod(0o755)
    monkeypatch.setattr(check, "COMPASS", tmp_path / "server")
    monkeypatch.setattr(simulate, "CLIENT", tmp_path / "client")
    monkeypatch.setenv("STUB_DIR", str(tmp_path))
    (tmp_path / "summaries.json").write_text(json.dumps({"*": COVERAGE}))
    (tmp_path / "run_file.json").write_text(json.dumps({"machine": DOCUMENT}))
    made(tmp_path / "made" / "b-c1", 1, summary=None)
    flags = platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)
    b = {"args": {"--max-num-seqs": 8}, "env": {"STUB_OWN": "1"}}
    space = {
        "model": str(tmp_path),
        "machine": {"device": flags[1], "ptl": flags[3]},
        "store": str(tmp_path / "store"),
        "workload": {"traces": str(tmp_path / "traces.jsonl"), "select": "agentx"},
        "slo": {},
        "common": {"basis": "a recipe"},
        "dimensions": {"config": {"b": b}},
    }
    space["workload"]["concurrency"] = [1]
    (tmp_path / "space.json").write_text(json.dumps(space))

    cli.main(["advice", str(tmp_path / "space.json"), str(tmp_path / "out")])

    held = rows(json.loads((tmp_path / "out" / results.RESULTS).read_text()))
    (command,) = held["b-c1"]["made_by"]
    assert f" {lacking.CALIBRATE} " in command
    assert "STUB_OWN=1" in shlex.split(command.split("\n")[0])


#: A 4p3d deployment's instances, (count, tensor parallel) a side: 20 GPUs.
INSTANCES = {"prefill": (4, 2), "decode": (3, 4)}


def instanced(d, sides=INSTANCES):
    """`d`, a run `made` wrote, laid out as `deploy.sh` lays out an xPyD
    deployment: per side in `sides`, (count, tensor parallel), its instances
    `<side><k>/`, each with its own engine record, and none beside them."""
    (d / curves.ENGINE_RECORD).unlink()
    (d / "steps").rmdir()
    for side, (count, tp) in sides.items():
        for k in range(count):
            (d / f"{side}{k}" / "steps").mkdir(parents=True)
            engine = {"tensor_parallel_size": tp, "data_parallel_size": 1}
            (d / f"{side}{k}" / curves.ENGINE_RECORD).write_text(json.dumps(engine))
    return d


#: The figures past 5% the reuse check reports on the prefill side's law, as
#: it words them.
FIGURES = [
    "run cal, prefill, on_totals +15.90%",
    "run hi, prefill, median -98.00% of source draft",
]
#: A side pair entry, as `write_pair.py` writes one less its config and
#: records: each side's covered load, the prefill side's 256, the decode's 160.
ENTRY = {
    "tokens": ["5eed", "ab", "5eed", "cd"],
    "run_switches": {"COMPASS_HOST_QUEUE": "1"},
    "covered": {"prefill": 256, "decode": 160},
}


def xpyd(tmp_path, entry: dict | None) -> dict:
    """`results.results` at c = 512 over the 4p3d candidate x, its run at
    scale 0.5 laid out as `deploy.sh` lays out its instances, each side's laws
    reused from a store, as the reuse check gives a side pair's: both naming
    `entry`, written into the store's ``pairs/``, the prefill law reporting
    `FIGURES`; with no `entry`, neither. And the one-node candidate s, at TP16
    under a law file. Each point's record holds the command `simulate` runs it
    with."""
    store = tmp_path / "store"
    space = {
        "model": "/model",
        "machine": {"device": "mi355x", "ptl": "disabled"},
        "store": str(store),
        "workload": {"traces": "/traces.jsonl", "select": "agentx"},
        "slo": {},
        "common": {"basis": "a recipe"},
        "dimensions": {"config": {"x": {"deployment": "4p3d"}, "s": {}}},
    }
    space["workload"]["concurrency"] = [512]
    (tmp_path / "space.json").write_text(json.dumps(space))
    expansion, out = expand(tmp_path / "space.json"), tmp_path / "out"
    out.mkdir()
    reused = {"verdict": "reuse", "requirement": None, "reason": ""}
    laws = {side: reused | {"run": ["5eed", "ab"]} for side in ("prefill", "decode")}
    if entry is not None:
        pair = store / "pairs" / "r.json"
        pair.parent.mkdir(parents=True)
        pair.write_text(json.dumps(entry))
        for law in laws.values():
            law["pair"] = str(pair)
        laws["prefill"]["figures"] = FIGURES
    one = {"server": reused | {"run": [LAW] * 2}}
    judged = {
        "candidates": {
            "x": {"store": str(store), "points": {"x-c512": {"law": laws}}},
            "s": {"store": str(store), "points": {"s-c512": {"law": one}}},
        }
    }
    searchable = {"state": "searchable"}
    found = {c: searchable | {"points": {f"{c}-c512": searchable}} for c in "xs"}
    runs = {
        "x-c512": instanced(made(out / "runs" / "x-c512", 512, scale=0.5)),
        "s-c512": made(out / "runs" / "s-c512", 512, tp=16),
    }
    candidates = {c["name"]: c for c in expansion["candidates"]}
    tree = SimpleNamespace(revision="0" * 40, dirty=0)
    for point in expansion["points"]:
        candidate = candidates[point["candidate"]]
        plan = simulate._plan(expansion, judged, candidate, point, tree, out)
        ran = {"ran": plan["ran"], "state": "finished"}
        (plan["at"] / simulate.RAN).write_text(json.dumps(ran))
    outcome = {"points": {}}
    for name, run in runs.items():
        outcome["points"][name] = {"state": "finished", "run": str(run), "tries": 1}
    return results.results(expansion, judged, found, outcome, out)


#: Each side's verdict on the pair's laws, as the table shows it.
PAIRED = f"prefill reuse ({'; '.join(FIGURES)}); decode reuse"
UNKNOWN = "prefill 128, covered unknown; decode 170.7, covered unknown"


@pytest.mark.parametrize(
    "entry, shares, paired",
    [
        (ENTRY, "prefill 128, covered 256; decode 170.7, covered 160", PAIRED),
        ({k: v for k, v in ENTRY.items() if k != "covered"}, UNKNOWN, PAIRED),
        (None, UNKNOWN, "-"),
    ],
    ids=["a pair entry", "an entry stating no covered load", "no entry"],
)
def test_a_4p3d_row_names_its_shape_router_each_side_s_share_covered_load_and_pair_verdict(
    tmp_path, entry, shares, paired
):
    held = xpyd(tmp_path, entry)

    x, s = rows(held)["x-c512"], rows(held)["s-c512"]
    covered = (entry or {}).get("covered", {})
    assert x["shape"] == "4p3d"
    assert x["router"] == shlex.join(check.ROUTER)
    assert x["shares"] == {
        "prefill": {"share": 128, "covered": covered.get("prefill")},
        "decode": {"share": pytest.approx(512 / 3), "covered": covered.get("decode")},
    }
    verdicts = {
        "prefill": {"verdict": "reuse", "figures": FIGURES},
        "decode": {"verdict": "reuse", "figures": []},
    }
    assert x["paired"] == (verdicts if entry else None)
    # Every instance's GPUs: four at TP2 and three at TP4.
    assert x["throughput per GPU"] == pytest.approx(TOKENS / 11.65 / 0.5 / 20)
    # Neither the decode share past its covered load nor the prefill law's
    # figures past 5% refuse anything: x dominates s.
    assert (x["refusal"], x["frontier"], x["slo_met"]) == (None, True, True)
    assert (x["slo_mark"], s["frontier"]) == ("met", False)
    printed = dict(zip([r["point"] for r in held["rows"]], results.lines(held)[2:]))
    router = shlex.join(check.ROUTER)
    assert printed["x-c512"].split(" | ")[-4:] == ["4p3d", router, shares, paired]
    # The one-node row names none of them.
    assert (s["shape"], s["router"], s["shares"], s["paired"]) == (None,) * 4
    assert printed["s-c512"].split(" | ")[-4:] == ["-"] * 4


#: `client.sh` against a simulated server, over `test_advice_simulate`'s stub
#: client: the stub's run, then the run `made` for its directory copied over
#: it, its export naming the send-order seed it ran under, as client.sh's does.
SEEDED_CLIENT = """#!{python}
import json, os, shutil, subprocess, sys
from pathlib import Path

at = Path(sys.argv[1])
if code := subprocess.run([{stub!r}, *sys.argv[1:]]).returncode:
    sys.exit(code)
shutil.copytree(Path({made!r}) / at.name, at, dirs_exist_ok=True)
export = at / "artifacts" / "client_run.json"
seed = {{"send_order_seed": os.environ["COMPASS_HARNESS_SEND_ORDER_SEED"]}}
export.write_text(json.dumps(json.loads(export.read_text()) | seed))
"""


def test_a_seeded_1p1d_space_runs_each_point_per_seed_and_its_row_gives_each_mean_and_value(
    tmp_path, simulating, monkeypatch, capsys  # noqa: F811
):
    """The named result: a 1P1D space at seeds 0 and 1, each seed's run a
    `made` export, seed 1's at c1 twice as slow; at c4 seed 1's a coverage
    report; at c8 seed 1's client fails. Its SLO, TTFT p90 at most 1.6 times
    `TTFT`, seed 1 at c1 misses alone, and their mean meets."""
    monkeypatch.setenv("AITER_LOG_LEVEL", "WARNING")
    publish_readings(tmp_path / "store", simulating.config)
    law_file(tmp_path, law(simulating, relay=True))
    sides = {"prefill": (1, 1), "decode": (1, 1)}
    given = {"p-c1-s1": {"scale": 2.0}, "p-c4-s1": {"summary": COVERAGE}}
    for n in (1, 4, 8):
        for seed in "01":
            name = f"p-c{n}-s{seed}"
            made(tmp_path / "made" / name, n, sides=sides, **given.get(name, {}))
    client, stub = tmp_path / "seeded", str(simulate.CLIENT)
    prepared = str(tmp_path / "made")
    text = SEEDED_CLIENT.format(python=sys.executable, stub=stub, made=prepared)
    client.write_text(text)
    client.chmod(0o755)
    monkeypatch.setattr(simulate, "CLIENT", client)
    monkeypatch.setenv("STUB_CLIENT_FAIL", "p-c8-s1")
    block = {"deployment": "1p1d", "env": {"STUB_BOTH": "1"}}
    fields = {"seeds": [0, 1], "slo": {"max_ttft_p90_s": 1.6 * TTFT}}

    searched(
        tmp_path, {"p": block}, network=NETWORK, concurrency=[1, 4, 8], fields=fields
    )

    out = tmp_path / "out"
    exports = sorted(out.glob(f"{simulate.RUNS}/*/{curves.CLIENT_RUN}"))
    stated = {e.relative_to(out).parts[1]: json.loads(e.read_text()) for e in exports}
    assert {run: e["send_order_seed"] for run, e in stated.items()} == {
        f"p-c{n}-s{seed}": seed for n in (1, 4) for seed in "01"
    } | {"p-c8-s0": "0"}
    held = rows(json.loads((out / results.RESULTS).read_text()))
    assert list(held) == ["p-c1", "p-c4", "p-c8"]
    c1, tpg = held["p-c1"], TOKENS / 11.65 / 2
    each = c1["seeds"]
    assert list(each) == ["0", "1"]
    assert each["0"]["throughput per GPU"] == pytest.approx(tpg)
    assert each["1"]["throughput per GPU"] == pytest.approx(tpg / 2)
    assert (each["0"]["p90 TTFT"], each["1"]["p90 TTFT"]) == pytest.approx(
        (TTFT, 2 * TTFT)
    )
    for metric in results.METRICS:
        mean = (each["0"][metric] + each["1"][metric]) / 2
        assert c1[metric] == pytest.approx(mean, rel=1e-12), metric
    assert (c1["slo_mark"], c1["slo_met"], c1["refusal"]) == ("met", True, None)
    assert c1["run"] == str(out / simulate.RUNS / "p-c1-s0")
    c4 = held["p-c4"]
    assert c4["refusal"] == f"seed 1: coverage report: {REFUSED}, 3 times"
    assert (c4["grading"], c4["frontier"]) == ("coverage report", False)
    c8 = held["p-c8"]
    assert c8["refusal"].startswith(
        "seed 1 failed after 2 tries: client: aiperf: exited 1; see "
    )
    assert (c8["throughput per GPU"], c8["slo_mark"], c8["seeds"]) == (None,) * 3
    printed = capsys.readouterr().out
    # Each metric's cell: the mean, then each seed's value, as the column shows one.
    shown, ttft = (
        "{} (s0 {}, s1 {})".format(
            *(results.METRICS[m][1].format(r[m]) for r in (c1, each["0"], each["1"]))
        )
        for m in ("throughput per GPU", "p90 TTFT")
    )
    (line,) = [x for x in printed.splitlines() if x.startswith("p | 1 | ")]
    assert line.startswith(f"p | 1 | {shown} | ") and f" | {ttft} | " in line
    with capsys.disabled():
        for run, export in stated.items():
            print(f"\n{run}: send_order_seed {export['send_order_seed']}", end="")
        print(f"\n{line}")
