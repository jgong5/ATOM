# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What limits a simulated prefill-decode run and what its neighbours could gain,
`python -m compass.tools.report.bottleneck OUT`, on the deployment
`test_report_split` lays out, its request split written by `split.write`.

Its two requests wait 0.2 and 0.8 s for the prefill, take 0.7 and 0.3 s there and
0.4 s to their first decode forward, and last 2.0 and 1.8 s. Four sessions and
two requests in 4 s make a turn of 8 s."""

import gzip
import json
import shutil

import pytest
from test_report_split import _deployment, _export, _line, _record

from compass.cost.records import CLIENT_RUN, EXPORT, TRANSFERS
from compass.engines.atom.report import split
from compass.tools.report import bottleneck
from compass.tools.report.curves import CONCURRENCY

WAITS = {"request_queue_time_seconds": 0.3, "pd_kv_transfer_seconds": 0.1}


def _waits(run, waits):
    """`waits`' means over two decode ranks' files, a request each: one waited half
    as long as the mean, the other half as long again. Each also counts a request
    from before the measured window, and one from after it."""
    for rank, part in enumerate((0.5, 1.5)):
        text, at = "", f'{{dp_rank="{rank}"}}'
        for k, v in waits.items():
            for n, (total, t) in enumerate(((7.0, -1.5), (part * v, 2.7), (9.0, 3.5))):
                held = total + (7.0 if n else 0.0) + (part * v if n > 1 else 0.0)
                text += f"atom:{k}_sum{at} {held} {t}\natom:{k}_count{at} {n + 1} {t}\n"
        with gzip.open(run / f"metrics-engine-D.dp{rank}.om.gz", "wt") as f:
            f.write(text + "# EOF\n")


def _run(run, busy=1.0, waits=WAITS, meta=None, stages=1, prefills=1, decodes=1):
    """A simulated run's directory: `test_report_split`'s deployment, each
    forward's device busy `busy` times its length on the prefill side, whose
    `stages` run one after another; `waits`, the decode engines' means; a warm-up
    request beside the two; and their ITLs, 10 and 20 ms. More instances of a side
    are copies of its one."""
    _deployment(run, d=0.0, simulated=True)
    for k in range(1, stages):
        s = 0.01 * k
        lines = [
            _line(0, 1.2 + s, 1.5 + s, [(1, 64, 64)], produces_output=False),
            _line(1, 1.5 + s, 1.9 + s, [(1, 136, 200)], [(1, "ka", "pa")]),
            _line(2, 1.9 + s, 2.2 + s, [(2, 50, 50)], [(2, "kb", "pb")]),
        ]
        _record(run / "prefill", lines, True, stage=f"pp{k}.")
    for side, cards in (("prefill", 1), ("decode", 4)):
        for path in (run / side / "steps").glob("*.cost.jsonl"):
            first, *rest = map(json.loads, path.read_text().splitlines())
            scale = busy if side == "prefill" else 1.0
            for c in rest:
                c |= {"device_s": c["group_s"] * scale, "draft_s": 0.0}
            path.write_text("".join(json.dumps(c) + "\n" for c in (first, *rest)))
            engine = path.with_name(path.name.replace(".cost.jsonl", ".engine.json"))
            engine.write_text(json.dumps({"tensor_parallel_size": cards}))
    meta = {"run_file": {}} if meta is None else meta
    (run / "run.json").write_text(json.dumps({"kv_link": "intra_node"} | meta))
    priced = {"steps": 10, "extrapolated_steps": 4}
    (run / "lp-engine-D.json").write_text(json.dumps({"priced": priced}))
    _waits(run, waits or {})
    export = {"benchmark_duration": 4.0, "request_count": 2.0}
    export["request_latency"] = 1900.0  # ms
    (run / EXPORT).write_text(json.dumps({k: {"avg": v} for k, v in export.items()}))
    (run / CLIENT_RUN).write_text(json.dumps({"arguments": {CONCURRENCY: 4}}))
    split.write(run)
    # A step of the warm-up, and one that outlasts the client.
    around = [{"t_s": t, "device_s": 5.0, "draft_s": 0.0} for t in (-1.5, 3.2)]
    for path in run.glob("*/steps/*.cost.jsonl"):
        with open(path, "a") as f:
            f.writelines(json.dumps(c) + "\n" for c in around)
    _edit(run, lambda a, b: [a | {"native_itl_s": 0.01}, b | {"native_itl_s": 0.02}])
    warm = {"phase": "warmup", "e2el_s": 90.0, "queue_s": 50.0}
    _edit(run, lambda a, b: [a, b, a | warm])
    for side, n in (("prefill", prefills), ("decode", decodes)):
        for k in range(n if n > 1 else 0):
            shutil.copytree(run / side, run / f"{side}{k}")
        if n > 1:
            shutil.rmtree(run / side)
    return run


def _edit(run, change):
    """`run`'s split, unless refused, with its requests as `change` returns them."""
    held = json.loads((run / split.FILE).read_text())
    if "requests" in held:
        held["requests"] = change(*held["requests"])
        (run / split.FILE).write_text(json.dumps(held))


def _moves(report) -> dict:
    return {r["change"]: r for r in report["neighbours"]}


def test_a_turn_is_split_into_where_its_seconds_go(tmp_path, monkeypatch):
    monkeypatch.setattr(bottleneck, "WINDOW_S", 1.0)

    out = bottleneck.read(_run(tmp_path / "run"))

    assert out["turn"] == pytest.approx(
        {
            "thinking": 6.1,
            "prefill queue": 0.5,
            "prefill": 0.5,
            "way to decode": 0.1,
            "decode admission": 0.2,
            "KV transfer": 0.1,
            "first token out": 0.245,
            "decode": 0.255,
        }
    )
    assert [r["part"] for r in out["limits"]][:2] == ["prefill queue", "prefill"]
    # 1.0 s of forwards in the 4 s to the last request's end at 3.0, all from 1.2 on.
    assert out["cards"]["prefill"]["prefill/dp0"] == pytest.approx(
        {"share": 0.25, "p90": 0.7}
    )
    assert out["extrapolated"] == 0.4 and out["what_if"] == {}
    # Request A loads 64 tokens' stored KV and waits 0.2 s, B none and 0.8 s.
    assert out["loading"] == pytest.approx(
        {"requests": 1, "seconds": 0.2, "others": 0.8}
    )


def test_a_neighbour_that_loses_at_its_best_is_ruled_out(tmp_path):
    moves = _moves(bottleneck.read(_run(tmp_path / "run")))

    # A second prefill at best leaves 8 - 0.5 - 0.5 - 0.1 - 0.1 s on 6 GPUs, not 5; a
    # second decode 8 - 0.4 s less half the decoding on 9.
    assert set(moves) == {"one prefill instance more", "one decode instance more"}
    more = moves["one prefill instance more"]
    assert (more["gpus"], more["verdict"]) == (6, "ruled out")
    assert more["gain_at_most"] == pytest.approx(8 / 6.8 * 5 / 6 - 1)
    more = moves["one decode instance more"]
    assert (more["gpus"], more["verdict"]) == (9, "ruled out")
    assert more["gain_at_most"] == pytest.approx(8 / 7.35 * 5 / 9 - 1)


@pytest.mark.parametrize(
    "limit, more_decode",
    [(1.0, "ruled out"), (1.15, "simulate next"), (1.2, "simulate next")],
)
def test_a_run_that_misses_a_bound_is_led_to_the_neighbours_that_could_meet_it(
    tmp_path, limit, more_decode
):
    """TTFT p90 is 1.65 s. With a second prefill instance it could be 0.32 s, its
    first token's alone: which request waited to be admitted is not known. With a
    second decode instance it could be 1.16 s, half of its first token's 0.34 and
    0.15 s left: 1% past a bound of 1.15 s, too near to rule it out."""
    out = bottleneck.read(_run(tmp_path / "run"), {"max_ttft_p90_s": limit})

    assert out["missed"] == pytest.approx({"max_ttft_p90_s": 1.649})
    moves = _moves(out)
    more = moves["one prefill instance more"]
    assert more["verdict"] == "simulate next"
    assert more["at_best"] == pytest.approx({"max_ttft_p90_s": 0.321})
    more = moves["one decode instance more"]
    assert more["verdict"] == more_decode
    assert more["at_best"] == pytest.approx({"max_ttft_p90_s": 1.1645})
    if limit == 1.0:
        assert more["why"] == "cannot meet max_ttft_p90_s, 1.16 at best"


@pytest.mark.parametrize(
    "limit, more_prefill, more_decode, fewer",
    [
        (60, "ruled out", "simulate next", "not decided"),
        (120, "ruled out", "ruled out", "not decided"),
    ],
)
def test_interactivity_is_bound_by_the_decode_side_alone(
    tmp_path, limit, more_prefill, more_decode, fewer
):
    """ITL p90 is 19 ms, 52.6 tok/s: another prefill leaves it, another decode
    halves it at best, and one prefill fewer leaves the decode side less to do."""
    run = _run(tmp_path / "run", prefills=2)

    out = bottleneck.read(run, {"min_interactivity_p90": limit})

    assert out["missed"] == pytest.approx({"min_interactivity_p90": 1 / 0.019})
    moves = _moves(out)
    assert moves["one prefill instance more"]["verdict"] == more_prefill
    more = moves["one decode instance more"]
    assert more["verdict"] == more_decode
    assert more["at_best"] == pytest.approx({"min_interactivity_p90": 2 / 0.019})
    assert moves["one prefill instance fewer"]["verdict"] == fewer


def test_another_prefill_leaves_the_waits_to_be_admitted_to_the_decode_side(tmp_path):
    """All 0.4 s of a hand-over is that wait: the request whose first token takes 0.15 s
    more keeps 0.55 s, whatever the prefill side does."""
    waits = {"request_queue_time_seconds": 0.4, "pd_kv_transfer_seconds": 0.0}
    run = _run(tmp_path / "run", waits=waits)

    more = _moves(bottleneck.read(run, {"max_ttft_p90_s": 0.5}))
    more = more["one prefill instance more"]

    assert more["verdict"] == "ruled out"
    assert more["at_best"] == pytest.approx({"max_ttft_p90_s": 0.55})


@pytest.mark.parametrize(
    "values, seconds, least",
    [
        (range(1, 11), 0.0, 9.0),
        (range(1, 11), 3.0, 7.0),  # 2 s off the 9 and 1 s off the 8; the 10 may stay
        ([3.0] * 95 + [40.0] * 5, 90.0, 2.0),
    ],
)
def test_seconds_taken_off_a_few_requests_lower_the_percentile_no_further(
    values, seconds, least
):
    assert bottleneck._spared(list(values), seconds) == pytest.approx(least)


def test_a_run_whose_every_request_loads_stored_kv_says_so(tmp_path, capsys):
    run = _run(tmp_path / "run")
    _edit(run, lambda *rs: [r | {"lmcache_load_tokens": 64} for r in rs])

    bottleneck.main([str(run)])

    assert "2 requests load stored KV and wait 0.50 s, the others are none" in (
        capsys.readouterr().out
    )


def test_a_bound_with_no_value_is_missed_and_rules_nothing_out(tmp_path, capsys):
    run = _run(tmp_path / "run")
    _edit(run, lambda *rs: [r | {"native_itl_s": None} for r in rs])

    bottleneck.main([str(run), "--slo", "min_interactivity_p90=30"])

    out = capsys.readouterr().out
    assert "min_interactivity_p90 30: missed, no value" in out
    assert "cannot meet" not in out


@pytest.mark.parametrize("limit, verdict", [(1.05, "ruled out"), (1.3, "not decided")])
def test_one_fewer_of_a_side_may_meet_a_bound_as_the_other_side_empties(
    tmp_path, limit, verdict
):
    """The prefill side holds a request 1.08 s at the 90th percentile and what
    follows 0.72 s: fewer prefills leave at least the first, fewer decodes the
    second."""
    run = _run(tmp_path / "run", prefills=2, decodes=2)

    moves = _moves(bottleneck.read(run, {"max_ttft_p90_s": limit}))

    fewer = moves["one prefill instance fewer"]
    assert fewer["at_best"] == pytest.approx({"max_ttft_p90_s": 1.08})
    assert fewer["verdict"] == verdict
    fewer = moves["one decode instance fewer"]
    assert fewer["at_best"] == pytest.approx({"max_ttft_p90_s": 0.721})
    assert (fewer["gpus"], fewer["verdict"]) == (6, "not decided")
    assert fewer["gain_at_most"] == pytest.approx(10 / 6 - 1)


@pytest.mark.parametrize(
    "busy, verdict, why",
    [
        (1.0, "simulate next", "at best more"),
        (1.8, "not decided", "90% busy"),
        (2.8, "not decided", "140% busy"),
    ],
)
def test_fewer_prefill_stages_are_judged_by_the_load_they_would_carry(
    tmp_path, busy, verdict, why
):
    """Two stages, each busy 25% of the run times `busy`: one would be 50, 90 or
    140% busy."""
    moves = _moves(bottleneck.read(_run(tmp_path / "run", busy=busy, stages=2)))

    fewer = moves["one prefill stage fewer"]
    assert (fewer["gpus"], fewer["verdict"]) == (5, verdict)
    assert fewer["gain_at_most"] == pytest.approx(6 / 5 - 1) and why in fewer["why"]
    more = moves["one prefill stage more"]
    # At best the prefill's own 0.5 + 0.51 s are gone, the way to decode is not.
    assert more["gpus"] == 7
    assert more["gain_at_most"] == pytest.approx(8 / 6.99 * 6 / 7 - 1)


def test_one_of_two_prefills_fewer_carries_both_loads(tmp_path):
    moves = _moves(bottleneck.read(_run(tmp_path / "run", busy=2.0, prefills=2)))

    fewer = moves["one prefill instance fewer"]
    assert (fewer["gpus"], fewer["verdict"]) == (5, "not decided")
    assert fewer["why"] == "batched as here, its prefill would be 100% busy"


def test_the_decode_engines_waits_split_no_more_than_the_hand_over(tmp_path):
    waits = {"request_queue_time_seconds": 0.9, "pd_kv_transfer_seconds": 0.6}

    turn = bottleneck.read(_run(tmp_path / "run", waits=waits))["turn"]

    assert turn["KV transfer"] == pytest.approx(0.4)
    assert (turn["way to decode"], turn["decode admission"]) == (0.0, 0.0)


@pytest.mark.parametrize(
    "early, why", [(False, "wrote no waits"), (True, "under early handoff")]
)
def test_a_hand_over_the_waits_do_not_split_is_printed_whole(tmp_path, early, why):
    """The decode engines wrote none, or theirs start while the prefill runs: a
    prefill side writes `TRANSFERS` under early handoff alone."""
    run = _run(tmp_path / "run", waits=WAITS if early else None)
    if early:
        (run / "prefill" / "steps" / TRANSFERS).write_text("")

    out = bottleneck.read(run)

    assert out["turn"]["way to decode"] == pytest.approx(0.4)
    assert out["turn"]["KV transfer"] == 0.0
    assert any(why in line for line in bottleneck.lines(out))


def test_the_command_prints_the_report_and_titles_a_what_if(tmp_path, capsys):
    run = _run(
        tmp_path / "run", meta={"run_file": {"device_time_factor": {"decode": 0.8}}}
    )
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}

    slo = ["--slo", "max_ttft_p90_s=1", "--slo", "min_interactivity_p90=50"]
    bottleneck.main([str(run), *slo])

    out = capsys.readouterr().out
    assert out.startswith('what-if run: {"device_time_factor": {"decode": 0.8}}\n')
    assert "max_ttft_p90_s 1: missed, 1.65" in out
    assert "min_interactivity_p90 50: met" in out
    assert "4 sessions, 2 of 2 requests split" in out
    assert "1 requests load stored KV and wait 0.20 s, the others 0.80 s" in out
    assert "simulate next, could meet max_ttft_p90_s" in out
    bottleneck.main([str(run), "--json"])
    assert json.loads(capsys.readouterr().out)["sessions"] == 4
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == before


def test_the_help_says_what_each_line_means(capsys):
    with pytest.raises(SystemExit) as left:
        bottleneck.main(["--help"])
    assert left.value.code == 0
    out = capsys.readouterr().out
    for part in ("turn", "cards", "limits", "neighbours"):
        assert f"- ``{part}``: " in out


def _lone(run):
    run.mkdir()
    (run / "run.json").write_text("{}")


def _no_split(run):
    (_run(run) / split.FILE).unlink()


def _refused_split(run):
    (_run(run) / split.FILE).write_text(json.dumps({"refused": "why"}))


def _no_costs(run):
    path = _run(run) / "decode" / "steps" / "dp0.cost.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")


def _exported(run, sessions=4, **values):
    path = _run(run) / EXPORT
    export = json.loads(path.read_text())
    path.write_text(json.dumps(export | {k: {"avg": v} for k, v in values.items()}))
    (run / CLIENT_RUN).write_text(json.dumps({"arguments": {CONCURRENCY: sessions}}))


@pytest.mark.parametrize(
    "make, why",
    [
        (_lone, "it holds no prefill/ and decode/"),
        (lambda run: _run(run, meta={}), "it is a real run"),
        (_no_split, f"it holds no {split.FILE}"),
        (_refused_split, f"its {split.FILE} is refused: why"),
        (_no_costs, "a side holds no cost lines"),
        (
            lambda run: _exported(run, request_latency=2200.0),
            "requests last 1.900 s on average and its export says 2.200 s",
        ),
        (lambda run: _exported(run, request_count=3.0), "splits 2 of 3 requests"),
        (lambda run: _exported(run, sessions=None), "it is no closed loop"),
        # A session's turn is 1.5 s and its request lasts 1.9.
        (
            lambda run: _exported(run, sessions=1, benchmark_duration=3.0),
            "sessions each hold 1.27 requests at a time",
        ),
    ],
)
def test_a_run_it_cannot_read_is_refused_saying_why(tmp_path, make, why):
    make(tmp_path / "run")

    with pytest.raises(SystemExit) as refused:
        bottleneck.main([str(tmp_path / "run")])

    assert "refused: " in str(refused.value) and why in str(refused.value)


def _real(run):
    """`_run`'s real counterpart, whose requests reach their first decode forward
    0.1 s sooner, and so their client, and whose sessions think as long: a turn of
    7.9 s."""
    _deployment(run, "intra_node", d=-0.1)
    shutil.rmtree(run / "artifacts")
    _export(run, [("xa", "a", 1.0, 1.54, 1.9), ("xb", "b", 1.1, 1.55, 1.7)])
    for side, cards in (("prefill", 1), ("decode", 4)):
        engine = {"tensor_parallel_size": cards, "num_kvcache_blocks": 100}
        (run / side / "steps" / "dp0.engine.json").write_text(json.dumps(engine))
    export = {"benchmark_duration": 3.95, "request_count": 2, "request_latency": 1800.0}
    (run / EXPORT).write_text(json.dumps({k: {"avg": v} for k, v in export.items()}))
    (run / CLIENT_RUN).write_text(json.dumps({"arguments": {CONCURRENCY: 4}}))
    split.write(run)
    return run


def test_a_gap_between_a_simulated_turn_and_a_real_one_is_placed_in_its_part(
    tmp_path,
):
    out = bottleneck.against(_run(tmp_path / "run"), _real(tmp_path / "real"))

    assert (out["simulated"]["turn"], out["real"]["turn"]) == pytest.approx((8.0, 7.9))
    gap = {part: r["difference"] for part, r in out["parts"].items()}
    assert gap == pytest.approx(
        {
            "thinking": 0.0,
            "prefill queue": 0.0,
            "prefill": 0.0,
            "hand-over": 0.1,
            "first token out": 0.0,
            "decode": 0.0,
        }
    )
    assert out["largest"] == "hand-over"
    queued = out["parts"]["prefill queue"]
    assert queued["real"] == pytest.approx({"mean": 0.5, "p50": 0.5, "p90": 0.74})
    assert out["settings"] == ["prefill, decode num_kvcache_blocks: None / 100"]


def test_the_command_prints_the_two_turns_side_by_side(tmp_path, capsys):
    run, real = _run(tmp_path / "run"), _real(tmp_path / "real")

    bottleneck.main([str(run), "--against", str(real)])

    out = capsys.readouterr().out
    assert f"beside {real}: seconds, simulated / real" in out
    assert "2 of its 2 requests split" in out
    assert "a turn               8.00 /  7.90       +0.10" in out
    assert "the largest difference is in: hand-over" in out


def _lost(run):
    _edit(run, lambda a, b: [a])


def _given(run, **arguments):
    given = {"arguments": {CONCURRENCY: 4} | arguments}
    (run / CLIENT_RUN).write_text(json.dumps(given))


def _sent(run):
    (run / bottleneck.WORKLOAD).write_text(json.dumps({"dataset_sha256": "a"}))


def _narrower(run):
    path = run / "decode" / "steps" / "dp0.engine.json"
    path.write_text(json.dumps({"tensor_parallel_size": 2}))


def _what_if(run):
    held = {"run_file": {"device_time_factor": {"decode": 0.8}}}
    (run / "run.json").write_text(json.dumps(held))


@pytest.mark.parametrize(
    "of, change, why",
    [
        ("real", lambda r: _given(r, seed=1), "seed is 1 there and None here"),
        ("real", _sent, "the workload"),
        ("real", _narrower, "decode is 'tensor_parallel_size 2, dp0' there"),
        ("real", _what_if, "is a simulated run"),
        ("real", _lost, "splits 1 of 2 requests"),
        ("run", _what_if, "it is a what-if run"),
    ],
)
def test_a_pair_of_different_runs_is_refused_naming_what_differs(
    tmp_path, of, change, why
):
    runs = {"run": _run(tmp_path / "run"), "real": _real(tmp_path / "real")}
    change(runs[of])

    with pytest.raises(ValueError) as refused:
        bottleneck.against(runs["run"], runs["real"])

    assert why in str(refused.value)
