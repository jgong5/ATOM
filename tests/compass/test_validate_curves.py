# SPDX-License-Identifier: MIT
"""Curves and per-point verdicts: `python -m compass.tools.validate --curves OUT ARM...`
on runs laid out as `compass record`, `compass run` and `client.sh` write them.

`RECORDS` and `SERVER_METRICS` are one aiperf export: a warmup record, an errored
one, one naming no phase, one with no inter-token latency, one whose
inter-token latency is 0, one with no output token, and one metric given bare
rather than as {"value": ...}; counters under two of the names InferenceX
accepts, one in two series and one stated as `sum`. `INFERENCEX` is what
InferenceX's agentic results code at SemiAnalysisAI/InferenceX 4b94f096 gives
for them on a TP4 run, worked by hand from that code beside each value:
`artifacts.load_records_with_accounting` keeps the eight records from the third
on; `request_metrics.compute_request_metrics` takes its percentiles linearly
between ranks over the positive values, and `build_result` divides throughput
by 4 GPUs; `backends.atom.AtomBackend.populate` gives the hit rates.
"""

import json
from statistics import fmean

import pytest

from compass.core.carriers import EPOCH_NS
from compass.tools.report import curves
from compass.tools.validate.__main__ import main

B = 1794264000000000000
RECORDS = [
    {
        "metadata": {
            "benchmark_phase": "warmup",
            "request_start_ns": 1794264000000000000,
            "request_end_ns": 1794264000900000000,
        },
        "metrics": {
            "time_to_first_token": {"value": 600.0, "unit": "ms"},
            "inter_token_latency": {"value": 20.0, "unit": "ms"},
            "request_latency": {"value": 900.0, "unit": "ms"},
            "input_sequence_length": {"value": 7000, "unit": "tokens"},
            "output_sequence_length": {"value": 16, "unit": "tokens"},
        },
    },
    {
        "metadata": {
            "benchmark_phase": "profiling",
            "request_start_ns": 1794264001000000000,
            "request_end_ns": 1794264061000000000,
        },
        "error": {"type": "TimeoutError", "message": "request timed out"},
        "metrics": {"input_sequence_length": {"value": 5000, "unit": "tokens"}},
    },
    {
        "metadata": {
            "request_start_ns": 1794264001200000000,
            "request_end_ns": 1794264004400000000,
        },
        "metrics": {
            "time_to_first_token": {"value": 812.5, "unit": "ms"},
            "inter_token_latency": {"value": 21.25, "unit": "ms"},
            "request_latency": {"value": 3200.0, "unit": "ms"},
            "input_sequence_length": {"value": 9000, "unit": "tokens"},
            "output_sequence_length": {"value": 112, "unit": "tokens"},
        },
    },
    {
        "metadata": {
            "benchmark_phase": "profiling",
            "request_start_ns": 1794264002000000000,
            "request_end_ns": 1794264009500000000,
        },
        "metrics": {
            "time_to_first_token": {"value": 1430.0, "unit": "ms"},
            "inter_token_latency": {"value": 24.5, "unit": "ms"},
            "request_latency": {"value": 7500.0, "unit": "ms"},
            "input_sequence_length": {"value": 31000, "unit": "tokens"},
            "output_sequence_length": {"value": 248, "unit": "tokens"},
        },
    },
    {
        "metadata": {
            "benchmark_phase": "profiling",
            "request_start_ns": 1794264004500000000,
            "request_end_ns": 1794264006100000000,
        },
        "metrics": {
            "time_to_first_token": {"value": 240.25, "unit": "ms"},
            "inter_token_latency": {"value": 19.75, "unit": "ms"},
            "request_latency": {"value": 1600.0, "unit": "ms"},
            "input_sequence_length": {"value": 2200, "unit": "tokens"},
            "output_sequence_length": {"value": 69, "unit": "tokens"},
        },
    },
    {
        "metadata": {
            "benchmark_phase": "profiling",
            "request_start_ns": 1794264006000000000,
            "request_end_ns": 1794264006350000000,
        },
        "metrics": {
            "time_to_first_token": {"value": 350.0, "unit": "ms"},
            "request_latency": {"value": 350.0, "unit": "ms"},
            "input_sequence_length": {"value": 15000, "unit": "tokens"},
            "output_sequence_length": {"value": 1, "unit": "tokens"},
        },
    },
    {
        "metadata": {
            "benchmark_phase": "profiling",
            "request_start_ns": 1794264006200000000,
            "request_end_ns": 1794264007000000000,
        },
        "metrics": {
            "time_to_first_token": {"value": 700.0, "unit": "ms"},
            "inter_token_latency": {"value": 0.0, "unit": "ms"},
            "request_latency": {"value": 800.0, "unit": "ms"},
            "input_sequence_length": {"value": 4000, "unit": "tokens"},
            "output_sequence_length": {"value": 2, "unit": "tokens"},
        },
    },
    {
        "metadata": {
            "benchmark_phase": "profiling",
            "request_start_ns": 1794264007100000000,
            "request_end_ns": 1794264012850000000,
        },
        "metrics": {
            "time_to_first_token": {"value": 980.0, "unit": "ms"},
            "inter_token_latency": {"value": 27.0, "unit": "ms"},
            "request_latency": {"value": 5750.0, "unit": "ms"},
            "input_sequence_length": {"value": 48000, "unit": "tokens"},
            "output_sequence_length": {"value": 176, "unit": "tokens"},
        },
    },
    {
        "metadata": {
            "benchmark_phase": "profiling",
            "request_start_ns": 1794264009600000000,
            "request_end_ns": 1794264011900000000,
        },
        "metrics": {
            "time_to_first_token": {"value": 455.5, "unit": "ms"},
            "inter_token_latency": {"value": 22.0, "unit": "ms"},
            "request_latency": {"value": 2300.0, "unit": "ms"},
            "input_sequence_length": {"value": 6100, "unit": "tokens"},
            "output_sequence_length": 85,
        },
    },
    {
        "metadata": {
            "benchmark_phase": "profiling",
            "request_start_ns": 1794264010000000000,
            "request_end_ns": 1794264010900000000,
        },
        "metrics": {
            "time_to_first_token": {"value": 900.0, "unit": "ms"},
            "request_latency": {"value": 900.0, "unit": "ms"},
            "input_sequence_length": {"value": 12000, "unit": "tokens"},
            "output_sequence_length": {"value": 0, "unit": "tokens"},
        },
    },
]
SERVER_METRICS = {
    "metrics": {
        "atom:prefix_cache_cached_tokens": {
            "type": "counter",
            "series": [{"stats": {"total": 41000.0, "rate": 11.4}}],
        },
        "atom_prefix_cache_cached_tokens_total": {
            "type": "counter",
            "series": [{"stats": {"sum": 900.0}}],
        },
        "atom:prefix_cache_full_tokens": {
            "type": "counter",
            "series": [
                {"labels": {"endpoint": "a"}, "stats": {"total": 52000.0}},
                {"labels": {"endpoint": "b"}, "stats": {"total": 8000.0}},
            ],
        },
        "atom:lmcache_loaded_tokens": {
            "type": "counter",
            "series": [{"stats": {"total": 6000.0}}],
        },
    }
}
INFERENCEX = {
    # 127300 input and 693 output tokens from 1.2 s to 12.85 s after B.
    "throughput per GPU": (127300 + 693) / 11.65 / 4,
    # Inter-token latencies 19.75, 21.25, 22, 24.5, 27 ms (0 and absent dropped):
    # p90 at rank 3.6, p50 at rank 2.
    "p90 interactivity": 1 / (0.0245 + 0.6 * (0.027 - 0.0245)),
    "median TPOT": 0.022,
    # Latency per output token of seven records (no output token dropped);
    # the two largest, 0.35 and 0.4 s, hold rank 5.4.
    "p90 E2E-normalized interactivity": 1 / (0.35 + 0.4 * (0.4 - 0.35)),
    # Eight TTFTs; 0.98 and 1.43 s hold rank 6.3.
    "p90 TTFT": 0.98 + 0.3 * (1.43 - 0.98),
    "GPU hit rate": (41000 + 900) / (52000 + 8000),
    "CPU hit rate": 6000 / (52000 + 8000),
}
#: The client arguments every run of a point is given, less its concurrency.
ARGUMENTS = {"scenario": "inferencex-agentx-mvp", "phases.profiling.duration": 3600.0}
#: Each value of a run in `RECORDS` that scales with its time.
TIMED = ("time_to_first_token", "inter_token_latency", "request_latency")


def _run(d, concurrency, scale=1.0, server=True, tp=4, **arguments):
    """A run of `RECORDS` at `concurrency` with every time `scale` times as
    long, and `SERVER_METRICS` unless not `server`."""
    (d / "artifacts").mkdir(parents=True)
    (d / "steps").mkdir()
    lines = []
    for r in json.loads(json.dumps(RECORDS)):
        meta = r["metadata"]
        for k in ("request_start_ns", "request_end_ns"):
            meta[k] = B + round((meta[k] - B) * scale)
        for k in TIMED:
            if k in r["metrics"]:
                r["metrics"][k]["value"] *= scale
        lines.append(json.dumps(r) + "\n")
    (d / curves.RECORDS).write_text("".join(lines))
    given = ARGUMENTS | {curves.CONCURRENCY: concurrency} | arguments
    (d / curves.CLIENT_RUN).write_text(json.dumps({"arguments": given}))
    engine = {"tensor_parallel_size": tp, "data_parallel_size": 1}
    (d / curves.ENGINE_RECORD).write_text(json.dumps(engine))
    if server:
        (d / curves.SERVER_METRICS).write_text(json.dumps(SERVER_METRICS))
    return d


def _point(d, concurrency, real=(1.0, 1.04, 0.97), tp=4, **simulated):
    """A point of real runs at `real` scales and each simulated backend's run
    at its scale, with no server metrics, as a simulated client scrapes none,
    all at TP `tp`."""
    for k, scale in enumerate(real, start=1):
        _run(d / f"real{k}", concurrency, scale, tp=tp)
    for backend, scale in simulated.items():
        _run(d / backend, concurrency, scale, server=False, tp=tp)
    return d


def arms(root) -> tuple:
    """The test's two arms under `root`: TP4 at c=1 and c=4, the latter priced
    by two backends, and TP2 at c=2."""
    tp4, tp2 = root / "tp4", root / "tp2"
    _point(tp4 / "c4", 4, step_linear=1.01, step_grid=1.2)
    _point(tp4 / "c1", 1, step_linear=0.99)
    _point(tp2 / "c2", 2, tp=2, step_linear=1.06)
    return tp4, tp2


def _table(out: str) -> dict:
    """The verdict table printed: {(arm, concurrency, run, metric): (value, verdict)}."""
    lines = out.strip().splitlines()
    assert lines[0] == "arm | concurrency | run | metric | value | verdict"
    rows = [line.split(" | ") for line in lines[1:]]
    return {(a, int(c), r, m): (v, verdict) for a, c, r, m, v, verdict in rows}


def test_each_metric_equals_inferencex_on_the_export_fixture(tmp_path):
    got = curves.metrics(_run(tmp_path / "real1", 4))
    assert got.pop("concurrency") == 4
    assert set(got) == set(INFERENCEX)
    for name, value in INFERENCEX.items():
        assert got[name] == pytest.approx(value, rel=1e-12), name


def test_a_run_with_no_server_metrics_has_no_hit_rates(tmp_path):
    got = curves.metrics(_run(tmp_path / "step_linear", 4, server=False))
    assert got["GPU hit rate"] is None and got["CPU hit rate"] is None
    assert got["p90 TTFT"] == pytest.approx(INFERENCEX["p90 TTFT"], rel=1e-12)


def test_one_command_draws_each_arm_and_both_and_judges_every_point(tmp_path, capsys):
    tp4, tp2 = arms(tmp_path)
    out = tmp_path / "charts"
    main(["--curves", str(out), str(tp4), str(tp2)])
    for name in ("tp4.png", "tp2.png", "arms.png"):
        assert (out / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", name
    table = _table(capsys.readouterr().out)
    # Points by concurrency, each backend's metrics before its point's verdict.
    assert [k[1:3] for k in table if k[0] == "tp4" and k[3] == "point"] == [
        (1, "step_linear"),
        (4, "step_linear"),
        (4, "step_grid"),
    ]
    assert table["tp4", 4, "step_linear", "p90 TTFT (s)"][1] == "pass: in band"
    assert table["tp4", 4, "step_grid", "p90 TTFT (s)"][1] == "fail"
    assert table["tp4", 4, "step_grid", "point"][1].startswith(
        "fail: throughput per GPU"
    )
    # The simulated client scraped no server metrics: hit rates have no value.
    value, verdict = table["tp4", 4, "step_linear", "GPU hit rate"]
    assert (value, verdict) == ("no value in ['simulated']", "refused")
    assert table["tp4", 4, "step_linear", "point"] == (
        "3 real runs",
        "refused: GPU hit rate, CPU hit rate",
    )
    # Outside the band [0.97, 1.04] of times, 1.06 is within 10% of TTFT's mean
    # and not within 5% of median TPOT's.
    ttft = table["tp2", 2, "step_linear", "p90 TTFT (s)"]
    assert ttft[1] == "pass: within 10% of mean" and "limit 10%" in ttft[0]
    tpot = table["tp2", 2, "step_linear", "median TPOT (ms)"]
    assert tpot[1] == "fail" and "real mean 22.07," in tpot[0]
    e2e = "p90 E2E-normalized interactivity (tok/s/user)"
    assert table["tp2", 2, "step_linear", e2e][1] == "not judged"


def test_a_pass_in_a_band_wider_than_the_limit_says_so():
    real = {"real1": 100.0, "real2": 120.0, "real3": 90.0}
    assert curves.judge("p90 TTFT", real, 118.0)[1] == "pass: in band, past 10% of mean"
    assert curves.judge("p90 TTFT", real, 104.0)[1] == "pass: in band"
    assert curves.judge("median TPOT", real, 126.0)[1] == "fail"
    rates = {"real1": 0.60, "real2": 0.61, "real3": 0.62}
    value = (
        "simulated 63.50%; real mean 61.00%, band 60.00% to 62.00%;"
        " off mean 2.50 points, limit 2 points"
    )
    assert curves.judge("GPU hit rate", rates, 0.635) == (value, "fail")
    assert (
        curves.judge("GPU hit rate", rates, 0.592)[1] == "pass: within 2 points of mean"
    )


def test_a_point_is_refused_without_two_real_runs_or_one_set_of_arguments(tmp_path):
    arm = tmp_path / "arm"
    _point(arm / "c1", 1, real=(1.0,), step_linear=1.0)
    with pytest.raises(ValueError, match="holds 1 real"):
        main(["--curves", str(tmp_path / "out"), str(arm)])
    _run(arm / "c1" / "real2", 1, 1.0, **{"phases.profiling.duration": 600.0})
    with pytest.raises(
        ValueError, match=r"different client arguments: \['phases.profiling.duration'\]"
    ):
        main(["--curves", str(tmp_path / "out"), str(arm)])


def test_a_point_with_no_real_run_is_refused_not_dropped(tmp_path):
    arm = tmp_path / "arm"
    _point(arm / "c1", 1, step_linear=1.0)
    _point(arm / "c4", 4, real=(), step_linear=1.0)
    with pytest.raises(ValueError, match=r"c4 holds 0 real\*/ and \['step_linear'\]"):
        main(["--curves", str(tmp_path / "out"), str(arm)])


#: `RECORDS`' input and output tokens a second, from the first profiling
#: request's start to the last one's end, at scale 1.
TOKENS_PER_S = (127300 + 693) / 11.65


def _deployment(d, concurrency, scale=1.0, server=True, prefill=(1, 8), decode=(1, 8)):
    """`_run` laid out as `deploy.sh` writes a deployment: the client's
    `artifacts/` beside `prefill/` and `decode/`, each side's engine record at
    its (tensor parallel, data parallel[, pipeline parallel]) in its own
    `steps/`, and none beside them."""
    _run(d, concurrency, scale, server)
    (d / curves.ENGINE_RECORD).unlink()
    (d / "steps").rmdir()
    for side, (tp, dp, *pp) in (("prefill", prefill), ("decode", decode)):
        (d / side / "steps").mkdir(parents=True)
        engine = {"tensor_parallel_size": tp, "data_parallel_size": dp}
        if pp:
            engine["pipeline_parallel_size"] = pp[0]
        (d / side / curves.ENGINE_RECORD).write_text(json.dumps(engine))
    return d


def test_a_pipelined_side_counts_each_stage_s_gpus(tmp_path):
    # M3.1's 1P1D: P PP4 x TP1 (stage records pp1..pp3 beside the head's) and
    # D TP4: 4 + 4 GPUs, not 1 + 4.
    d = _deployment(tmp_path / "pd", 64, prefill=(1, 1), decode=(4, 1))
    steps = d / "prefill" / "steps"
    for k in (1, 2, 3):
        (steps / f"pp{k}.dp0.engine.json").write_text(
            json.dumps({"tensor_parallel_size": 1, "data_parallel_size": 1})
        )
    assert curves.gpus(d) == 8


@pytest.mark.parametrize("stages", ["stated", "records"])
def test_a_pipelined_context_parallel_side_counts_each_stage_s_context_ranks(
    tmp_path, stages
):
    # P PP4 x TP1 x PCP2, its stages stated by the head's record or by the
    # stage records beside it, and D TP4: 4 x 2 + 4 GPUs.
    prefill = (1, 1, 4) if stages == "stated" else (1, 1)
    d = _deployment(tmp_path / "pd", 64, prefill=prefill, decode=(4, 1))
    record = d / "prefill" / curves.ENGINE_RECORD
    engine = json.loads(record.read_text()) | {"prefill_context_parallel_size": 2}
    record.write_text(json.dumps(engine))
    if stages == "records":
        for k in (1, 2, 3):
            (record.parent / f"pp{k}.{record.name}").write_text(
                json.dumps({"tensor_parallel_size": 1, "data_parallel_size": 1})
            )
    assert curves.gpus(d) == 12


def test_a_deployment_counts_its_prefill_side_s_gpus_plus_its_decode_side_s(
    tmp_path, capsys
):
    pd, single, real = tmp_path / "pd", tmp_path / "tp8", (1.0, 1.04, 0.97)
    # A DPA8 prefill beside a TP4 decode: 8 + 4 GPUs, neither side's twice.
    sides = {"prefill": (1, 8), "decode": (4, 1)}
    for k, scale in enumerate(real, start=1):
        _deployment(pd / "c256" / f"real{k}", 256, scale, **sides)
    _deployment(pd / "c256" / "step_linear", 256, server=False, **sides)
    _point(single / "c256", 256, real, tp=8, step_linear=1.0)
    main(["--curves", str(tmp_path / "out"), str(pd), str(single)])
    table = _table(capsys.readouterr().out)
    for arm, gpus in (("pd", 12), ("tp8", 8)):
        value = table[arm, 256, "step_linear", "throughput per GPU (tok/s/GPU)"][0]
        mine, theirs = TOKENS_PER_S / gpus, fmean(TOKENS_PER_S / s / gpus for s in real)
        assert value.startswith(f"simulated {mine:.4g}; real mean {theirs:.4g},"), arm


def test_a_deployment_differs_from_a_single_node_run_only_by_its_gpus(tmp_path):
    got = curves.metrics(_deployment(tmp_path / "real1", 256, prefill=(8, 1)))
    assert got["throughput per GPU"] == pytest.approx(TOKENS_PER_S / 16, rel=1e-12)
    assert got == curves.metrics(_run(tmp_path / "tp16", 256, tp=16))


def test_a_pipelined_side_counts_every_stage_s_gpus(tmp_path):
    """MiniMax-M3.1's PP4 x TP1 prefill beside a TP4 decode runs on 4 + 4
    GPUs: its engine record states TP 1 and PP 4."""
    got = curves.metrics(
        _deployment(tmp_path / "real1", 256, prefill=(1, 1, 4), decode=(4, 1))
    )
    assert got["throughput per GPU"] == pytest.approx(TOKENS_PER_S / 8, rel=1e-12)


@pytest.mark.parametrize(
    "engine, gpus",
    [
        # -tp 1 -pcp 2 and -tp 2 -pcp 2: each context rank on GPUs of its own.
        ({"tensor_parallel_size": 1, "prefill_context_parallel_size": 2}, 2),
        ({"tensor_parallel_size": 2, "prefill_context_parallel_size": 2}, 4),
        ({"tensor_parallel_size": 2, "pipeline_parallel_size": 4}, 8),
        # -tp 8 --enable-dp-attention, whose engines run TP 1 at DP 8.
        ({"tensor_parallel_size": 1, "data_parallel_size": 8}, 8),
    ],
    ids=["tp1-pcp2", "tp2-pcp2", "tp2-pp4", "dpa8"],
)
def test_a_run_counts_a_gpu_for_every_rank_its_engine_record_states(
    tmp_path, engine, gpus
):
    run = _run(tmp_path / "real1", 256)
    stated = {"data_parallel_size": 1} | engine
    (run / curves.ENGINE_RECORD).write_text(json.dumps(stated))

    assert curves.gpus(run) == gpus
    got = curves.metrics(run)["throughput per GPU"]
    assert got == pytest.approx(TOKENS_PER_S / gpus, rel=1e-12)


def _sent() -> float:
    """When `RECORDS` sent its earliest record, the warmup's, on the Compass
    clock: aiperf's stamp less the epoch."""
    return (B - EPOCH_NS) / 1e9


def _counted(run, **series):
    """`run` with each engine's `hit_counters` series given, `[t, cached, full,
    loaded]` samples, in its first client run's summary; by default `HITS`
    around `RECORDS`' earliest send."""
    t = _sent()
    hits = series or {lp: [[t + dt, *v] for dt, *v in s] for lp, s in HITS.items()}
    (run / curves.SUMMARY).parent.mkdir()
    (run / curves.SUMMARY).write_text(json.dumps({"hit_counters": hits}))
    return run


#: Two engines' series, each sample's time from the earliest send. Across the
#: window they change by `SERVER_METRICS`' totals: 41900 cached, 60000 full and
#: 6000 loaded tokens. dp0's admissions before the send, and in a step ending
#: at it, are outside; dp1's sample in force at the send is 2 s old.
HITS = {
    "engine-dp0": [
        [-60.0, 0, 0, 0],
        [-0.5, 700, 7000, 0],
        [0.0, 900, 9000, 100],
        [0.25, 20900, 30000, 1100],
        [5.0, 30900, 49000, 2600],
    ],
    "engine-dp1": [[-60.0, 0, 0, 0], [-2.0, 4000, 6000, 0], [3.0, 15900, 26000, 3500]],
}


def test_a_simulated_run_s_rates_equal_aiperf_s_on_the_same_counter_values(tmp_path):
    real = curves.metrics(_run(tmp_path / "real1", 4))
    simulated = _counted(_run(tmp_path / "step_linear", 4, server=False))
    mine = curves.metrics(simulated, simulated=True)
    server = SERVER_METRICS["metrics"]
    full = curves._counter(server, "prefix_cache_full_tokens")
    assert full == 60000
    for name, stem in (
        ("GPU hit rate", "prefix_cache_cached_tokens"),
        ("CPU hit rate", "lmcache_loaded_tokens"),
    ):
        assert mine[name] == real[name] == curves._counter(server, stem) / full, name
    # A real run reads the export, not counters beside it.
    assert curves.metrics(_counted(_run(tmp_path / "real2", 4, server=False))) == (
        real | {"GPU hit rate": None, "CPU hit rate": None}
    )


def test_warmup_s_admissions_count_as_in_aiperf_s_real_export(tmp_path):
    run = _run(tmp_path / "step_linear", 4, server=False)
    t = _sent()
    _counted(
        run,
        engine=[
            [t - 30, 0, 0, 0],
            # Before the client's first send, the warmup's, and in a step
            # ending at it: outside.
            [t - 1, 1000, 2000, 0],
            [t, 3000, 4000, 0],
            # A warmup admission, before the first profiling send at t + 1.
            [t + 0.5, 5000, 7000, 500],
            [t + 9, 9000, 12000, 1500],
        ],
    )
    got = curves.metrics(run, simulated=True)
    assert got["GPU hit rate"] == 6000 / 8000 and got["CPU hit rate"] == 1500 / 8000


def test_a_simulated_run_without_its_counters_has_no_hit_rates(tmp_path):
    run = _run(tmp_path / "step_linear", 4)
    # The aiperf export beside it is not its source.
    assert curves.metrics(run, simulated=True)["GPU hit rate"] is None
    _counted(run, engine=[[_sent() + 1, 1, 2, 0]])
    got = curves.metrics(run, simulated=True)
    assert got["GPU hit rate"] is None and got["CPU hit rate"] is None


def test_a_point_s_hit_rates_are_judged_when_its_simulated_run_holds_its_counters(
    tmp_path, capsys
):
    arm = tmp_path / "tp4"
    _point(arm / "c4", 4, step_linear=1.01, step_grid=1.2)
    _counted(arm / "c4" / "step_linear")
    found = curves.points(arm)
    assert found[0]["step_linear"]["GPU hit rate"] == 41900 / 60000
    table = {(r[1], r[2]): r[3:] for r in curves.rows(found)}
    value = (
        "simulated 69.83%; real mean 69.83%, band 69.83% to 69.83%;"
        " off mean 0.00 points, limit 2 points"
    )
    assert table["step_linear", "GPU hit rate"] == (value, "pass: in band")
    assert table["step_linear", "CPU hit rate"][1] == "pass: in band"
    assert table["step_linear", "point"] == ("3 real runs", "pass")
    # The other backend's run holds no counters: refused, as before.
    assert table["step_grid", "GPU hit rate"][1] == "refused"
    main(["--curves", str(tmp_path / "out"), str(arm)])
    verdicts = _table(capsys.readouterr().out)
    assert verdicts["tp4", 4, "step_linear", "point"] == ("3 real runs", "pass")
