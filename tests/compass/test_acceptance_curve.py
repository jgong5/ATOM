# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An acceptance curve: the forced acceptance of a simulated run by each verify
row's context (`runner.acceptance_curve`), drawn by `DeferredTokenStream`,
read back off the steps it drew, put in the run file by `--acceptance-curve`
and named in the summary in the flag's place.

The served requests are `test_speculative_step`'s, through ATOM's own
scheduler, each step's batch also written as a record's step line.
"""

import itertools
import json
import queue
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from atom.model_engine.engine_stats import EngineStats
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceType
from atom.sampling_params import SamplingParams
from conftest import MockConfig
from test_drive_run import unstarted
from test_run_measured_acceptance import mtp, recorded, started
from test_run_speculative_summary import _stated

from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import serve
from compass.engines.atom.runner import acceptance_curve as ac
from compass.engines.atom.runner.step_output import DeferredTokenStream

REQUESTS, PROMPT, MAX_TOKENS = 16, 64, 200


def doc(bins, k=2, expand=None, **extra):
    curve = {"draft_tokens": k, "bins": bins} | ({"expand": expand} if expand else {})
    return {
        "format": ac.FORMAT,
        "name": "test",
        "method": "assumed",
        "assumed": "a test's curve",
        "sources": ["this test"],
        "axis": ac.AXIS,
        "curves": [curve],
    } | extra


def serve_curve(rates, curve=None, seed=0, steps_dir=None):
    """`REQUESTS` requests served to their end, each step's reply the
    stream's, drawn from `rates` or `curve`; the scheduler's histogram and
    the steps taken. With `steps_dir`, each batch is written there as a
    record's ``dp0.jsonl`` line: its rows' (request, tokens, context) and
    (tokens, context, decode)."""
    k = len(rates)
    spec = SimpleNamespace(num_speculative_tokens=k, use_dspark=lambda: False)
    scheduler = Scheduler(
        MockConfig(
            speculative_config=spec,
            max_num_seqs=REQUESTS,
            num_kvcache_blocks=4096,
            kv_cache_block_size=16,
            max_model_len=1024,
            max_num_batched_tokens=512,
        )
    )
    stream = DeferredTokenStream([7], rates=rates, seed=seed, curve=curve)
    Sequence.counter = itertools.count()
    params = SamplingParams(max_tokens=MAX_TOKENS, ignore_eos=True)
    seqs = [
        Sequence(list(range(5, 5 + PROMPT)), 16, sampling_params=params)
        for _ in range(REQUESTS)
    ]
    for s in seqs:
        scheduler.add(s)
    lines, out, steps = [], queue.Queue(), 0
    while scheduler.has_unfinished_requests():
        steps += 1
        assert steps < 10 * MAX_TOKENS, "the served requests do not finish"
        scheduled = scheduler.schedule()
        if scheduled is None or scheduled[0] is None:
            continue
        batch, rows = scheduled
        decode = [s.type == SequenceType.DECODE for s in rows.values()]
        triples = zip(batch.req_ids, batch.num_scheduled_tokens, batch.context_lens)
        lines.append(
            {
                "is_dummy_run": False,
                "batch": [[int(r), int(n), int(c)] for r, n, c in triples],
                "rows": [
                    [int(n), int(c), d]
                    for n, c, d in zip(
                        batch.num_scheduled_tokens, batch.context_lens, decode
                    )
                ],
            }
        )
        reply = stream.step(batch)
        scheduler.postprocess(
            list(rows.values()),
            ScheduledBatchOutput(**reply),
            stream_output_queue=out,
            batch=batch,
        )
    assert [s.num_completion_tokens for s in seqs] == [MAX_TOKENS] * REQUESTS
    if steps_dir is not None:
        steps_dir.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(line) + "\n" for line in lines)
        (steps_dir / "dp0.jsonl").write_text(text)
    return dict(scheduler.engine_stats.distribution), steps


# --- the file ---------------------------------------------------------------


@pytest.mark.parametrize(
    "change, refusal",
    [
        ({"format": "x"}, "its format is not"),
        ({"method": "guessed"}, "its method is 'guessed'"),
        ({"assumed": ""}, "and it states no assumed"),
        ({"sources": []}, "it names no sources"),
        ({"axis": "turn"}, "its axis is 'turn'"),
        ({"curves": []}, "it holds no curve"),
    ],
)
def test_a_curve_file_is_refused_by_what_it_gets_wrong(change, refusal):
    with pytest.raises(ValueError, match=refusal):
        ac.checked(doc([{"below": None, "rates": [0.5, 0.2]}]) | change)


@pytest.mark.parametrize(
    "bins, expand, refusal",
    [
        ([{"below": 10, "rates": [0.5, 0.2]}], None, "the last null"),
        (
            [
                {"below": 20, "rates": [1, 1]},
                {"below": 10, "rates": [1, 1]},
                {"below": None, "rates": [1, 1]},
            ],
            None,
            "not rising",
        ),
        ([{"below": None, "rates": [0.2, 0.5]}], None, "rise"),
        ([{"below": None, "rates": [0.5]}], None, "are not 2 values"),
        ([{"below": None, "length": 2.0}], None, "the curve no expand"),
        ([{"below": None, "length": 3.5}], "geometric", r"outside \[1, 3\]"),
        ([{"below": None, "length": 2.0, "rates": [1, 0]}], "geometric", "one:"),
    ],
)
def test_a_curve_s_bins_are_refused_by_what_they_get_wrong(bins, expand, refusal):
    with pytest.raises(ValueError, match=refusal):
        ac.checked(doc(bins, expand=expand))


def test_a_length_spreads_geometrically_to_its_mean():
    rates = ac.geometric(3.51, 5)
    print("geometric 3.51 at k=5:", [round(r, 4) for r in rates])
    assert 1 + sum(rates) == pytest.approx(3.51, abs=1e-9)
    p = rates[0]
    assert rates == pytest.approx([p ** (i + 1) for i in range(5)])
    assert ac.geometric(1.0, 4) == pytest.approx([0.0] * 4, abs=1e-9)
    assert ac.geometric(5.0, 4) == pytest.approx([1.0] * 4, abs=1e-9)


def test_a_context_takes_the_bin_it_lies_below_the_end_of():
    curve = ac.resolved(
        doc(
            [
                {"below": 100, "rates": [1.0, 1.0]},
                {"below": 200, "rates": [0.5, 0.25]},
                {"below": None, "length": 1.0},
            ],
            expand="geometric",
        ),
        2,
    )
    got = curve.rates_at([0, 99, 100, 199, 200, 10**7])
    want = [[1, 1], [1, 1], [0.5, 0.25], [0.5, 0.25], [0, 0], [0, 0]]
    np.testing.assert_allclose(got, want, atol=1e-9)
    assert curve.lengths() == pytest.approx([3.0, 1.75, 1.0], abs=1e-9)


def test_a_width_the_file_does_not_hold_is_refused_naming_those_it_does():
    with pytest.raises(ValueError, match=r"holds draft widths \[2\], and ATOM's"):
        ac.resolved(doc([{"below": None, "rates": [0.5, 0.2]}]), 3)


def test_a_file_s_digest_is_its_mapping_s_whatever_its_layout(tmp_path):
    body = doc([{"below": None, "rates": [0.5, 0.2]}])
    (tmp_path / "a.json").write_text(json.dumps(body))
    (tmp_path / "b.json").write_text(json.dumps(body, indent=3, sort_keys=True))
    a, b = ac.load(tmp_path / "a.json"), ac.load(tmp_path / "b.json")
    assert a["digest"] == b["digest"] == ac.digest(body)


# --- the draws --------------------------------------------------------------


def test_one_open_bin_draws_exactly_what_the_flag_s_rates_draw():
    """A curve holding the flag's rates in one bin takes the same draws, so a
    run with no curve draws what it drew before."""
    rates = [0.8, 0.5]
    curve = ac.resolved(doc([{"below": None, "rates": rates}]), 2)
    assert serve_curve(rates, curve, seed=5) == serve_curve(rates, seed=5)


def test_each_row_draws_from_its_context_s_bin_and_the_steps_read_it_back(tmp_path):
    """Rows below 150 tokens of context accept no draft, rows above accept
    both; the histogram ATOM's scheduler counts holds those two alone, and
    the drafts read back off the steps fall in the bins they were drawn in."""
    curve = ac.resolved(
        doc(
            [{"below": 150, "rates": [0.0, 0.0]}, {"below": None, "rates": [1.0, 1.0]}]
        ),
        2,
    )
    distribution, _ = serve_curve([0.5, 0.5], curve, steps_dir=tmp_path / "steps")
    print("distribution:", distribution)
    assert {a for a, n in distribution.items() if n} == {0, 2}

    fit = ac.fitted([tmp_path / "steps"], 2, [150])
    print("fitted:", fit)
    assert fit["bins"][0]["rates"] == [0.0, 0.0]
    assert fit["bins"][1]["rates"] == [1.0, 1.0]
    assert fit["left_out"] == {"preempted": 0}
    # A request's record holds one verify row more than the histogram counts,
    # scheduled before its end was read; its last two rows have no growth after.
    assert fit["pooled"]["rows"] == sum(distribution.values()) - REQUESTS


def test_rates_read_back_off_the_steps_match_the_rates_drawn(tmp_path):
    rates = [0.7, 0.4]
    distribution, _ = serve_curve(rates, steps_dir=tmp_path / "steps")
    fit = ac.fitted([tmp_path / "steps"], 2, [])
    n = fit["pooled"]["rows"]
    print("fitted:", fit["pooled"], "drawn:", distribution)
    for got, rate in zip(fit["pooled"]["rates"], rates):
        assert abs(got - rate) < 4 * (rate * (1 - rate) / n) ** 0.5


def test_a_measured_curve_written_from_steps_reads_back_as_a_curve(tmp_path):
    serve_curve([0.7, 0.4], steps_dir=tmp_path / "steps")
    out = tmp_path / "measured.json"
    ac.main([str(tmp_path / "steps"), "--draft-tokens", "2", "--bins", "100,10000",
             "--out", str(out)])  # fmt: skip
    written = ac.load(out)
    assert written["method"] == "measured"
    # The bin past 10000 held no row: the last bin holding rows takes its place.
    assert [b["below"] for b in written["curves"][0]["bins"]] == [100, None]


# --- the run file and the summary ------------------------------------------


def curve_file(tmp_path, k=1, rates=(0.6,)):
    path = tmp_path / "curve.json"
    path.write_text(json.dumps(doc([{"below": None, "rates": list(rates)}], k=k)))
    return str(path)


def test_the_run_file_holds_the_curve_and_the_summary_names_it_as_the_input(
    monkeypatch, tmp_path
):
    path = curve_file(tmp_path)
    atom_args, run = started(
        monkeypatch,
        tmp_path,
        "--acceptance-curve",
        path,
        atom=[*mtp(1), "--spec-decode-acceptance-length", "1.5"],
    )
    held = run[compass_run.ACCEPTANCE_CURVE]
    assert held["digest"] == ac.load(path)["digest"]
    assert "--spec-decode-acceptance-length" in atom_args  # ATOM's run stays forced

    spec = _stated(monkeypatch, 1, synthetic_acceptance_length=1.5)
    simulated = SimpleNamespace(
        config=SimpleNamespace(speculative_config=spec),
        engine_stats=EngineStats(use_spec=True, mtp_k=1),
    )
    said = compass_run._acceptance(simulated, run)["input"]
    print("input:", said)
    assert said["flag"] == "--acceptance-curve" and said["method"] == "assumed"
    assert said["digest"] == held["digest"]
    assert said["curves"] == {"1": [[None, pytest.approx(1.6)]]}
    assert said["replaces"] == {
        "flag": "--spec-decode-acceptance-length",
        "value": 1.5,
        "method": "declared",
    }


def test_a_run_with_no_curve_names_its_flag_as_before(monkeypatch, tmp_path):
    spec = _stated(monkeypatch, 1, synthetic_acceptance_length=1.5)
    simulated = SimpleNamespace(
        config=SimpleNamespace(speculative_config=spec),
        engine_stats=EngineStats(use_spec=True, mtp_k=1),
    )
    said = compass_run._acceptance(simulated, {})["input"]
    assert said == {
        "flag": "--spec-decode-acceptance-length",
        "value": 1.5,
        "method": "declared",
    }
    assert ac.for_run({}, 1) is None and ac.for_run(None, 1) is None


@pytest.mark.parametrize(
    "atom, refusal",
    [
        (mtp(1), "they state none; pass"),
        (
            [*mtp(2), "--spec-decode-acceptance-length", "2"],
            r"holds draft widths \[1\]",
        ),
    ],
)
def test_a_curve_the_atom_arguments_cannot_take_refuses_before_a_server(
    monkeypatch, tmp_path, atom, refusal
):
    monkeypatch.setattr(serve, "serve", unstarted)
    with pytest.raises(ValueError, match=refusal):
        started(monkeypatch, tmp_path, "--acceptance-curve", curve_file(tmp_path),
                atom=atom)  # fmt: skip


def test_a_curve_beside_an_acceptance_record_refuses(monkeypatch, tmp_path):
    record, *_ = recorded(monkeypatch, tmp_path, [0.7])
    monkeypatch.setattr(serve, "serve", unstarted)
    with pytest.raises(ValueError, match="--acceptance-curve and --acceptance-record"):
        started(
            monkeypatch,
            tmp_path,
            "--acceptance-curve",
            curve_file(tmp_path),
            "--acceptance-record",
            str(record),
            atom=mtp(1),
        )


def test_the_bundled_flags_carry_the_curve_file():
    from compass.engines.atom.drive import bundle

    assert compass_run.ACCEPTANCE_CURVE in bundle.FILES


def test_the_resolved_rates_are_a_matrix_of_bins_by_positions():
    curve = ac.resolved(
        doc([{"below": 8, "rates": [0.9, 0.6]}, {"below": None, "length": 2.0}],
            expand="min_variance"),
        2,
    )  # fmt: skip
    assert isinstance(curve.rates, np.ndarray) and curve.rates.shape == (2, 2)
    assert curve.rates[1].tolist() == pytest.approx([1.0, 0.0])


# --- the committed curves -----------------------------------------------------

COMMITTED = sorted(
    (Path(__file__).resolve().parents[2] / "scripts/compass/acceptance").glob("*.json")
)


@pytest.mark.parametrize("path", COMMITTED, ids=lambda p: p.stem)
def test_each_committed_curve_is_assumed_sourced_and_resolves_at_its_widths(path):
    held = ac.load(path)
    assert held["method"] == "assumed" and held["sources"] and held["assumed"]
    for curve in held["curves"]:
        lengths = ac.resolved(held, curve["draft_tokens"]).lengths()
        print(path.stem, curve["draft_tokens"], [round(n, 3) for n in lengths])
        assert all(1.0 <= n <= curve["draft_tokens"] + 1 for n in lengths)


def test_the_committed_curves_are_there():
    assert len(COMMITTED) == 5
