# SPDX-License-Identifier: MIT
"""An idle DP group's dummy step, priced from the step linear law's ``idle_group_s``.

`compass fit steps` on a DP record states `cost.IDLE_GROUP`: per rank, the
median of its forward's entry to exit over the steps every rank ran as a dummy
between the record's first sample and its last, then the mean of those medians
over every rank, rounded to 0.1 ms; a DP record holding no such step names it
unfitted, and a one-rank record states nothing. A run at DP-attention width 2
or more refuses a law holding neither that term nor a decode vector at the rung
such a dummy runs at, the capture ladder's smallest or, on an eager runner or a
P/D producer keeping a drafter whose capture records no query length 1,
`eager`, and `compass run --check` names it stale, made by the command that
fitted it.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_backend_step_linear import TRIANGLE, law
from test_drive_runfile import build, install
from test_drive_runfile_measured import published
from test_fit_steps import (  # noqa: F401  its autouse source roots
    clients,
    fit,
    law_key,
    member,
    planted_roots,
    record,
)
from test_idle_wake_terms import DUMMY, _dp2
from test_run_lacking import checked, lacked, served
from test_run_step_grid import NEW_KINDS, deployment
from test_runner_producer_graphs import DSPARK

from atom.compass import run as compass_run
from atom.compass.artifacts import Kind
from atom.compass.backends import BatchView, Method, RequestShape
from atom.compass.backends.cost import IDLE_DP_GROUP, IDLE_GROUP
from atom.compass.backends.json_file import read_json
from atom.compass.backends.step_linear import EAGER
from atom.compass.run.step_grid import keyed

#: The steps past `DUMMY` that every rank of `_dp2`'s record also runs as a dummy.
MORE = (DUMMY + 1, DUMMY + 2)
#: The refusal of a law with neither the term nor a vector at the rung, 1 or
#: `EAGER`, where an idle group's dummy runs.
NO_TERM = "holds no decode vector at rung {}, where an idle DP group's dummy step runs"


def _group(tmp_path):
    """`test_idle_wake_terms`'s DP pair record, each rank's lines stating the
    group's MoE gather rows, which a data-parallel law prices prefill from:
    both ranks' tokens, and a few more on some steps."""
    a, _, ranks = _dp2(tmp_path)
    for r, (lines, _) in enumerate(ranks):
        for x in lines:
            x["moe_rows"] = 2 * sum(q for q, _, _ in x["rows"]) + 16 * (x["step"] % 7)
        path = a / f"steps/dp{r}.jsonl"
        path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return a, ranks


def _fitted(tmp_path, *records):
    """`compass fit steps` on `records`: its law and report."""
    fit(tmp_path, "fit steps", "--backend", "step-linear", *records, *clients(*records))
    run = json.loads((records[0] / "run.json").read_text())
    key = law_key(tmp_path / "store", engine=run["host_key"]["engine"])
    return (member(tmp_path / "store", key, stem) for stem in ("params", "report"))


def test_fit_steps_states_the_mean_of_each_rank_s_median_idle_dummy(tmp_path):
    a, ranks = _group(tmp_path)
    walls = []
    for r, (lines, _) in enumerate(ranks):
        # Each rank's dummies at `MORE` end sooner, by a third and by half,
        # than the forward they replace; rank 1's a tenth sooner throughout.
        for n, part in zip((DUMMY, *MORE), (1.0, 2 / 3, 1 / 2)):
            line = lines[n] | {"is_dummy_run": True, "batch": [], "named": []}
            wall = (line["t_exit_ns"] - line["t_enter_ns"]) * part * (1 - r / 10)
            lines[n] = line | {"t_exit_ns": line["t_enter_ns"] + round(wall)}
        path = a / f"steps/dp{r}.jsonl"
        path.write_text("".join(json.dumps(x) + "\n" for x in lines))
        got = sorted(
            lines[n]["t_exit_ns"] - lines[n]["t_enter_ns"] for n in (DUMMY, *MORE)
        )
        walls.append(got[1] * 1e-9)

    fitted, report = _fitted(tmp_path, a)

    # Step 0, every rank's dummy too, is before the first sample.
    mean = sum(walls) / 2
    assert fitted[IDLE_GROUP] == round(mean, 4) > 0
    assert IDLE_GROUP not in fitted["unfitted"]
    said = report[IDLE_GROUP]
    assert said["mean_s"] == pytest.approx(mean)
    ((held,),) = [said["records"]]
    assert held["record"] == str(a) and held["window"][0] > 0
    assert held["ranks"] == [{"steps": 3, "median_s": pytest.approx(w)} for w in walls]


def test_a_dp_record_with_no_idle_dummy_names_the_term_unfitted(tmp_path):
    a, ranks = _group(tmp_path)
    (lines, _), _ = ranks
    lines[DUMMY]["is_dummy_run"] = False  # rank 0 runs a forward beside rank 1's dummy
    (a / "steps/dp0.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))

    fitted, _ = _fitted(tmp_path, a)

    assert IDLE_GROUP not in fitted
    assert fitted["unfitted"][IDLE_GROUP].startswith("no step in the records' windows")


def test_a_one_rank_record_states_no_term_and_names_none(tmp_path):
    fitted, report = _fitted(tmp_path, record(tmp_path / "a", 19))

    assert IDLE_GROUP not in fitted and IDLE_GROUP not in fitted["unfitted"]
    assert IDLE_GROUP not in report


#: A prefill-decode producer's KV transport, as a prefill side's config holds it.
PRODUCER = {"kv_role": "kv_producer", "kv_connector": "compass"}


def _dpa2(tmp_path, **config):
    """`test_run_step_grid`'s deployment at DP-attention width 2, capturing
    rungs 1 and 2, with `config`."""
    group = SimpleNamespace(
        data_parallel_size=2, data_parallel_rank=0, pipeline_parallel_rank=0
    )
    return deployment(
        tmp_path,
        enable_dp_attention=True,
        parallel_config=group,
        capture_sizes=[1, 2],
        **config,
    )


def _published(tmp_path, r, held, rung="1"):
    """A step linear law fitted under `r`'s engine config, holding `held`: the
    idle term, a decode vector at `rung` (``"rung"``), where an idle group's
    dummy runs, or neither (None)."""
    params = law(**{"1": TRIANGLE})
    if held != "rung":
        del params["decode"][rung]
    if held == "term":
        params[IDLE_GROUP] = 0.0538
    engine = json.dumps(keyed(r.config), sort_keys=True)
    key = {**NEW_KINDS[Kind.STEP_LINEAR_LAW], "engine_config": engine}
    return published(tmp_path, r, Kind.STEP_LINEAR_LAW, key, params)


def _idle(rung="1"):
    """An idle group's dummy forward on rank 0 of 2, at `rung`."""
    return BatchView(
        (RequestShape(1, 1, True),),
        graph_rows=None if rung == EAGER else int(rung),
        dp_dummy=True,
        group_dummies=2,
        dp_rank=0,
        moe_routed_rows=2,
        moe_tokens=0,
        group_max_tokens=1,
    )


#: The rung an idle group's dummy runs at, on `_dpa2`'s ladder and eagerly.
RUNGS = pytest.mark.parametrize("rung", ["1", EAGER])


@RUNGS
def test_the_runner_refuses_a_law_with_neither_term_nor_its_dummy_s_rung_vector(
    tmp_path, monkeypatch, rung
):
    r = _dpa2(tmp_path, enforce_eager=rung == EAGER)
    entry = _published(tmp_path, r, None, rung)
    run = build(tmp_path, "--step-linear", entry.key.token())

    with pytest.raises(ValueError, match=NO_TERM.format(rung)) as refused:
        install(tmp_path, monkeypatch, run, r)
    assert str(refused.value).endswith(
        "refit it on its own records with compass fit steps"
    )


@RUNGS
@pytest.mark.parametrize("held", ["term", "rung"])
def test_the_runner_takes_a_law_with_either_and_prices_the_idle_dummy_by_it(
    tmp_path, monkeypatch, held, rung
):
    r = _dpa2(tmp_path, enforce_eager=rung == EAGER)
    entry = _published(tmp_path, r, held, rung)
    run = build(tmp_path, "--step-linear", entry.key.token())

    install(tmp_path, monkeypatch, run, r)

    cost = r.compass_backend.price(_idle(rung))
    if held == "term":
        assert cost.seconds == 0.0538 and cost.treatments == (IDLE_DP_GROUP,)
        assert [t.provenance.method for t in cost.terms] == [Method.ESTIMATED]
    else:
        assert IDLE_DP_GROUP not in cost.treatments and cost.seconds > 0


@RUNGS
def test_check_names_a_producer_s_law_with_neither_stale_with_the_command_that_fitted_it(
    tmp_path, monkeypatch, capsys, rung
):
    r = _dpa2(tmp_path, kv_transfer_config=PRODUCER, enforce_eager=rung == EAGER)
    served(monkeypatch, r.config)
    entry = _published(tmp_path, r, None, rung)

    assert checked(tmp_path, "--step-linear", entry.key.token()) == 1

    out = capsys.readouterr().out
    assert lacked(out) == ["step linear law: stale"]
    assert NO_TERM.format(rung) in out
    assert f"  made by: {entry.provenance.produced_by}\n" in out


@RUNGS
@pytest.mark.parametrize("held", ["term", "rung"])
def test_check_holds_a_producer_s_law_with_either(
    tmp_path, monkeypatch, capsys, held, rung
):
    r = _dpa2(tmp_path, kv_transfer_config=PRODUCER, enforce_eager=rung == EAGER)
    served(monkeypatch, r.config)
    entry = _published(tmp_path, r, held, rung)

    assert checked(tmp_path, "--step-linear", entry.key.token()) == 0
    assert NO_TERM.format(rung) not in capsys.readouterr().out


def _drafting(tmp_path, q_buckets=""):
    """`_dpa2` as a P/D producer keeping its DSpark drafter, whose confidence
    schedule captures `q_buckets`, if any, with the output processor ATOM
    gives it."""
    schedule = SimpleNamespace(
        confidence_schedule=bool(q_buckets), ragged=False, q_buckets=q_buckets
    )
    r = _dpa2(
        tmp_path,
        kv_transfer_config=PRODUCER,
        speculative_config=DSPARK,
        dspark=schedule,
    )
    r.tokenID_processor = SimpleNamespace(is_pd_producer=True, is_deferred_out=True)
    return r


def test_the_runner_refuses_a_producer_keeping_its_drafter_a_law_without_eager(
    tmp_path, monkeypatch
):
    """Its dummy, q=1, finds no graph its capture records and runs eagerly, so
    the law's vectors at rungs 1 and 2 do not price it."""
    r = _drafting(tmp_path)
    entry = _published(tmp_path, r, None, EAGER)
    run = build(tmp_path, "--step-linear", entry.key.token())
    assert sorted(run[compass_run.STEP_LINEAR]["decode"]) == ["1", "2"]

    with pytest.raises(ValueError, match=NO_TERM.format(EAGER)):
        install(tmp_path, monkeypatch, run, r)


def test_check_names_such_a_producer_s_law_stale_at_eager(
    tmp_path, monkeypatch, capsys
):
    r = _drafting(tmp_path)
    served(monkeypatch, r.config)
    entry = _published(tmp_path, r, None, EAGER)

    assert checked(tmp_path, "--step-linear", entry.key.token()) == 1

    out = capsys.readouterr().out
    assert lacked(out) == ["step linear law: stale"]
    assert NO_TERM.format(EAGER) in out


#: Such a producer's laws pricing its dummy: with the term or an `eager`
#: vector; or, where its capture records query length 1, by the vector at rung
#: 1, where its dummy then replays.
PRICED = pytest.mark.parametrize(
    "q_buckets, held", [("", "term"), ("", "rung"), ("1,3", None)]
)


@PRICED
def test_the_runner_takes_such_a_producer_s_law_pricing_its_dummy(
    tmp_path, monkeypatch, q_buckets, held
):
    r = _drafting(tmp_path, q_buckets)
    entry = _published(tmp_path, r, held, EAGER)
    run = build(tmp_path, "--step-linear", entry.key.token())

    install(tmp_path, monkeypatch, run, r)


@PRICED
def test_check_holds_such_a_producer_s_law_pricing_its_dummy(
    tmp_path, monkeypatch, capsys, q_buckets, held
):
    r = _drafting(tmp_path, q_buckets)
    entry = _published(tmp_path, r, held, EAGER)
    served(monkeypatch, r.config)

    assert checked(tmp_path, "--step-linear", entry.key.token()) == 0
    assert "holds no decode vector" not in capsys.readouterr().out


LAWS = sorted(
    (Path(__file__).resolve().parents[2] / "scripts/compass/laws").glob("*.json.xz")
)


def _engine(engine: dict):
    """A config at the law file's engine config `engine`, its whole ladder
    schedulable."""
    ladder = engine.get("ladder", [])
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=engine.get("data_parallel_size", 1)
        ),
        enable_dp_attention=engine.get("enable_dp_attention", False),
        enforce_eager=not ladder,
        capture_sizes=ladder,
        max_num_seqs=max(ladder, default=1),
        max_num_batched_tokens=2**30,
        speculative_config=None,
    )


def test_no_checked_in_law_is_held_stale():
    held = 0
    for path in LAWS:
        spec = read_json(path)
        if "engine_config" not in spec:
            continue  # host laws only
        config = _engine(spec["engine_config"])
        compass_run.idle_group_s(spec, config)
        held += (
            config.enable_dp_attention and config.parallel_config.data_parallel_size > 1
        )
    assert held, "no checked-in law runs at DP-attention width 2 or more"
