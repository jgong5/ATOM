# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass run --step-grid --coverage`: the check over a record and over a
population before the server starts, and its record in run.json.

Steps are ATOM's `Scheduler`'s, recorded as `test_step_grid_plan.record`
records them and laid out as `record` writes a record directory; a population
is published from one by `trace_steps.publish`. Bundles are planned and
measured from those steps and published as `test_step_grid_plan.loaded`
publishes them, and ATOM's arguments resolve that test's deployment.
"""

import json

import pytest
from test_artifact_store import AITER_ROOT, ATOM_ROOT
from test_drive_run import (
    IDENTITY,
    flags,
    plant,
    stub,
    unstarted,
)
from test_drive_runfile import build
from test_memory_readings import DOCUMENT
from test_run_step_grid import KEY, deployment
from test_step_grid_plan import (
    ENGINE,
    LADDER,
    MIXED,
    SHORT,
    loaded,
    located,
    measured,
    plan,
    record,
    refusing,
)

from compass.core.clock import RefusalTally
from compass.cost.artifacts import Key, Kind
from compass.cost.records import RUN_FILE, RUN_JSON, STEPS
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.drive import serve
from compass.tools.drive import trace_steps


def recorded(tmp_path, monkeypatch, lengths, **drive):
    """A record directory, as `record` lays one out, of prompts of `lengths`;
    `drive` goes to `record`."""
    directory = tmp_path / ("record-" + "-".join(map(str, lengths)))
    directory.mkdir()
    record(tmp_path, monkeypatch, *lengths, **drive).rename(directory / STEPS)
    (directory / RUN_JSON).write_text(json.dumps(IDENTITY))
    return directory


def bundle(tmp_path, monkeypatch, member, **config):
    """`member`'s token and loaded backend, with ATOM's arguments resolving the
    deployment it was published under, changed by `config`."""
    backend = loaded(tmp_path, member)
    bounds = {k: ENGINE[k] for k in ("max_num_seqs", "max_num_batched_tokens")}
    r = deployment(tmp_path, **{**bounds, **config}, capture_sizes=LADDER)
    monkeypatch.setattr(drive_run, "_config", lambda atom_args, arch=None: r.config)
    return Key.of(Kind.STEP_GRID_BUNDLE, **KEY).token(), backend


def test_steps_the_grid_cannot_answer_start_the_run_and_are_counted_by_name(
    tmp_path, monkeypatch
):
    directory = recorded(tmp_path, monkeypatch, MIXED)
    planned = plan(directory / STEPS)
    points = located(tmp_path, planned)
    member = measured(planned, points, drop=("decode", points["decode"][0]))
    token, backend = bundle(tmp_path, monkeypatch, member)
    (tmp_path / "authority").mkdir()
    summary = tmp_path / "authority" / compass_run.SUMMARY_FILE
    summary.write_text(json.dumps({"schedule": {"refusals": RefusalTally().record()}}))
    plant(tmp_path, monkeypatch, directory / STEPS, summary)

    drive_run.main(flags(tmp_path, "--step-grid", token, "--coverage", str(directory)))

    lines = [json.loads(x) for x in (directory / "steps/dp0.jsonl").open()]
    named = [(f"{directory} dp0 step {line['step']}", line) for line in lines]
    declined = refusing(backend, named)
    assert 0 < len(declined) < len(named)
    coverage = json.loads((tmp_path / "out" / RUN_JSON).read_text())["coverage"]
    assert [d["step"] for d in coverage["declined"]] == declined
    assert coverage["fallback"] == len(declined)
    assert coverage["covered"] == len(named) - len(declined)

    # The grid prices a split decode by its rung: lines that state no split pass.
    engine = directory / "steps/dp0.engine.json"
    stated = json.loads(engine.read_text()) | {"enable_tbo_decode": True}
    engine.write_text(json.dumps(stated))
    vars(drive_run._config([])).update(enable_tbo=True, enable_tbo_decode=True)
    monkeypatch.setattr(drive_run.step_grid, "load", lambda *args: (backend, None))
    run = {"store": str(tmp_path / "store"), "machine": DOCUMENT, "step_grid": token}
    again = drive_run.check([str(directory)], run, ["--model", str(tmp_path)])
    assert again["declined"] == coverage["declined"]


def test_a_bundle_measured_under_another_engine_config_refuses_before_any_server(
    tmp_path, monkeypatch
):
    directory = recorded(tmp_path, monkeypatch, MIXED)
    planned = plan(directory / STEPS)
    member = measured(planned, located(tmp_path, planned))
    token, _ = bundle(tmp_path, monkeypatch, member, kv_cache_dtype="fp8")
    monkeypatch.setattr(serve, "serve", unstarted)

    with pytest.raises(ValueError, match="kv_cache_dtype 'bf16' in the bundle"):
        drive_run.main(
            flags(tmp_path, "--step-grid", token, "--coverage", str(directory))
        )


def test_an_input_recorded_at_another_token_budget_refuses_naming_that_field(
    tmp_path, monkeypatch
):
    directory = recorded(tmp_path, monkeypatch, MIXED, budget=2048)
    # Planned for this run's 8192 tokens, the bundle covers the input's steps.
    target = {"max_num_batched_tokens": 8192, "max_model_len": 16384}
    planned = plan(directory / STEPS, engine=target)
    member = measured(planned, located(tmp_path, planned))
    token, _ = bundle(tmp_path, monkeypatch, member, max_num_batched_tokens=8192)
    monkeypatch.setattr(serve, "serve", unstarted)

    with pytest.raises(ValueError) as refused:
        drive_run.main(
            flags(tmp_path, "--step-grid", token, "--coverage", str(directory))
        )

    assert str(refused.value) == (
        f"--coverage: {directory} dp0 ran under another engine than ATOM's "
        "arguments resolve: max_num_batched_tokens 2048 there, 8192 here"
    )


def test_a_population_on_another_ladder_and_tp_width_refuses_naming_both(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        trace_steps, "roots_for", lambda modules: (ATOM_ROOT, AITER_ROOT)
    )
    served = recorded(tmp_path, monkeypatch, SHORT, ladder=[1, 2, 4])
    # A TP-2 rank's engine file, which this suite's runner does not write.
    engine = served / STEPS / "dp0.engine.json"
    stated = json.loads(engine.read_text())
    engine.write_text(json.dumps(stated | {"tensor_parallel_size": 2}))
    run = build(tmp_path, "--step-stub", stub(tmp_path))
    population = trace_steps.publish(served, run, "compass trace steps").token()
    # Planned from the population's steps, the bundle covers them.
    planned = plan(served / STEPS)
    member = measured(planned, located(tmp_path, planned))
    token, _ = bundle(tmp_path, monkeypatch, member)
    monkeypatch.setattr(serve, "serve", unstarted)

    with pytest.raises(ValueError, match="arguments resolve: ladder") as refused:
        drive_run.main(flags(tmp_path, "--step-grid", token, "--coverage", population))

    assert str(refused.value).endswith(
        f"ladder [1, 2, 4] there, {LADDER} here; tensor_parallel_size 2 there, 1 here"
    )


def test_run_and_trace_steps_refuse_a_decode_instance_with_one_message(tmp_path):
    kv = json.dumps({"kv_connector": "compass", "kv_role": "kv_consumer"})
    atom = ["--kv-transfer-config", kv]
    argv = flags(tmp_path, "--step-stub", stub(tmp_path), atom=atom)

    with pytest.raises(ValueError) as ran:
        drive_run.main(argv)
    with pytest.raises(ValueError) as traced:
        trace_steps.main(argv)
    assert str(traced.value) == str(ran.value)
    assert "makes this a decode instance" in str(ran.value)


def test_a_covered_run_starts_and_records_its_check_over_a_record_and_a_population(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        trace_steps, "roots_for", lambda modules: (ATOM_ROOT, AITER_ROOT)
    )
    directory = recorded(tmp_path, monkeypatch, MIXED)
    served = recorded(tmp_path, monkeypatch, SHORT)
    run = build(tmp_path, "--step-stub", stub(tmp_path))
    population = trace_steps.publish(served, run, "compass trace steps").token()
    planned = plan(directory / STEPS, served / STEPS)
    token, _ = bundle(
        tmp_path, monkeypatch, measured(planned, located(tmp_path, planned))
    )
    (tmp_path / "authority").mkdir()
    summary = tmp_path / "authority" / compass_run.SUMMARY_FILE
    summary.write_text(json.dumps({"schedule": {"refusals": RefusalTally().record()}}))
    plant(tmp_path, monkeypatch, directory / STEPS, summary)

    inputs = [str(directory), population]
    drive_run.main(flags(tmp_path, "--step-grid", token, "--coverage", *inputs))

    out = tmp_path / "out"
    written = json.loads((out / RUN_JSON).read_text())
    coverage = written["coverage"]
    assert coverage["inputs"] == inputs
    assert coverage["covered"] == coverage["steps"] == 13
    assert coverage["declined"] == [] and written["step_roofline"] is False
    handed = json.loads((out / RUN_FILE).read_text())
    provenance = handed["backend"] | {"memory_readings_assumed": []}
    assert written["provenance"] == provenance
    assert handed["step_grid"]["grid"] == KEY["grid"]


def beside_an_idle_rank(directory, idle):
    """Move `directory`'s record, served by DP rank 0, to rank ``1 - idle``,
    and write rank `idle` as a DP rank no request reached: at each served step,
    the dummy forward it runs to keep step with its group."""
    steps = directory / STEPS
    lines = [json.loads(x) for x in (steps / "dp0.jsonl").open()]
    engine = (steps / "dp0.engine.json").read_text()
    dummy = {"is_dummy_run": True, "batch": [], "named": []}
    for rank in (0, 1):
        own = {"dp_rank": rank, **(dummy if rank == idle else {})}
        written = "".join(json.dumps(line | own) + "\n" for line in lines)
        (steps / f"dp{rank}.jsonl").write_text(written)
        (steps / f"dp{rank}.engine.json").write_text(engine)


def test_coverage_counts_each_dp_rank_s_served_steps_by_name_and_no_dummy_run(
    tmp_path, monkeypatch
):
    # Two DP ranks in each input, one idle: the record's rank 1 and the
    # population's rank 0.
    monkeypatch.setattr(
        trace_steps, "roots_for", lambda modules: (ATOM_ROOT, AITER_ROOT)
    )
    directory = recorded(tmp_path, monkeypatch, MIXED)
    served = recorded(tmp_path, monkeypatch, SHORT)
    planned = plan(directory / STEPS, served / STEPS)
    points = located(tmp_path, planned)
    member = measured(planned, points, drop=("decode", points["decode"][0]))
    token, backend = bundle(tmp_path, monkeypatch, member)
    beside_an_idle_rank(directory, idle=1)
    beside_an_idle_rank(served, idle=0)
    run = build(tmp_path, "--step-stub", stub(tmp_path)) | {"data_parallel_size": 2}
    population = trace_steps.publish(served, run, "compass trace steps").token()
    (tmp_path / "authority").mkdir()
    summary = tmp_path / "authority" / compass_run.SUMMARY_FILE
    summary.write_text(json.dumps({"schedule": {"refusals": RefusalTally().record()}}))
    plant(tmp_path, monkeypatch, directory / STEPS, summary)

    inputs = [str(directory), population]
    drive_run.main(flags(tmp_path, "--step-grid", token, "--coverage", *inputs))

    named = [
        (f"{name} dp{rank} step {line['step']}", line)
        for name, record, rank in ((inputs[0], directory, 0), (population, served, 1))
        for line in map(json.loads, (record / STEPS / f"dp{rank}.jsonl").open())
    ]
    declined = refusing(backend, named)
    assert 0 < len(declined) < len(named)
    coverage = json.loads((tmp_path / "out" / RUN_JSON).read_text())["coverage"]
    assert coverage["steps"] == len(named)
    assert [d["step"] for d in coverage["declined"]] == declined
    assert coverage["covered"] == len(named) - len(declined)
