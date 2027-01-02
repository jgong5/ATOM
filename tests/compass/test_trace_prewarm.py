# SPDX-License-Identifier: MIT
"""`compass trace prewarm`: an ended run's step shapes that the store holds no
graph at, each traced once as a run's lookup traces it, the rest held."""

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import ClassVar

import pytest
from test_artifact_store import AITER_ROOT, ATOM_ROOT, clean_checkout  # noqa: F401
from test_drive_run import IDENTITY
from test_memory_readings import DOCUMENT
from test_run_step_grid import deployment
from test_step_grid_plan import ENGINE

from compass.cost import artifacts
from compass.cost.artifacts import ArtifactStore
from compass.cost.records import RUN_FILE, RUN_JSON, STEPS
from compass.cost.spec import MachineSpec
from compass.engines.atom import run as compass_run
from compass.engines.atom.capture import forward
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.drive.on_arch import declare
from compass.engines.atom.run import prewarm
from compass.engines.atom.run.step_grid import keyed_env
from compass.pricing.op import capture
from compass.pricing.op.capture import population_shapes

ARCH = MachineSpec.from_mapping(DOCUMENT).value("device.arch")
#: A run's steps, each its rows ``(query, context, decode)`` and its rung.
STEPS_RUN = [
    ([(48, 48, False)], None),
    ([(1, 49, True), (32, 32, False)], None),
    ([(1, 50, True), (1, 33, True)], 2),
    ([(1, 51, True), (1, 34, True)], 2),
    ([(48, 48, False)], None),
]


def _run_dir(path, store, env=None):
    """An ended op-graph run's directory: its run file, its run.json and one
    rank's step records, with the engine file stating `env`, this process's
    performance environment by default."""
    (path / STEPS).mkdir(parents=True)
    (path / RUN_JSON).write_text(json.dumps(IDENTITY))
    run = {"store": str(store), "machine": DOCUMENT}
    run[compass_run.ATOM_ARGS] = ["--model", str(path), "--max-num-seqs", "8"]
    (path / RUN_FILE).write_text(json.dumps(run))
    lines = [
        {
            "step": n,
            "dp_rank": 0,
            "is_dummy_run": False,
            "rows": [list(r) for r in rows],
        }
        | {"rung": rung, "produces_output": True}
        for n, (rows, rung) in enumerate(STEPS_RUN)
    ]
    record = path / STEPS / "dp0.jsonl"
    record.write_text("".join(json.dumps(line) + "\n" for line in lines))
    engine = ENGINE | {"env": keyed_env() if env is None else env}
    record.with_suffix(".engine.json").write_text(json.dumps(engine))
    return path


def _hold(store, config, shape, draft=False):
    """Put an entry in `store` at the key a run's lookup reads for `shape`,
    under its target's or, with `draft`, its drafter's structure."""
    at = forward.structure(
        config, shape.phase, True, ARCH, True, draft, None, shape.micro_batch
    )
    key = capture.graph_key(at, str(shape), compass_run.traced_source())
    ArtifactStore(str(store)).directory_for(key).mkdir(parents=True)


@pytest.fixture
def stood_in(tmp_path, monkeypatch):
    """The server's config and the run's lazy trace stood in, each trace
    recorded; the store and its lookup are the real ones."""
    config = deployment(tmp_path, max_num_seqs=8, max_num_batched_tokens=64).config
    config.hf_config.architectures = ["Qwen3ForCausalLM"]  # which a key names
    monkeypatch.setattr(drive_run, "_config", lambda atom_args, arch=None: config)
    traced = []
    monkeypatch.setattr(
        compass_run, "_trace", lambda *job, **kw: traced.append((*job, kw))
    )
    monkeypatch.setattr(prewarm, "ProcessPoolExecutor", _Here)
    return config, traced


class _Here:
    """A process pool that runs its calls here, recording how its processes
    would start."""

    started: ClassVar[list] = []

    def __init__(self, workers, mp_context, initializer, initargs):
        _Here.started.append(
            (workers, mp_context.get_start_method(), initializer, initargs)
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, call, items):
        return map(call, items)


def test_a_prewarm_traces_each_shape_the_store_lacks_once_and_holds_the_rest(
    tmp_path, stood_in, capsys
):
    config, traced = stood_in
    store = tmp_path / "store"
    run = _run_dir(tmp_path / "run", store)
    shapes = list(dict.fromkeys(population_shapes([str(run)])))
    # the first held under its target's key, the second under its drafter's
    _hold(store, config, shapes[0])
    _hold(store, config, shapes[1], draft=True)

    prewarm.main([str(run)])

    args = ["--model", str(run), "--max-num-seqs", "8"]
    assert traced == [
        (str(store), args, ARCH, s, {"command": prewarm.COMMAND.format(s)})
        for s in shapes[2:]
    ]
    out = capsys.readouterr().out
    assert f"{len(shapes)} shapes, 2 held, {len(shapes) - 2} to trace" in out
    assert f"traced {len(shapes) - 2} in" in out
    # one spawned process, which declares the run's device before aiter loads
    assert _Here.started[-1] == (1, "spawn", declare, (ARCH,))


def test_a_prewarm_fills_the_store_it_is_named_and_asks_that_one(tmp_path, stood_in):
    config, traced = stood_in
    run = _run_dir(tmp_path / "run", tmp_path / "store")
    shapes = list(dict.fromkeys(population_shapes([str(run)])))
    _hold(tmp_path / "store", config, shapes[0])  # held in the run's own store

    prewarm.main([str(run), "--store", str(tmp_path / "cold")])

    assert [job[3] for job in traced] == shapes
    assert {job[0] for job in traced} == {str(tmp_path / "cold")}


@pytest.mark.parametrize("splits", [True, False])
def test_a_prewarm_splits_a_decode_only_where_its_run_does(splits, tmp_path, stood_in):
    config, traced = stood_in
    config.enable_tbo, config.enable_tbo_decode = True, splits
    run = _run_dir(tmp_path / "run", tmp_path / "store")
    line = {"step": 0, "dp_rank": 0, "is_dummy_run": False, "rung": None}
    line |= {"rows": [[1, 9, True]] * 4, "tbo_tokens": [[2], [2]]}
    (run / STEPS / "dp0.jsonl").write_text(json.dumps(line))

    prewarm.main([str(run)])

    asked = [(str(job[3]), job[3].micro_batch) for job in traced]
    whole = "decode B=4", False  # a split one's LM head runs there
    assert asked == ([whole, ("decode B=2", True)] if splits else [whole])


def test_a_prewarm_refuses_runs_that_name_two_stores(tmp_path, stood_in):
    one = _run_dir(tmp_path / "one", tmp_path / "store")
    two = _run_dir(tmp_path / "two", tmp_path / "other")

    with pytest.raises(ValueError, match="more than one store"):
        prewarm.main([str(one), str(two)])


def test_a_prewarm_refuses_a_run_traced_under_another_performance_environment(
    tmp_path, stood_in
):
    _, traced = stood_in
    env = keyed_env() | {"AITER_LOG_LEVEL": "NOT THIS PROCESS'S"}
    run = _run_dir(tmp_path / "run", tmp_path / "store", env)

    with pytest.raises(ValueError, match="AITER_LOG_LEVEL"):
        prewarm.main([str(run)])
    assert traced == []


def test_a_prewarm_refuses_a_tree_whose_traces_would_publish_nothing(
    tmp_path, stood_in, monkeypatch
):
    _, traced = stood_in
    run = _run_dir(tmp_path / "run", tmp_path / "store")
    dirty = (replace(ATOM_ROOT, dirty=3), AITER_ROOT)
    monkeypatch.setattr(artifacts, "roots_for", lambda modules: dirty)

    with pytest.raises(ValueError, match="uncommitted files"):
        prewarm.main([str(run)])
    assert traced == []


def test_a_prewarm_refuses_a_dp_run_with_no_drafter(tmp_path, monkeypatch, stood_in):
    _, traced = stood_in
    dp = SimpleNamespace(
        data_parallel_size=2, data_parallel_rank=0, pipeline_parallel_rank=0
    )
    (tmp_path / "dp").mkdir()
    config = deployment(tmp_path / "dp", parallel_config=dp).config
    monkeypatch.setattr(drive_run, "_config", lambda atom_args, arch=None: config)
    run = _run_dir(tmp_path / "run", tmp_path / "store")

    with pytest.raises(ValueError, match="--symbolic"):
        prewarm.main([str(run)])
    assert traced == []
