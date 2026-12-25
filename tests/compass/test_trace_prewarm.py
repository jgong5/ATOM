# SPDX-License-Identifier: MIT
"""`compass trace prewarm`: an ended run's step shapes that the store holds no
graph at, each traced once as a run's lookup traces it, the rest held."""

import json
from typing import ClassVar

import pytest
from test_drive_run import IDENTITY
from test_memory_readings import DOCUMENT
from test_run_step_grid import deployment
from test_step_grid_plan import ENGINE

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


@pytest.fixture
def stood_in(tmp_path, monkeypatch):
    """The server's config, the store's lookup and the run's lazy trace stood
    in: the store holds the graph of the run's first shape; each trace and
    each lookup is recorded."""
    config = deployment(tmp_path, max_num_seqs=8, max_num_batched_tokens=64).config
    monkeypatch.setattr(drive_run, "_config", lambda atom_args, arch=None: config)
    keys = []

    def at(config, phase, eager, device, output, draft, env, micro_batch):
        return (phase, eager, device, output, draft, env, micro_batch)

    monkeypatch.setattr(forward, "structure", at)
    first = {}

    def lookup(store, at, shape):
        keys.append((str(store.root), at, shape))
        return "held" if shape == first.get("shape") else None

    traced = []
    monkeypatch.setattr(capture, "lookup", lookup)
    monkeypatch.setattr(compass_run, "_trace", lambda *job: traced.append(job))
    monkeypatch.setattr(prewarm, "ProcessPoolExecutor", _Here)
    return first, keys, traced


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
    first, keys, traced = stood_in
    run = _run_dir(tmp_path / "run", tmp_path / "store")
    shapes = list(dict.fromkeys(population_shapes([str(run)])))
    first["shape"] = str(shapes[0])

    prewarm.main([str(run)])

    args = ["--model", str(run), "--max-num-seqs", "8"]
    assert traced == [(str(tmp_path / "store"), args, ARCH, s) for s in shapes[1:]]
    # each asked as a run's lookup asks for a step's target, at the declared
    # arch, and one the store lacks also as for a step's drafter
    asked = [
        (s.phase, True, ARCH, True, draft, None, s.micro_batch)
        for s in shapes
        for draft in ((False,) if s == shapes[0] else (False, True))
    ]
    assert [k[1] for k in keys] == asked
    out = capsys.readouterr().out
    assert f"{len(shapes)} shapes, 1 held, {len(shapes) - 1} to trace" in out
    assert f"traced {len(shapes) - 1} in" in out
    # one spawned process, which declares the run's device before aiter loads
    assert _Here.started[-1] == (1, "spawn", declare, (ARCH,))


def test_a_prewarm_fills_the_store_it_is_named_and_asks_that_one(tmp_path, stood_in):
    _, keys, traced = stood_in
    run = _run_dir(tmp_path / "run", tmp_path / "store")

    prewarm.main([str(run), "--store", str(tmp_path / "cold")])

    assert {job[0] for job in traced} == {str(tmp_path / "cold")}
    assert {k[0] for k in keys} == {str(tmp_path / "cold")}


def test_a_prewarm_refuses_runs_that_name_two_stores(tmp_path, stood_in):
    one = _run_dir(tmp_path / "one", tmp_path / "store")
    two = _run_dir(tmp_path / "two", tmp_path / "other")

    with pytest.raises(ValueError, match="more than one store"):
        prewarm.main([str(one), str(two)])


def test_a_prewarm_refuses_a_run_traced_under_another_performance_environment(
    tmp_path, stood_in
):
    _, _, traced = stood_in
    env = keyed_env() | {"AITER_LOG_LEVEL": "NOT THIS PROCESS'S"}
    run = _run_dir(tmp_path / "run", tmp_path / "store", env)

    with pytest.raises(ValueError, match="AITER_LOG_LEVEL"):
        prewarm.main([str(run)])
    assert traced == []
