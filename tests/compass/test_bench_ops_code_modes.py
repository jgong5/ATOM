# SPDX-License-Identifier: MIT
"""`measure ops --code`: a leaf timed with its code held in L2 (hot) or behind a
block that evicts it (cold), the two keyed apart, and `fit ops` reading one
mode a family, its code-cold points where it has any."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_fit_ops import LAYOUT, _leaf, _point, _run
from test_op_graph_arch import config as model_config  # noqa: F401  a fixture

from compass.cost.artifacts import ArtifactStore
from compass.cost.artifacts.publishing import op_points
from compass.engines.atom.bench import ops as bench
from compass.engines.atom.run import step_grid
from compass.pricing.op.fit import ops


def _family(params, b_points):
    """The family whose points sit at the B values `b_points`."""
    return next(
        f
        for f in params["families"].values()
        if sorted(c[0] for c, *_ in f["points"]) == b_points
    )


def test_a_family_with_a_code_cold_point_reads_its_code_cold_points_alone():
    hot = [_point(2, 10.0), _point(8, 16.0), _point(16, 20.0)]
    cold = [_point(2, 12.0) | {"code": "cold"}, _point(8, 19.0) | {"code": "cold"}]
    other = [_point(2, 30.0, n=256), _point(8, 36.0, n=256)]

    params = ops.fit(hot + cold + other)

    coded = _family(params, [2, 8])
    assert coded["code"] == "cold"
    assert [p[:2] for p in coded["points"]] == [[[2], 12.0], [[8], 19.0]]
    held = [f for f in params["families"].values() if "code" not in f]
    assert [[p[:2] for p in f["points"]] for f in held] == [[[[2], 30.0], [[8], 36.0]]]
    assert params["code"] == "cold"


def test_code_hot_points_fit_as_before_and_state_no_mode():
    points = [_point(2, 10.0), _point(8, 16.0), _point(2, 30.0, n=256)]

    params = ops.fit(points)

    assert "code" not in params
    assert all("code" not in f for f in params["families"].values())
    assert sorted(len(f["points"]) for f in params["families"].values()) == [1, 2]


def test_a_code_cold_point_is_stored_apart_from_its_code_hot_point(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("compass.engines.atom.run.memory.key_fields", lambda c: LAYOUT)
    monkeypatch.setattr(
        "compass.engines.atom.run.step_grid.keyed", lambda c: {"level": 0}
    )
    run, out = _run(), tmp_path / "m"
    out.mkdir()
    (out / "run.json").write_text(json.dumps(run))
    (out / "engine.json").write_text(json.dumps({"level": 0}))
    store = ArtifactStore(str(tmp_path / "store"))
    point = "decode B=2", 1024, _leaf(2, 128)
    hot_key, cold_key = bench.keys(None, run), bench.keys(None, run, "cold")
    assert bench.keys(None, run, "hot")(*point) == hot_key(*point)
    assert cold_key(*point) != hot_key(*point)

    bench.publish(store, hot_key, None, run, "measure ops", [_point(2, 10.0)], out)
    (out / "round0").mkdir()
    cold = [_point(2, 12.0) | {"code": "cold"}]
    bench.publish(store, cold_key, None, run, "measure ops", cold, out / "round0")
    (out / "ops.jsonl").rename(out / "round0" / "hot.jsonl")
    text = (out / "round0" / "ops.jsonl").read_text()
    lines = [json.loads(x) for x in text.splitlines()]

    assert lines[0]["token"] == cold_key(*point).token()
    assert store.directory_for(hot_key(*point)).exists()
    points = op_points(store, [out])[0]
    assert [(p["cold_ns"], p.get("code")) for p in points] == [(12.0, "cold")]


def test_a_code_cold_time_is_each_call_behind_the_block_less_the_block_alone(
    monkeypatch,
):
    # each replay: the block 5 ns a call, the leaf 2 more where the call holds it
    def replay(fn, calls, flush=None):
        per = 5.0 + 2.0 * sum("call" in kwargs for kwargs, _ in calls) / len(calls)
        return [per + r for r in range(bench.REPEATS)]

    monkeypatch.setattr(bench, "_replay", replay)
    calls = [({"x": i}, None) for i in range(4)]

    times, block = bench._code_cold(lambda **k: None, calls, lambda: None, None)

    assert times == [2.0] * bench.REPEATS
    assert block == 5.0 + (bench.REPEATS - 1) / 2


def _main(tmp_path, monkeypatch, config, leaves):
    """`measure ops`' main with its device steps stubbed: the graphs of each
    shape `leaves` holds, `{str(shape): [sig, ...]}`; each `_measured` call's
    points as it was handed them; and each record `publish` wrote."""
    config = SimpleNamespace(**vars(config))
    config.pipeline_parallel_size = config.prefill_context_parallel_size = 1
    config.enable_dp_attention = False
    config.compilation_config = SimpleNamespace(level=0)
    handed, wrote = [], []

    def measured(config, todo, llc, gpus=1):
        handed.extend((str(s), c, sorted(found)) for s, c, found in todo)
        point = {"op": "aiter.gemm", "kernels": ["k"], "cold_ns": 1.0}
        return [
            point | {"shape": str(s), "context": c, "leaf": sig}
            for s, c, f in todo
            for sig in f
        ]

    def leaves_at(store, config, shape, *a, **k):
        return {
            sig: ({"op": "aiter.gemm", "args": {}}, [])
            for sig in leaves.get(str(shape), [])
        }

    monkeypatch.setattr(
        "compass.engines.atom.bench.measure.atom_config", lambda a: config
    )
    monkeypatch.setattr("compass.cost.node.hip_visible", lambda g: "0")
    monkeypatch.setattr(
        "compass.engines.atom.drive.gpu.quiet", lambda g, out: nullcontext()
    )
    monkeypatch.setattr("compass.engines.atom.drive.identity.identity", lambda *a: {})
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    monkeypatch.setattr(step_grid, "keyed", lambda c: {})
    monkeypatch.setattr(bench, "keys", lambda c, r: lambda *a, **k: None)
    # the store holds none of them
    monkeypatch.setattr(ArtifactStore, "directory_for", lambda s, at: tmp_path / "none")
    monkeypatch.setattr(bench, "leaves_at", leaves_at)
    monkeypatch.setattr(bench, "_measured", measured)
    monkeypatch.setattr(bench, "publish", lambda *a, **k: wrote.extend(a[5]))
    argv = ["--store", str(tmp_path / "store"), "--out", str(tmp_path / "out")]
    argv += ["--llc-mib", "256", "--gpu", "0"]

    def run(*flags):
        bench.main([*argv, *flags, "--", "--model", config.model, "--enforce-eager"])

    return run, handed, wrote


def test_only_alone_measures_each_line_at_its_own_shape_and_context(
    tmp_path, monkeypatch, model_config  # noqa: F811
):
    a, b = _leaf(16, 128), _leaf(16, 256)
    lines = [
        {"shape": "decode B=16", "context": 8192, "leaf": a},
        {"shape": "decode B=16", "context": [8192, 500], "leaf": b},
        {"shape": "decode B=16", "context": 8192, "leaf": a},
        {"shape": "prefill T=463 B=1 G=463", "context": None, "leaf": b},
    ]
    only = tmp_path / "only.jsonl"
    only.write_text("".join(json.dumps(x) + "\n" for x in lines))
    graphs = {"decode B=16": [a, b], "prefill T=463 B=1 G=463": [b]}
    run, handed, wrote = _main(tmp_path, monkeypatch, model_config, graphs)

    run("--only", str(only), "--code", "cold")

    assert handed == [
        ("decode B=16", 8192, [a]),
        ("decode B=16", (8192, 500), [b]),
        ("prefill T=463 B=1 G=463", None, [b]),
    ]
    assert len(wrote) == 3


def test_only_alone_refuses_a_line_whose_leaf_no_graph_at_its_shape_holds(
    tmp_path, monkeypatch, model_config  # noqa: F811
):
    a, b = _leaf(16, 128), _leaf(16, 256)
    only = tmp_path / "only.jsonl"
    only.write_text(json.dumps({"shape": "decode B=16", "context": 8192, "leaf": b}))
    run, handed, wrote = _main(
        tmp_path, monkeypatch, model_config, {"decode B=16": [a]}
    )

    with pytest.raises(ValueError, match="no graph at its shape holds its leaf"):
        run("--only", str(only))
    assert handed == []
    assert [w["refused"] for w in wrote] == ["no graph at its shape holds its leaf"]


def test_only_names_its_shapes_and_with_plan_asks_for_code_cold(
    tmp_path, monkeypatch, model_config  # noqa: F811
):
    only = tmp_path / "only.jsonl"
    only.write_text("")
    run, *_ = _main(tmp_path, monkeypatch, model_config, {})

    with pytest.raises(ValueError, match="name no --width or --prefill"):
        run("--only", str(only), "--width", "16", "--context", "8192")
    with pytest.raises(ValueError, match="--code cold"):
        run("--only", str(only), "--plan", "records")
