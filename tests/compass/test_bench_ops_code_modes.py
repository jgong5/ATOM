# SPDX-License-Identifier: MIT
"""`measure ops --code`: a leaf timed with its code held in L2 (hot) or behind a
block that evicts it (cold), the two keyed apart, and `fit ops` reading one
mode a family, its code-cold points where it has any."""

import json

from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_fit_ops import LAYOUT, _leaf, _point, _run

from compass.cost.artifacts import ArtifactStore
from compass.cost.artifacts.publishing import op_points
from compass.engines.atom.bench import ops as bench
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
