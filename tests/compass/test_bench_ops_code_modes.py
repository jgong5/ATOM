# SPDX-License-Identifier: MIT
"""`measure ops --code`: a leaf timed with its code held in L2 (hot) or behind a
block that evicts it (cold), the two keyed apart, and `fit ops` reading one
mode a family, its code-cold points where it has any."""

import contextlib
import functools
import json
import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_bench_ops import GEMM, _device, _graph, _profiled, _Runner, _t
from test_bench_ops import _leaf as _op
from test_bench_ops_plan import CONFIG, _bench, _plan, _records
from test_bench_ops_plan import bench as plan_bench  # noqa: F401  a fixture
from test_bench_ops_ranks import NEG, _config, _found, _missing_rank
from test_fit_ops import LAYOUT, _leaf, _point, _run
from test_op_graph_arch import config as model_config  # noqa: F401  a fixture

from atom.utils import forward_context as fctx
from compass.cost.artifacts import ArtifactStore
from compass.cost.artifacts.publishing import op_points
from compass.engines.atom.bench import ops as bench
from compass.engines.atom.bench import ranks
from compass.engines.atom.capture.forward import decode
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

    assert params == ops.fit(cold + other)  # B=16's code-hot point left out too
    coded = _family(params, [2, 8])
    assert coded["code"] == "cold"
    assert [(c[0], ns) for c, ns, _ in coded["points"]] == [(2, 12.0), (8, 19.0)]
    [held] = [f for f in params["families"].values() if "code" not in f]
    assert [(c[0], ns) for c, ns, _ in held["points"]] == [(2, 30.0), (8, 36.0)]
    assert "code" not in params  # a mode a family, not a list


def test_a_family_s_kept_mode_alone_shapes_it():
    # each mode flat over context, the two 3 us apart: either alone keeps B
    hot = [_point(2, 10000.0, context=c) for c in (1024, 8192)]
    cold = [_point(2, 13000.0, context=c) | {"code": "cold"} for c in (1024, 8192)]

    params = ops.fit(hot + cold)

    assert params == ops.fit(cold)
    [family] = params["families"].values()
    assert (family["dims"], family["code"]) == (["B"], "cold")


def test_no_family_holds_both_modes_once_a_dropped_point_joins_two():
    # m = 8 and m = 9 apart while B = 8 holds both; once m = 8's code-hot point
    # is dropped, m follows B over B = 7 and 8, one family of both modes
    cold = _point(7, 30.0) | {"leaf": _leaf(8, 128), "code": "cold"}
    points = [_point(8, 10.0), cold, _point(8, 11.0) | {"leaf": _leaf(9, 128)}]

    params = ops.fit(points)

    got = [
        (f.get("code"), [ns for _, ns, _ in f["points"]])
        for f in params["families"].values()
    ]
    assert got == [("cold", [30.0])]
    assert params == ops.fit([cold])


def test_code_hot_points_fit_as_before_and_state_no_mode():
    points = [_point(2, 10.0), _point(8, 16.0), _point(2, 30.0, n=256)]

    params = ops.fit(points)

    assert "code" not in params
    assert all("code" not in f for f in params["families"].values())
    assert sorted(len(f["points"]) for f in params["families"].values()) == [1, 2]


def _publishing(tmp_path, monkeypatch):
    """A store, a run, and the directory `publish` lists the run's points in."""
    monkeypatch.setattr("compass.engines.atom.run.memory.key_fields", lambda c: LAYOUT)
    monkeypatch.setattr(
        "compass.engines.atom.run.step_grid.keyed", lambda c: {"level": 0}
    )
    run, out = _run(), tmp_path / "m"
    out.mkdir()
    (out / "run.json").write_text(json.dumps(run))
    (out / "engine.json").write_text(json.dumps({"level": 0}))
    return ArtifactStore(str(tmp_path / "store")), run, out


def _cold(run):
    """The key `measure ops --code cold` keys `run`'s points at."""
    return functools.partial(bench.keys(None, run), code="cold")


def test_a_code_cold_point_is_stored_apart_from_its_code_hot_point(
    tmp_path, monkeypatch
):
    store, run, out = _publishing(tmp_path, monkeypatch)
    point = "decode B=2", 1024, _leaf(2, 128)
    hot_key, cold_key = bench.keys(None, run), _cold(run)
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


def test_a_code_cold_run_keys_each_record_it_publishes_at_its_own_mode(
    tmp_path, monkeypatch
):
    # a record stating no mode, as a banded leaf's bands keep none (`_merged`)
    store, run, out = _publishing(tmp_path, monkeypatch)
    point, cold_key = ("decode B=2", 1024, _leaf(2, 128)), _cold(run)

    bench.publish(store, cold_key, None, run, "measure ops", [_point(2, 12.0)], out)

    [line] = map(json.loads, (out / "ops.jsonl").read_text().splitlines())
    assert line["token"] == cold_key(*point).token()
    assert line["token"] != bench.keys(None, run)(*point).token()


def test_a_code_cold_run_states_its_mode_on_each_record_whatever_its_timing_kept(
    monkeypatch,
):
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(bench.Stub, "_time", lambda *a: {"cold_ns": 1.0})
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, slot: (b, slot))
    x = ("self", _t([2, 3], "activation"))
    found = bench.leaves(_graph(_op("aten.neg.default", x), layers=1)["region"])

    def record():
        return bench.Stub(_Runner(), 10_000).point(placed, decode(2), 600, found)[0]

    assert "code" not in record()
    monkeypatch.setenv(bench.CODE, "cold")
    assert record()["code"] == "cold"


@pytest.mark.parametrize(
    "profiles, leaf_ns, cold_ns, block_ns, replays",
    [
        # behind the block, at most COLD_CALLS calls: 7 ns a call, the block 5
        ([[GEMM], [GEMM]], 1.0, 2.0, 5.0, [bench.COLD_CALLS] * 2),
        # a view, whose graph is empty: 0, as code-hot times it
        ([[], []], 0.0, 0.0, None, [bench.CALLS]),
        # two profiles that missed a call its graph timed: timed again behind it
        (
            [[], [], [GEMM], [GEMM]],
            1.0,
            2.0,
            5.0,
            [bench.CALLS] + [bench.COLD_CALLS] * 2,
        ),
    ],
)
def test_a_code_cold_leaf_is_timed_behind_the_block_where_its_call_launched_a_kernel(
    profiles, leaf_ns, cold_ns, block_ns, replays, monkeypatch
):
    left, replayed = iter(profiles), []

    @contextlib.contextmanager
    def profile(activities):
        yield _profiled(_device(next(left)))

    def replay(fn, calls, flush=None):
        replayed.append(len(calls))
        kwargs = calls[0][0]  # behind the block, its call's or none
        ns = 7.0 if "call" in kwargs else leaf_ns if kwargs else 5.0
        return [ns] * bench.REPEATS

    monkeypatch.setenv(bench.CODE, "cold")
    monkeypatch.setattr("torch.profiler.profile", profile)
    monkeypatch.setattr(bench, "_together", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(bench, "_function", lambda name: lambda **kwargs: None)
    monkeypatch.setattr(bench, "_replay", replay)
    stub = bench.Stub(_Runner(), 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]

    record = stub._time({"op": "x", "args": {"n": 1}}, "sig", [{}], 1)

    timed = [record[k] for k in ("cold_ns", "block_ns", "warm_ns")]
    assert timed == [cold_ns, block_ns, None]
    assert (record["calls"], replayed) == (replays[-1], replays)


@pytest.mark.parametrize(
    "over, args, order",
    [
        (1, {"n": 1}, ["restore", "block"]),  # it reads past the cache
        (0, {"n": 1}, ["block"]),
        (1, {"n": 1, "expert_mask": None}, ["block"]),  # a routed MoE's
    ],
)
def test_a_leaf_reading_past_the_cache_has_both_graphs_restore_it_before_the_block(
    over, args, order, monkeypatch
):
    left, blocks, ran = iter([[GEMM], [GEMM]]), [], []

    @contextlib.contextmanager
    def profile(activities):
        yield _profiled(_device(next(left)))

    def code_cold(fn, calls, block, flush):
        blocks.append(block)
        return [2.0] * bench.REPEATS, 5.0

    monkeypatch.setenv(bench.CODE, "cold")
    monkeypatch.setattr("torch.profiler.profile", profile)
    monkeypatch.setattr(bench, "_together", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(bench, "_function", lambda name: lambda **kwargs: None)
    monkeypatch.setattr(bench, "_code_cold", code_cold)
    stub = bench.Stub(_Runner(), 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]
    stub.flush = SimpleNamespace(max=lambda: ran.append("restore"))
    stub.evict = lambda: ran.append("block")
    stub.sizes = {"sig": stub.llc + over}

    record = stub._time({"op": "x", "args": args}, "sig", [{}], 1)

    [block] = blocks
    block()
    assert ran == order
    assert record.get("restored", False) == (order[0] == "restore")


def _cold_rank(config, todo, refuse, rank):
    """`_missing_rank` under `--code cold`, behind a block that runs nothing: on
    a loaded host, a rank's 64 MiB block on the CPU can outlast gloo's wait."""
    os.environ[bench.CODE] = "cold"  # both die with the rank's process
    bench._evicting = lambda device: lambda: None
    return _missing_rank(config, todo, refuse, rank)


def test_every_rank_times_behind_the_block_where_one_rank_s_profiles_missed_the_call():
    config, todo = _config(2), [[(decode(2), 20, _found(NEG))]] * 2
    ranks.layout(config)

    by_rank = ranks.launch(_cold_rank, config, todo, None)

    got = [
        [(r["op"], r["kernels"], r["code"], r["calls"]) for r in rs]
        for rs, _ in by_rank
    ]
    assert got == [[(NEG, ["k"], "cold", bench.COLD_CALLS)]] * 2
    assert [n for _, n in by_rank] == [2 + 2] * 2  # each rank profiled it again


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

    for flags in (["--width", "16"], ["--context", "8192"], ["--drafter"]):
        with pytest.raises(ValueError, match="name no --width, --prefill, --context"):
            run("--only", str(only), *flags)
    with pytest.raises(ValueError, match="--code cold"):
        run("--only", str(only), "--plan", "records")


def test_a_code_cold_plan_over_only_unfolds_as_its_code_hot_run_did(
    plan_bench, tmp_path, monkeypatch  # noqa: F811
):
    store, root, _, run = plan_bench
    population = _records(
        tmp_path / "plan",
        ([[1, 1000, True], [1, 3000, True]], 2),
        ([[1, 12000, True]], 1),
    )
    hot = _plan(plan_bench, tmp_path, population)
    # every decode attention point the code-hot run measured, and one at a
    # width no rung holds
    attn = [r for r in hot if r["op"] == "aiter.attn"]
    lines = [{k: r[k] for k in ("shape", "context", "leaf")} for r in attn]
    lines.append(lines[0] | {"shape": "decode B=3"})
    only = tmp_path / "only.jsonl"
    only.write_text("".join(json.dumps(x) + "\n" for x in lines))

    def flat(fn, config, todo, llc):  # code-cold, flat over context: as no kind
        got = _bench(fn, config, todo, llc)  # the code-hot run read it
        return [r | {"cold_ns": 9e3, "kernels": ["a"], "code": "cold"} for r in got]

    monkeypatch.setattr(bench, "_child", flat)
    args = SimpleNamespace(plan=[population], store=root, llc_mib=256, only=str(only))
    (out := tmp_path / "cold").mkdir()

    with pytest.raises(ValueError, match="1 --only lines no round reached:\naiter"):
        bench.plan(store, _cold(run), CONFIG, run, args, "measure ops", out)

    cold = [json.loads(x) for x in (out / "plan.jsonl").read_text().splitlines()]
    assert {bench._point(r) for r in cold} == {bench._point(r) for r in hot}
    assert [r["op"] for r in cold if r.get("code") == "cold"] == ["aiter.attn"] * len(
        attn
    )
