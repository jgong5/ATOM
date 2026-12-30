# SPDX-License-Identifier: MIT
"""`compass fit ops`: a price_list from measured points, and what it declines.

Points are published by `measure ops`'s own `publish` into the store the fit
reads, beside the run.json and engine.json `measure ops` writes.
"""

import json
import pathlib

import pytest
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_op_work import leaf, t

from compass.cost.artifacts import ArtifactRefusal, ArtifactStore, GateState, Key, Kind
from compass.cost.artifacts.publishing import conditions, op_points
from compass.cost.provenance import Method, Refusal
from compass.cost.resolver import CostRefused
from compass.cost.spec import MachineSpec
from compass.engines.atom import run
from compass.engines.atom.bench import ops as bench
from compass.engines.atom.capture.forward import prefill
from compass.pricing import BatchView, RequestShape
from compass.pricing.op.capture.peers import MORI
from compass.pricing.op.fit import ops
from compass.pricing.op.op_graph import LISTED, OpGraphBackend
from compass.tools import cli

TREE = pathlib.Path(__file__).resolve().parents[2]
SPEC = MachineSpec.from_mapping(
    json.loads((TREE / "tests/compass/machines/mi308x-node2.json").read_text())
)
LAYOUT = {"dp": 1, "pp": 1, "pcp": 1, "tp": 1, "decode_context_parallel_size": 1}
LAYOUT |= {"enable_expert_parallel": False, "enable_dp_attention": False}
BF16 = "torch.bfloat16"


def _leaf(m, n, cu=False):
    """A GEMM's signature at `m` rows into `n` outputs, as `measure ops` keys it;
    with `cu`, also an `m + 1` offsets vector, as attention's signatures hold."""
    x = {"shape": [m, 64], "stride": [64, 1], "dtype": BF16, "role": "activation"}
    w = {"shape": [n, 64], "stride": [64, 1], "dtype": BF16, "role": "weight"}
    sig = {"op": "aiter.gemm", "args": {"x": x, "w": w}, "out": [[m, n]]}
    if cu:
        sig["args"]["cu"] = {"shape": [m + 1], "dtype": "torch.int32"}
    return json.dumps(sig, sort_keys=True, separators=(",", ":"))


def _point(b, ns, kernel="k", n=128, context=1024, cu=False):
    return {
        "shape": f"decode B={b}",
        "context": context,
        "op": "aiter.gemm",
        "leaf": _leaf(b, n, cu),
        "cold_ns": ns,
        "kernels": [kernel],
    }


def _run(ptl="disabled", root="a" * 40):
    stack = SPEC.value("device.software_pinned_to")
    card = {"index": 6, "name": SPEC.value("device.name")}
    return {
        "device": [card | {"arch": SPEC.value("device.arch")}],
        "stack": stack,
        "ptl": ptl,
        "host_key": {"model": "sha256:" + "0" * 64, "host_cpu": "cpu", "atom": root},
        "source": {"revision_kind": "tree", "revision": "a" * 40},
    }


@pytest.fixture
def measured(tmp_path, monkeypatch):
    """A `measure ops --out` directory of `records`, published to the store;
    with `plan`, a `--plan` one, `records` a list of rounds each in round<n>."""
    monkeypatch.setattr("compass.engines.atom.run.memory.key_fields", lambda c: LAYOUT)
    monkeypatch.setattr(
        "compass.engines.atom.run.step_grid.keyed", lambda c: {"level": 0}
    )

    def make(name, records, plan=False, **run):
        run, out = _run(**run), tmp_path / name
        out.mkdir()
        (out / "run.json").write_text(json.dumps(run))
        (out / "engine.json").write_text(json.dumps({"level": 0}))
        store = ArtifactStore(str(tmp_path / "store"))
        key = bench.keys(None, run)
        for n, got in enumerate(records if plan else [records]):
            at = out / f"round{n}" if plan else out
            at.mkdir(exist_ok=True)
            bench.publish(store, key, None, run, "compass measure ops", got, at)
        return out, key

    return make


def _families(points):
    got = ops.fit(points)["families"].values()
    return sorted((f["dims"], [p[:2] for p in f["points"]]) for f in got)


def test_a_family_masks_the_rows_and_keeps_the_weight():
    points = [_point(2, 10.0), _point(8, 16.0), _point(2, 20.0, n=256)]
    points += [_point(8, 26.0, n=256), _point(2, 30.0, cu=True)]
    points += [_point(8, 36.0, cu=True)]

    assert _families(points) == [
        (["B", "context"], [[[2, 1024], 10.0], [[8, 1024], 16.0]]),
        (["B", "context"], [[[2, 1024], 20.0], [[8, 1024], 26.0]]),
        (["B", "context"], [[[2, 1024], 30.0], [[8, 1024], 36.0]]),
    ]


def test_two_leaves_each_measured_at_one_width_are_two_families():
    # N differs between the two, and N is no count of either shape
    points = [_point(2, 10.0, n=128), _point(8, 26.0, n=256)]

    assert _families(points) == [
        (["B", "context"], [[[2, 1024], 10.0]]),
        (["B", "context"], [[[8, 1024], 26.0]]),
    ]


LINE = {(2,): (10.0, ["a"]), (8,): (16.0, ["a"]), (32,): (40.0, ["b"])}


@pytest.mark.parametrize("at, ns", [(2, 10.0), (4, 12.0), (8, 16.0), (32, 40.0)])
def test_a_query_takes_a_measured_price_or_interpolates_one_kernel(at, ns):
    assert ops.interpolate(LINE, (at,), ["B"]) == (ns, ["b" if at == 32 else "a"])


@pytest.mark.parametrize(
    "at, why",
    [
        (1, "B = 1 is outside the measured 2 to 32"),
        (33, "B = 33 is outside the measured 2 to 32"),
        (16, "B = 16 lies between 8 and 32, which launched different kernels: a and b"),
    ],
)
def test_a_query_outside_the_hull_or_between_kernels_declines_with_its_range(at, why):
    with pytest.raises(ops.Declined, match=f"^{why}$"):
        ops.interpolate(LINE, (at,), ["B"])


def test_a_grid_interpolates_multilinearly_and_declines_a_missing_corner():
    grid = {(2, 1024): (10.0, ["a"]), (8, 1024): (16.0, ["a"])}
    grid |= {(2, 2048): (20.0, ["a"]), (8, 2048): (32.0, ["a"])}
    dims = ["B", "context"]

    assert ops.interpolate(grid, (4, 1536), dims) == (18.0, ["a"])
    del grid[8, 2048]
    with pytest.raises(ops.Declined, match="^at B = 8, context = 1536 is outside"):
        ops.interpolate(grid, (4, 1536), dims)


def _fit(out, store, *dirs):
    cli.main(["fit", "ops", *map(str, dirs), "--store", str(store), "--out", str(out)])
    return json.loads((out / "price_list.json").read_text())


def test_fit_ops_publishes_its_points_key_and_their_held_out_error(measured, tmp_path):
    # 4 sits inside one band; 12 launched x between two k neighbours
    points = [_point(2, 10.0), _point(4, 12.5), _point(8, 16.0)]
    points += [_point(12, 9.0, kernel="x"), _point(16, 24.0), _point(32, 50.0, "b")]
    d, key = measured("m", points + [_point(4, 1.0, n=512) | {"refused": "no"}])

    got = _fit(tmp_path / "fit", tmp_path / "store", d)

    fields = key("decode B=2", 1024, _leaf(2, 128)).values
    assert got["key"] == {k: v for k, v in fields.items() if k != "point"} | LAYOUT
    assert got["report"]["by_op"] == {
        "decode aiter.gemm": {"held_out": 4, "declined": 2, "declining": 1}
        | {"median_error": pytest.approx(0.04), "max_error": pytest.approx(0.04)}
    }
    declined = [r["declined"] for r in got["report"]["held_out"] if "declined" in r]
    assert declined == [
        "B = 8 lies between 4 and 12, which launched different kernels: k and x",
        "B = 16 lies between 12 and 32, which launched different kernels: x and b",
    ]
    (f,) = got["params"]["families"].values()
    assert f["declined"] == [
        ["B", [1024], 8, 16, "B = 12 launched other kernels than its neighbours"]
    ]


def test_fit_ops_reads_a_plan_run_s_rounds_as_one_directory(measured, tmp_path):
    # 4 is held out between 2 and 8, each measured in another round
    rounds = [[_point(2, 10.0), _point(8, 16.0)], [_point(4, 12.5)]]
    rounds += [[_point(4, 1.0, n=512) | {"refused": "no"}]]
    d, key = measured("plan", rounds, plan=True)

    got = _fit(tmp_path / "fit", tmp_path / "store", d)

    fields = key("decode B=2", 1024, _leaf(2, 128)).values
    assert got["key"] == {k: v for k, v in fields.items() if k != "point"} | LAYOUT
    (f,) = got["params"]["families"].values()
    assert f["points"] == [
        [[b, 1024], ns, ["k"]] for b, ns in ((2, 10.0), (8, 16.0), (4, 12.5))
    ]
    assert f["brackets"] == [["B", [1024], 2, 8]]


def test_a_point_off_by_over_5pct_either_way_declines_its_gaps_with_its_reason():
    # held out along B, B = 4 reads -4% at context 1024 and -20% at 2048;
    # along context at B = 2, context 2048 reads +25%
    points = [_point(2, 10e3), _point(4, 12.5e3), _point(8, 16e3)]
    points += [
        _point(b, ns, context=2048) for b, ns in ((2, 20e3), (4, 30e3), (8, 32e3))
    ]
    points += [_point(2, 40e3, context=3072)]
    params = ops.fit(points)
    rows = ops.held_out(params)
    (f,) = params["families"].values()

    assert f["declined"] == [
        ["context", [2], 1024, 3072, "context = 2048 reads +25.0% off its neighbours"],
        ["B", [2048], 2, 8, "B = 4 reads -20.0% off its neighbours"],
    ]
    assert ops.summary(rows)["decode aiter.gemm"]["max_error"] == pytest.approx(0.04)


@pytest.mark.parametrize(
    "rows, contexts, declined",
    [
        ((2, 2, 2), (511, 512, 513), []),
        ((2, 2, 2), (510, 512, 514), ["context = 512 reads +10.0%"]),
        ((2, 2, 2), (511, 512, 514), ["context = 512 reads +6.7%"]),
        ((2, 2, 2), (510, 512, 513), ["context = 512 reads +13.3%"]),
        ((1, 2, 3), (512, 512, 512), []),
    ],
)
def test_fit_ops_holds_out_no_point_between_neighbours_one_apart(
    rows, contexts, declined, measured, tmp_path
):
    # one kernel stepping just above the middle point, which its neighbours price
    # 6.7% to 13.3% high unless both are one away along that dimension
    points = zip(rows, contexts, (1e4, 1e4, 12e3))
    d, _ = measured("m", [_point(b, ns, context=c) for b, c, ns in points])

    got = _fit(tmp_path / "fit", tmp_path / "store", d)

    (f,) = got["params"]["families"].values()
    assert [why.split(" off")[0] for *_, why in f["declined"]] == declined
    held = [r["at"] for r in got["report"]["held_out"]]
    assert held == ([[2, 512]] if declined else [])


def _combine(rows, width=7168):
    """A MORI combine of `rows` rows of `width` bf16 in, as the capture states
    it: MORI's whole buffer of 16384 rows out at every width."""
    x = {"shape": [rows, width], "stride": [width, 1], "dtype": BF16}
    args = {"input": x | {"role": "activation"}, "weights": None}
    return {"op": f"{MORI}.combine", "args": args, "out": [[16384, width]]}


BEND = "bytes = 8192 reads +10.0%"
MOE = "atom.model_ops.moe:"


@pytest.mark.parametrize(
    "rows, nbytes, declined, shape, op",
    [
        ((7, 8, 9), (7, 8, 9), [], "decode B={}", "_c10d_functional.all_"),
        ((6, 8, 10), (6, 8, 10), [BEND], "decode B={}", "_c10d_functional.all_"),
        ((7, 8, 10), (7, 8, 9), [BEND], "decode B={}", "_c10d_functional.all_"),
        ((7, 8, 9), (7, 8, 9), [], "prefill T={} B=1", "_c10d_functional.all_"),
        ((7, 8, 9), (7, 8, 9), [BEND], "decode B={}", bench.DP_GROUP[0]),
        ((7, 8, 9), (7, 8, 9), [BEND], "prefill T={} B=1", MORI + ".dispatch"),
        ((7, 8, 9), (7, 8, 9), [BEND], "decode B={}", bench.DP_GROUP[1]),
        ((7, 8, 9), (7, 8, 9), [BEND], "prefill T={} B=1", MORI + ".combine"),
        ((7, 8, 9), (7, 8, 9), [], "decode B={}", MOE + "all_gather_with_padding"),
        (
            (7, 8, 9),
            (7, 8, 9),
            [],
            "decode B={}",
            MOE + "reduce_scatter_with_unpadding",
        ),
    ],
)
def test_fit_ops_holds_out_no_collective_point_between_neighbours_one_row_apart(
    rows, nbytes, declined, shape, op, measured, tmp_path
):
    # nbytes in rows of 1024 bytes; the third case's points move other bytes per
    # row, so a row's bytes are not known; all_gatherv's, reduce_scatterv's and
    # MORI's ranks' rows can differ, so a step can hold between two points' rows;
    # the padded pair pads every rank to the same rows, so a row keeps its bytes
    # a combine's bytes are its leaf's input's, as many rows of 1024 bytes
    fam = json.dumps(["exchange", {"op": op}])

    def leaf(n):
        got = _combine(n, 512) | {"op": op}
        if op == bench.DP_GROUP[1]:  # a split its family is keyed by: one rank's
            got["args"] = got["args"] | {"sizes": [n - 3, 1, 1, 1]}
        return bench.signature(got)

    points = [
        {"shape": shape.format(b), "context": 1024, "op": op}
        | {"leaf": leaf(n), "cold_ns": ns}
        | {"exchange": [fam, n * 1024], "kernels": ["k"]}
        for b, n, ns in zip(rows, nbytes, (1e4, 1e4, 12e3))
    ]
    d, _ = measured("m", points)

    got = _fit(tmp_path / "fit", tmp_path / "store", d)

    (f,) = got["params"]["families"].values()
    assert [why.split(" off")[0] for *_, why in f["declined"]] == declined


@pytest.mark.parametrize(
    "moved, cell",
    [
        ({"ptl": "disabled"}, "PTL"),
        ({"source_root": "atom_py-" + "b" * 40}, "ATOM src"),
    ],
)
def test_a_price_list_refuses_at_load_on_another_ptl_state_or_source_root(
    measured, tmp_path, moved, cell
):
    d, _ = measured("m", [_point(2, 10.0), _point(8, 16.0)], ptl="enabled")
    got = _fit(tmp_path / "fit", tmp_path / "store", d)
    store = ArtifactStore(str(tmp_path / "store"))
    key = Key.of(Kind.PRICE_LIST, **got["key"])
    _, config, _ = op_points(store, [d])
    gates = GateState.of()

    assert store.load(key, conditions=conditions(config), gates=gates)
    with pytest.raises(ArtifactRefusal, match=f"`price_list` x `{cell}`: recorded"):
        store.load(key, conditions=conditions(config | moved), gates=gates)


def test_tp2_points_publish_a_tp2_price_list_that_a_tp2_run_loads(
    measured, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "compass.engines.atom.run.memory.key_fields", lambda c: LAYOUT | {"tp": 2}
    )
    d, _ = measured("m", [_point(2, 10.0), _point(8, 16.0)])

    got = _fit(tmp_path / "fit", tmp_path / "store", d)

    store = ArtifactStore(str(tmp_path / "store"))
    _, config, _ = op_points(store, [d])
    monkeypatch.setattr(
        "compass.engines.atom.run.step_grid.conditions",
        lambda c, m: conditions(config),
    )
    loaded = run._price_list(
        {"store": str(tmp_path / "store"), "price_list": got["key"]}, None, None
    )
    assert got["key"]["tp"] == 2
    assert store.read(Key.of(Kind.PRICE_LIST, **got["key"])).topology.tp == 2
    assert loaded.params == got["params"]


def test_points_naming_two_price_lists_refuse(measured, tmp_path):
    a, _ = measured("a", [_point(2, 10.0)])
    b, _ = measured("b", [_point(8, 16.0)], root="b" * 40)

    with pytest.raises(SystemExit, match="^compass fit ops: the points name 2 price"):
        _fit(tmp_path / "fit", tmp_path / "store", a, b)
    assert not (tmp_path / "store" / "price_list").exists()


def _prefill(t, b, ns, op="aiter.gemm", context=None, rows=None):
    """A prefill point of `t` tokens over `b` rows, its GEMM over the tokens."""
    point = _point(b, ns, context=context) | {"shape": f"prefill T={t} B={b}"}
    point |= {"op": op, "leaf": _leaf(t, 128)}
    return point | ({"rows": rows} if rows else {})


def test_a_kind_that_does_not_move_with_context_runs_over_the_counts_it_follows():
    # the GEMM reads within 10% at two contexts of each width, so the decode
    # points at one B are one point; the prefill points at one T too, B aside
    points = [_point(2, 100e3), _point(2, 104e3, context=2048)]
    points += [_point(8, 160e3), _point(8, 160e3, context=2048)]
    points += [_prefill(64, 1, 300e3), _prefill(64, 2, 320e3), _prefill(128, 1, 5e5)]

    assert _families(points) == [
        (["B"], [[[2], 102e3], [[8], 160e3]]),
        (["T"], [[[64], 310e3], [[128], 5e5]]),
    ]


def test_a_decode_point_sits_at_its_longest_row_a_prefill_at_its_rows_mean_cached():
    # the decode GEMM moves with context; the prefill kind with cached tokens
    points = [_point(2, 100e3)]
    points += [
        _point(2, 200e3, context=3000) | {"rows": [[1, 3000, True], [1, 1000, True]]}
    ]
    points += [_prefill(64, 2, 300e3, "attn"), _prefill(64, 2, 310e3, "attn", 0)]
    uneven = [[32, 32 + 256, False], [32, 32 + 768, False]]
    points += [_prefill(64, 2, 400e3, "attn", 512, rows=uneven)]

    assert _families(points) == [
        (["B", "context"], [[[2, 1024], 100e3], [[2, 3000], 200e3]]),
        (["T", "B", "context"], [[[64, 2, 0], 305e3], [[64, 2, 512], 400e3]]),
    ]


def test_a_prefill_kind_reads_its_own_prefill_points_on_context_first():
    # flat over a decode's context, yet twice the time past 1024 cached tokens
    points = [_point(2, 100e3), _point(2, 100e3, context=2048)]
    points += [_prefill(64, 1, 300e3, context=0), _prefill(64, 1, 6e5, context=1024)]

    assert _families(points) == [
        (["B"], [[[2], 100e3]]),
        (["T", "B", "context"], [[[64, 1, 0], 300e3], [[64, 1, 1024], 6e5]]),
    ]


def test_a_prefill_kind_its_rows_move_runs_over_its_rows():
    # flat in cached tokens, yet twice the time over two rows of one T
    points = [_prefill(64, 1, 300e3, context=0), _prefill(64, 1, 300e3, context=1024)]
    points += [_prefill(64, 2, 6e5, context=0)]

    assert _families(points) == [(["B"], [[[1], 300e3], [[2], 6e5]])]


def _compress(tokens, b):
    """A prefill kernel over `tokens` tokens and a block table, metadata ATOM's
    runner sizes from the batch: a row for each of `b` sequences."""
    table = t([b, 4096], "torch.int32", role="metadata")
    return leaf("compress_attn", kv_in=t([tokens, 1024]), block_tables=table)


def _compressed(tokens, b, ns, kernel, context=0):
    point = {"shape": f"prefill T={tokens} B={b}", "context": context, "cold_ns": ns}
    sig = bench.signature(_compress(tokens, b))
    return point | {"op": "compress_attn", "leaf": sig, "kernels": [kernel]}


def test_a_prefill_kind_whose_kernel_moves_with_its_rows_at_one_t_prices_each_b():
    # flat in cached tokens; at one T two rows take a split-K kernel, 3.7x
    # faster, on a block table one row longer than one row's
    points = [_compressed(4096, 1, 24e3, "plain"), _compressed(5125, 1, 30e3, "plain")]
    points += [_compressed(5125, 1, 30e3, "plain", context=1024)]
    points += [_compressed(5125, 2, 8e3, "plain_KS2")]
    params = ops.fit(points)

    assert _families(points) == [
        (["T", "B"], [[[4096, 1], 24e3], [[5125, 1], 30e3], [[5125, 2], 8e3]])
    ]
    for b, ns in ((1, 30e3), (2, 8e3)):
        at = ("prefill", 5125, b, None, 0, 0)
        got = ops.PriceList(params).price((_compress(5125, b), at, 0))
        assert got.seconds == pytest.approx(ns * 1e-9)
        assert got.provenance.method is Method.MEASURED


def _mhc(tokens, rows=None, n=None):
    """DeepSeek-V4.1's mHC mix at a prefill of `tokens` tokens: its input a
    `[1, rows, 4]` tensor, `rows` the tokens unless a fixed pass's, so its
    stride leads with 4 rows; with `n`, a count beside it."""
    x = t([1, rows or tokens, 4], "torch.float32")
    return leaf("mix", x=x) if n is None else leaf("mix", x=x, n=n)


def _mhc_point(tokens, ns, rows=None, n=None):
    point = {"shape": f"prefill T={tokens} B=1", "context": 0, "cold_ns": ns}
    sig = bench.signature(_mhc(tokens, rows, n))
    return point | {"op": "mix", "leaf": sig, "kernels": ["mix"]}


def test_a_prefill_size_a_fixed_multiple_of_t_is_one_family_over_t():
    # the stride is 4 T, no count; a fixed 100-row pass of the same leaf
    # shares its skeleton, its stride 400 at every T
    points = [_mhc_point(tk, ns) for tk, ns in ((256, 1e5), (512, 2e5), (1024, 4e5))]
    points += [_mhc_point(tk, 5e4, rows=100) for tk in (256, 512, 1024)]
    params = ops.fit(points)
    at = ("prefill", 768, 1, None, 0, 0)

    got = ops.PriceList(params).price((_mhc(768), at, 0))
    fixed = ops.PriceList(params).price((_mhc(768, rows=100), at, 0))

    assert got.seconds == pytest.approx(3e5 * 1e-9)
    assert got.provenance.method is Method.ESTIMATED
    assert fixed.seconds == pytest.approx(5e4 * 1e-9)


def test_a_fixed_pass_equal_to_t_at_one_point_leaves_the_multiples_of_t():
    # the fixed 100-row pass's stride, 400, is T itself at T = 400: that point
    # reads it as T, and the 4 T strides stay one family over T
    points = [_mhc_point(tk, ns) for tk, ns in ((256, 1e5), (512, 2e5), (1024, 4e5))]
    points += [_mhc_point(tk, 5e4, rows=100) for tk in (256, 400, 512, 1024)]
    params = ops.fit(points)
    at = ("prefill", 768, 1, None, 0, 0)

    got = ops.PriceList(params).price((_mhc(768), at, 0))
    fixed = ops.PriceList(params).price((_mhc(768, rows=100), at, 0))

    assert got.seconds == pytest.approx(3e5 * 1e-9)
    assert got.provenance.method is Method.ESTIMATED
    assert fixed.seconds == pytest.approx(5e4 * 1e-9)


def test_a_fixed_pass_another_multiple_of_t_at_the_asked_t_keeps_its_family():
    # the fixed 200-row pass's stride, 800, is 2 T at T = 400, a multiple no
    # point of the mix holds: it keeps its integer, and its family prices it
    points = [_mhc_point(tk, ns) for tk, ns in ((256, 1e5), (512, 2e5), (1024, 4e5))]
    points += [_mhc_point(tk, 5e4, rows=200) for tk in (256, 512, 1024)]
    params = ops.fit(points)
    at = ("prefill", 400, 1, None, 0, 0)

    fixed = ops.PriceList(params).price((_mhc(400, rows=200), at, 0))

    assert fixed.seconds == pytest.approx(5e4 * 1e-9)


def test_a_list_holding_5384_s_positions_alone_reads_no_multiple_of_t():
    # #5384's fit wrote `times` as positions alone, as #5075's graded SD9 list
    # holds it: such a list loads and reads no multiple of T, so the mix at an
    # unmeasured T refuses as the lists before it did, and the fixed pass prices
    points = [_mhc_point(tk, ns) for tk, ns in ((256, 1e5), (512, 2e5), (1024, 4e5))]
    points += [_mhc_point(tk, 5e4, rows=100) for tk in (256, 512, 1024)]
    params = ops.fit(points)
    held = params.pop("multiples", None) or params["times"]
    params["times"] = {skel: [i for i, _ in each] for skel, each in held.items()}
    at = ("prefill", 768, 1, None, 0, 0)

    got = ops.PriceList(params).price((_mhc(768), at, 0))
    fixed = ops.PriceList(params).price((_mhc(768, rows=100), at, 0))

    assert isinstance(got, Refusal)
    assert fixed.seconds == pytest.approx(5e4 * 1e-9)


def test_a_count_a_multiple_of_t_at_few_points_still_names_its_family():
    # a count beside the mix that is 2 T at one point in five, as G is where
    # both DP ranks run T tokens: the bar keeps it a count
    counts = ((256, 512), (300, 911), (400, 1003), (500, 1201), (600, 1333))
    points = [_mhc_point(tk, 1e5, n=g) for tk, g in counts]

    params = ops.fit(points)
    held = ops.PriceList(params).price(
        (_mhc(300, n=911), ("prefill", 300, 1, None, 0, 0), 0)
    )
    other = ops.PriceList(params).price(
        (_mhc(450, n=900), ("prefill", 450, 1, None, 0, 0), 0)
    )

    assert held.seconds == pytest.approx(1e5 * 1e-9)
    assert isinstance(other, Refusal)
    assert "no point of its signature" in other.reason


def _split(tokens, b, context=0):
    """`_compressed` at a microsecond per token of a row, split-K at two rows."""
    kernel = "plain_KS2" if b == 2 else "plain"
    return _compressed(tokens, b, 1e3 * tokens / b, kernel, context)


def test_the_plan_fills_each_b_of_such_a_kind_at_the_token_counts_the_other_holds():
    # B=1 at 40, 60 and 100, flat in cached tokens; B=2 at 50 and 100. B=1 at
    # T=55 lies between 50, held at B=2 alone, and 60: no corner prices it
    points = [_split(t, 1) for t in (40, 60, 100)] + [_split(40, 1, context=1024)]
    points += [_split(t, 2) for t in (50, 100)]
    families = bench._families(points, bench._dependent(points))

    want = bench._filled(families, set(), 1 << 20)

    assert set(want) == {(prefill(50, 1), None), (prefill(60, 2), None)}
    params = ops.fit(points + [_split(s.tokens, s.seqs) for s, _ in want])
    ops.held_out(params)
    for b in (1, 2):
        at = ("prefill", 55, b, None, 0, 0)
        got = ops.PriceList(params).price((_compress(55, b), at, 0))
        assert got.seconds == pytest.approx(55e-6 / b)


def test_a_stated_gathered_count_is_a_dimension_its_points_kept_apart():
    # an MoE leaf over the rows the group gathers, at two G of each T
    points = [
        _prefill(t, 1, ns)
        | {"shape": f"prefill T={t} B=1 G={g}", "leaf": _leaf(g, 128)}
        for t, g, ns in (
            (64, 128, 1e5),
            (64, 256, 2e5),
            (128, 256, 21e4),
            (128, 512, 4e5),
        )
    ]

    assert _families(points) == [
        (
            ["T", "B", "G", "context"],
            [
                [[64, 1, 128, 0], 1e5],
                [[64, 1, 256, 0], 2e5],
                [[128, 1, 256, 0], 21e4],
                [[128, 1, 512, 0], 4e5],
            ],
        )
    ]


# B = 4 launched k and x; the N = 256 leaf launched both at its one B
MIXED = [_point(b, ns) for b, ns in ((2, 10.0), (4, 12.0), (8, 16.0), (16, 24.0))]
MIXED += [_point(4, 12.0, "x"), _point(2, 20.0, n=256), _point(2, 20.0, "x", n=256)]


def test_points_at_one_coordinate_that_launched_other_kernels_are_left_out():
    params = ops.fit(MIXED)

    (f,) = params["families"].values()
    assert [p[:2] for p in f["points"]] == [
        [[2, 1024], 10.0],
        [[8, 1024], 16.0],
        [[16, 1024], 24.0],
    ]
    why = "its points at ['B', 'context'] = [{}, 1024] launched 2 kernel sets: "
    why += "no one price stands there"
    assert [(p["op"], p["at"], p["why"]) for p in params["left_out"]] == [
        ("aiter.gemm", [b, 1024], why.format(b)) for b in (4, 2)
    ]


LEFT_OUT = (
    "the fit declined B at context = 1024: the points at B = 4 launched other kernels"
)


@pytest.mark.parametrize(
    "b, n, priced",
    [
        (2, 128, 10e-9),
        (3, 128, LEFT_OUT),
        (4, 128, LEFT_OUT),
        (8, 128, 16e-9),
        (12, 128, 20e-9),
        (2, 256, "no point of its signature was measured"),
    ],
)
def test_a_left_out_coordinate_declines_the_gaps_beside_it_and_an_empty_family_refuses(
    b, n, priced
):
    params = ops.fit(MIXED)
    ops.held_out(params)
    leaf = json.loads(_leaf(b, n))

    got = ops.PriceList(params).price((leaf, ("decode", None, b, None, 1024, 1024), 0))

    if isinstance(priced, str):
        assert got.reason == f"aiter.gemm: {priced}"
    else:
        assert got.seconds == pytest.approx(priced)


@pytest.mark.parametrize(
    "ns,brackets",
    [
        ({1: 1e3, 64: 64e3}, []),
        ({1: 1e3, 8: 8e3, 64: 64e3}, [["B", [1024], 1, 64]]),
        (
            {1: 1e3, 8: 8e3, 16: 16e3, 64: 64e3},
            [["B", [1024], 1, 16], ["B", [1024], 8, 64]],
        ),
        ({1: 1e3, 8: 4e3, 64: 64e3}, []),
    ],
    ids=["two-points", "one-held-out", "two-held-out", "declined"],
)
def test_a_line_that_interpolates_records_each_held_out_point_s_bracket(ns, brackets):
    params = ops.fit([_point(b, t) for b, t in ns.items()])
    ops.held_out(params)
    (f,) = params["families"].values()

    assert f["brackets"] == brackets


DECLINED = (
    "aiter.gemm: the fit declined B at context = 1024: "
    "B = 16 reads -6.5% off its neighbours"
)


@pytest.mark.parametrize(
    "b, priced",
    [(3, 3e-6), (10, DECLINED), (16, 17.12e-6), (20, DECLINED), (29, 29e-6)],
)
def test_a_point_over_5pct_off_declines_only_the_two_gaps_beside_it(b, priced):
    # B = 16 reads -6.5% off its neighbours 4 and 28, which read within 5%
    points = [(2, 2e3), (4, 4e3), (16, 17.12e3), (28, 28e3), (30, 30e3)]
    params = ops.fit([_point(*p) for p in points])
    ops.held_out(params)
    leaf = json.loads(_leaf(b, 128))

    got = ops.PriceList(params).price((leaf, ("decode", None, b, None, 1024, 1024), 0))

    if isinstance(priced, str):
        assert got.reason == priced
    else:
        assert got.seconds == pytest.approx(priced)
        assert got.provenance.validated is (b != 16)  # inside 2 to 16, 16 to 30


GATHER = "_c10d_functional.all_gather_into_tensor.default"


def _gathered(rows):
    """An all-gather of `rows` rows from each of eight ranks, 1024 bytes a row."""
    x = {"shape": [rows, 64], "stride": [64, 1], "dtype": BF16, "role": "activation"}
    return {"op": GATHER, "args": {"x": x}, "out": [[8 * rows, 64]]}


@pytest.mark.parametrize(
    "rows, at, priced",
    [
        (2, ("decode", None, 2, None, 1024, 1024), 2e-6),
        (3, ("prefill", 3, 1, None, 0, 0), 3e-6),
        (
            8,
            ("decode", None, 8, None, 1024, 1024),
            f"{GATHER}: bytes = 8192 is outside the measured 1024 to 4096",
        ),
    ],
)
def test_a_price_list_prices_a_collective_between_two_measured_sizes(rows, at, priced):
    # measured at decode widths 1 and 4: 1024 and 4096 bytes, one kernel
    points = [
        {"shape": f"decode B={b}", "context": 1024, "op": GATHER, "cold_ns": ns}
        | {"leaf": bench.signature(_gathered(b)), "kernels": ["ag"]}
        | {"exchange": bench.exchange(_gathered(b))}
        for b, ns in ((1, 1e3), (4, 4e3))
    ]
    params = ops.fit(points)
    ops.held_out(params)

    got = ops.PriceList(params).price((_gathered(rows), at, 0))

    if isinstance(priced, str):
        assert got.reason == priced
    else:
        assert got.seconds == pytest.approx(priced)


#: #3437's first EP8 run on 005: each combine's cold ns by its B, eight ranks'
#: B rows in, stored at MORI's whole buffer at every B
STORED_COMBINE_NS = {1: 22179.2, 8: 22208.9, 32: 28080.9}


def test_a_combine_point_stored_at_mori_s_whole_buffer_is_priced_at_its_own_rows():
    whole = 16384 * 7168 * 2  # MORI's buffer, the bytes stored at every B
    points = [
        {"shape": f"decode B={b}", "context": 8192, "op": f"{MORI}.combine"}
        | {"leaf": bench.signature(_combine(8 * b)), "cold_ns": ns, "kernels": ["k"]}
        | {"exchange": [bench.exchange(_combine(8 * b))[0], whole]}
        for b, ns in STORED_COMBINE_NS.items()
    ]
    params = ops.fit(points)
    ops.held_out(params)

    got = [
        ops.PriceList(params).price(
            (_combine(8 * b), ("decode", None, b, None, 8192, 8192), 0)
        )
        for b in STORED_COMBINE_NS
    ]

    (f,) = params["families"].values()
    assert [c for c, *_ in f["points"]] == [[8 * b * 7168 * 2] for b in (1, 8, 32)]
    assert [g.seconds for g in got] == pytest.approx(
        [ns * 1e-9 for ns in STORED_COMBINE_NS.values()]
    )


def _dp_exchange(op, sizes):
    """ATOM's DP gather (`bench.GATHERV`) or reduce-scatter of `sizes` rows
    over four ranks, this rank's first, 2048 bytes a row: aiter gathers while
    the largest rank's rows hold at most 2 MiB a rank times four, 4096 rows."""
    gathers = op == bench.GATHERV
    x = {"shape": [sizes[0] if gathers else sum(sizes), 1024], "stride": [1024, 1]}
    x |= {"dtype": BF16, "role": "activation"}
    args = {"x": [x] if gathers else x, "sizes": list(sizes)}
    return {
        "op": op,
        "args": args,
        "out": [[sum(sizes) if gathers else sizes[0], 1024]],
    }


#: Each measured gather's sizes, its cold ns and kernel: aiter's at G 8000 and
#: 16000 split evenly, RCCL's there with one rank holding all but three rows.
GATHERED = [
    ([2000] * 4, 1e5, "aiter_allgatherv"),
    ([4000] * 4, 2e5, "aiter_allgatherv"),
    ([7997, 1, 1, 1], 3e5, "ncclDevKernel_AllGather"),
    ([15997, 1, 1, 1], 5e5, "ncclDevKernel_AllGather"),
]


def _stored(leaf):
    """`leaf`'s exchange as `measure ops` stored it before an all_gatherv's
    family named the kernel it launched."""
    name, nbytes = bench.exchange(leaf)
    kind, fam = json.loads(name)
    fam.pop("path", None)
    return [json.dumps([kind, fam], sort_keys=True), nbytes]


def _dp_points(op, measured):
    """`measure ops` points of `op` at each of `measured`, stored as before."""
    return [
        {"shape": f"prefill T={sizes[0]} B=1 G={sum(sizes)}", "context": 0, "op": op}
        | {"leaf": bench.signature(_dp_exchange(op, sizes)), "cold_ns": ns}
        | {"exchange": _stored(_dp_exchange(op, sizes)), "kernels": [kernel]}
        for sizes, ns, kernel in measured
    ]


def test_a_fit_over_both_kernels_keeps_an_all_gatherv_family_for_each():
    params = ops.fit(_dp_points(bench.GATHERV, GATHERED))

    got = {
        json.loads(name)[1]["path"]: [c for c, *_ in f["points"]]
        for name, f in params["families"].items()
    }
    assert got == {
        "aiter": [[8000 * 2048], [16000 * 2048]],
        "rccl": [[8000 * 2048], [16000 * 2048]],
    }


@pytest.mark.parametrize(
    "sizes, priced",
    [
        ([3000] * 4, 1.5e-4),
        ([4096, 2635, 2635, 2634], 1.5e-4),
        ([11997, 1, 1, 1], 4e-4),
    ],
    ids=["even", "at-the-switch", "one-rank"],
)
def test_an_all_gatherv_prices_from_the_points_of_the_kernel_it_launches(sizes, priced):
    # every query gathers 12000 rows, between both kernels' points at 8000 and
    # 16000: its largest rank's rows pick the kernel
    params = ops.fit(_dp_points(bench.GATHERV, GATHERED))
    ops.held_out(params)
    at = ("prefill", sizes[0], 1, sum(sizes), 0, 0)

    got = ops.PriceList(params).price((_dp_exchange(bench.GATHERV, sizes), at, 0))

    assert got.seconds == pytest.approx(priced)


def test_a_list_fitted_before_all_gatherv_named_its_kernel_declines_it_alone():
    scatter, at = bench.DP_GROUP[1], ("prefill", 3000, 1, 12000, 0, 0)
    measured = [([7997, 1, 1, 1], 2e5, "rs"), ([15997, 1, 1, 1], 4e5, "rs")]
    points = _dp_points(bench.GATHERV, GATHERED[:2]) + _dp_points(scatter, measured)
    params = ops.fit(points)
    del params["gatherv_path"]
    listed = ops.PriceList(params)

    gathered = listed.price((_dp_exchange(bench.GATHERV, [3000] * 4), at, 0))
    scattered = listed.price((_dp_exchange(scatter, [11997, 1, 1, 1]), at, 0))

    why = "the price list keys it by no kernel it launched; refit it"
    assert gathered.reason == f"{bench.GATHERV}: {why}"
    assert scattered.seconds == pytest.approx(3e-4)


V4_DECODE = "aiter.mla:mla_decode_fwd_v4_nm"


def _layer(base):
    """DeepSeek-V4's decode attention over 4 rows in a layer whose view of the
    one KV pool starts at row `base`, as its `op_graph` holds it."""
    q = {"shape": [4, 8, 64], "stride": [512, 64, 1], "dtype": BF16}
    kv = {"shape": [4096 - base, 64], "stride": [64, 1], "dtype": BF16}
    args = {"q": q | {"role": "activation"}, "kv_buffer": kv | {"role": "kv"}}
    return {"op": V4_DECODE, "args": args, "out": []}


def test_each_layer_s_attention_prices_from_the_point_one_layer_s_view_measured():
    # measured on the first layer's view at two contexts, its time moving
    points = [
        {"shape": "decode B=4", "context": c, "op": V4_DECODE, "cold_ns": ns}
        | {"leaf": bench.signature(_layer(0)), "kernels": ["mla"]}
        for c, ns in ((1024, 10e3), (4096, 40e3))
    ]
    params = ops.fit(points)
    ops.held_out(params)
    at = ("decode", None, 4, None, 4096, 4096)

    got = [ops.PriceList(params).price((_layer(b), at, 0)) for b in (0, 64, 128)]

    assert [getattr(g, "seconds", g) for g in got] == [pytest.approx(40e-6)] * 3


V4_WRITE = "atom.model_ops.v4_kernels.state_writes:swa_write"


def _write(layer):
    """DeepSeek-V4's window write of 4 rows in layer `layer`, which ATOM passes
    that layer's name, as its `op_graph` holds it."""
    kv = {"shape": [4, 512], "stride": [512, 1], "dtype": BF16, "role": "activation"}
    args = {"kv": kv, "prefix": f"layers.{layer}.attn.swa_write"}
    return {"op": V4_WRITE, "args": args, "out": []}


def test_each_layer_s_write_prices_from_the_point_one_layer_s_call_measured():
    # measured on the first layer's call at two contexts
    points = [
        {"shape": "decode B=4", "context": c, "op": V4_WRITE, "cold_ns": 5e3}
        | {"leaf": bench.signature(_write(0)), "kernels": ["swa"]}
        for c in (1024, 4096)
    ]
    params = ops.fit(points)
    ops.held_out(params)
    at = ("decode", None, 4, None, 4096, 4096)

    got = [ops.PriceList(params).price((_write(n), at, 0)) for n in (0, 1, 60)]

    assert [getattr(g, "seconds", g) for g in got] == [pytest.approx(5e-6)] * 3


@pytest.mark.parametrize(
    "mean, priced",
    [
        (3000, 57.5e-6),
        (
            6400,
            (
                "aiter.gemm: at B = 4, at mean = 1000, context = 8000 is outside "
                "the measured 1024 to 1024"
            ),
        ),
    ],
)
def test_a_family_with_ragged_points_leaves_out_a_uniform_point_the_pool_cut(
    mean, priced
):
    # At 8000 tokens the pool cut the uniform point's other three rows to 4000:
    # its rows hold a mean of 625 permille, not the 1000 its context names.
    cut = _point(4, 82.5e3, context=8000)
    cut["rows"] = [[1, 8000, True]] + [[1, 4000, True]] * 3
    ragged = [_point(4, 20e3 + 100 * m, context=[8000, m]) for m in (250, 500)]
    params = ops.fit([_point(4, 10e3), *ragged, cut])
    ops.held_out(params)
    (f,) = params["families"].values()
    leaf = json.loads(_leaf(4, 128))

    got = ops.PriceList(params).price((leaf, ("decode", None, 4, None, 8000, mean), 0))

    assert sorted(c for c, *_ in f["points"]) == [
        [4, 250, 8000],
        [4, 500, 8000],
        [4, 1000, 1024],
    ]
    if isinstance(priced, str):
        assert got.reason == priced
    else:
        assert got.seconds == pytest.approx(priced)


def _later(rows):
    """A drafter's later pass over `rows` rows."""
    return leaf("aiter.step", x=t([rows, 8]))


def _mixed(rows, width):
    """A product of `rows` rows broadcast across `width`."""
    out = [[width, rows, 64]]
    return leaf("aten.mul.Tensor", out, self=t([rows, 64]), other=t([width, 1, 64]))


def _at(op, shape, ns, context=None, kernel="k"):
    """`measure ops`'s point of the leaf `op` at `shape`."""
    point = {"shape": shape, "context": context, "op": op["op"], "cold_ns": ns}
    return point | {"leaf": bench.signature(op), "kernels": [kernel]}


def _priced(points, step, graph, drafts=0):
    """`step`'s terms, the region `graph(draft, width)` gives each part priced
    by the fit of `points`."""
    params = ops.fit(points)
    ops.held_out(params)
    backend = OpGraphBackend(
        SPEC,
        lambda *_, draft=False, width=None: graph(draft, width),
        kv="bf16",
        drafts=drafts,
        price_list=ops.PriceList(params),
    )
    cost = backend.price(step)
    return {term.name: term.seconds for term in (*cost.terms, *cost.draft_terms)}


@pytest.mark.parametrize(
    "queries, width, kernel, priced",
    [
        ((60,), None, "k", 1e-6),
        ((40, 40), None, "k", 2e-6),
        ((60,), 4, "k", 4e-6),
        ((60,), 4, "k4", 4e-6),
    ],
    ids=["one-row", "two-rows", "padded-to-4", "padded-to-4-on-its-own-kernel"],
)
def test_a_drafter_s_later_pass_at_a_prefill_s_width_prices_from_its_width_s_point(
    queries, width, kernel, priced
):
    # 1 us a row and flat over a decode's context, measured at a prompt's rows,
    # 1 and 2, and at 4, the width a prompt of one row padded its later pass to,
    # there on the rows' kernel or on one of its own
    points = [_at(_later(2), "decode B=2", 2e3, c) for c in (1000, 3000)]
    points += [_at(_later(1), "prefill T=60 B=1", 1e3)]
    points += [_at(_later(2), "prefill T=80 B=2", 2e3)]
    points += [_at(_later(4), "prefill T=60 B=1 W=4", 4e3, kernel=kernel)]
    prompts = tuple(RequestShape(q, q, False) for q in queries)
    step = BatchView(prompts, produces_output=True, draft_bs=width)

    got = _priced(
        points,
        step,
        lambda draft, _: _later(width or len(queries)) if draft else {"seq": []},
        drafts=2,
    )

    assert got == {"draft op.aiter.step.price_list": pytest.approx(priced)}


@pytest.mark.parametrize("width, priced", [(4, 1e-6), (8, 2e-6)])
def test_a_leaf_over_a_prefill_s_rows_and_its_width_is_priced_at_each_width_apart(
    width, priced
):
    # A prompt of one row whose LM head pads to 4 or 8: a leaf over both its
    # row and that width is read at its rows, and each width is its own point
    points = [_at(_mixed(1, w), f"prefill T=60 B=1 W={w}", w * 250) for w in (4, 8)]
    prompt = (RequestShape(60, 60, False),)
    step = BatchView(prompt, produces_output=True, target_bs=width)

    got = _priced(points, step, lambda _, at: _mixed(1, at))

    assert got == {"op.aten.mul.Tensor.price_list": pytest.approx(priced)}


#: A drafter's later pass, 1 us a row and flat over a decode's context, at a
#: prompt's rows, 1 and 2, and at 4, the width a prompt of 60 tokens and one of
#: 4, its T, padded its later pass to: there it ran 1 row or 4.
LATER = [_at(_later(2), "decode B=2", 2e3, c) for c in (1000, 3000)]
LATER += [
    _at(_later(b), f"prefill T={t} B={b}", b * 1e3) for t, b in ((60, 1), (80, 2))
]
LATER += [_at(_later(4), f"prefill T={t} B=1 W=4", 4e3) for t in (60, 4)]
EITHER = "it leads with its T, a count of its width too, so it ran at "


def test_fit_ops_leaves_out_by_name_a_point_that_ran_its_leaf_at_either_b():
    params = ops.fit(LATER)

    prefill = [f for name, f in params["families"].items() if "prefill" in name]
    assert [(f["dims"], sorted(c for c, *_ in f["points"])) for f in prefill] == [
        (["B"], [[1], [2], [4]])
    ]
    assert params["left_out"] == [
        {
            "shape": "prefill T=4 B=1 W=4",
            "op": "aiter.step",
            "why": EITHER + "T=4 B=1 or T=4 B=4",
        }
    ]


@pytest.mark.parametrize(
    "queries, width, priced",
    [((60,), None, 1e-6), ((40, 40), None, 2e-6), ((60,), 4, 4e-6), ((4,), 4, None)],
    ids=["one-row", "two-rows", "padded-to-4", "t-is-its-w"],
)
def test_a_prefill_whose_t_is_its_w_declines_its_later_pass_and_blends_no_width(
    queries, width, priced
):
    prompts = tuple(RequestShape(q, q, False) for q in queries)
    step = BatchView(prompts, produces_output=True, draft_bs=width)
    rows = width or len(queries)

    def graph(draft, _):
        return _later(rows) if draft else {"seq": []}

    if priced is None:
        with pytest.raises(CostRefused) as refused:
            _priced(LATER, step, graph, drafts=2)
        why = "aiter.step: " + EITHER + "T=4 B=1 or T=4 B=4"
        assert Refusal(LISTED, why) in refused.value.declined
    else:
        got = _priced(LATER, step, graph, drafts=2)
        assert got == {"draft op.aiter.step.price_list": pytest.approx(priced)}


def _tokens(n):
    """A leaf over a prompt's `n` tokens."""
    return leaf("aiter.embed", x=t([n, 8]))


@pytest.mark.parametrize("tokens, width", [(60, None), (4, 4)], ids=["60", "4-of-4"])
def test_a_leaf_over_a_prompt_s_tokens_keeps_its_t_is_w_point_and_prices_there(
    tokens, width
):
    # 10 ns a token, flat over a decode's context, at 60 and 80 tokens and at 4
    # padded to 4: its family reads its T alone, so either B prices it alike
    points = [_at(_tokens(2), "decode B=2", 20.0, c) for c in (1000, 3000)]
    points += [_at(_tokens(n), f"prefill T={n} B=1", n * 10.0) for n in (60, 80)]
    points += [_at(_tokens(4), "prefill T=4 B=1 W=4", 40.0)]
    prompt = (RequestShape(tokens, tokens, False),)
    step = BatchView(prompt, produces_output=True, target_bs=width)

    got = _priced(points, step, lambda *_: _tokens(tokens))

    assert got == {"op.aiter.embed.price_list": pytest.approx(tokens * 1e-8)}
