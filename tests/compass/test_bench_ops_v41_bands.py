# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1's FP8 indexer logits plane past ATOM's score workspace under
`compass measure ops`.

A prefill point past cached tokens widens its scorer's and top-k's logits
plane to its rows' KV blocks (`ops._widened`). Where ATOM's score workspace
holds fewer of its rows than the plane has, ATOM scores it in bands of rows
(`LogitsWorkspace.logits_rows`, as `fp8_rows` cuts them), each band at the
workspace's front; `measure ops` times each of those calls once, on its own
rows' bounds and tiles, in the record of the leaf holding its last row, its
calls' times summed. A step the capture already cut so at its own width is
one leaf a band there, and a call may start in an earlier band's rows.
Rehearsed off the card (`v41_ops_rehearsal.py`) on a 512-token prefill over
4096 cached tokens under a 4 MiB logits budget, both leaves reach their launch
in ATOM's bands; on a 768-token prefill the capture cut in two under a 1 MiB
budget, over 256 cached tokens, in ATOM's two calls.
"""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from test_bench_ops import _Runner
from test_bench_ops_v41_rehearsal import HARNESS, _run
from test_capture_v41_flash import traced
from test_capture_v41_long_prefill import CELL_A
from test_filler_tokens import model_dir  # noqa: F401  the model_dir fixture

from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace
from compass.engines.atom.bench import ops

SCORER = "aiter.ops.triton.attention.pa_mqa_logits:deepgemm_fp8_paged_mqa_logits"
TOP_K = "aiter_routed.top_k_per_row_decode.default"
#: Each leaf's logits plane and its rows' bounds.
PLANES = {SCORER: "out_logits", TOP_K: "logits"}
BOUNDS = {SCORER: "context_lens", TOP_K: "seqLens"}
#: A 512-token prefill over 4096 cached tokens widens its ratio-2 plane 9
#: times, to 2304 columns, under a 4 MiB logits budget past ATOM's workspace
#: (`ScoreWorkspace`, 2**20 elements): ATOM scores its 512 rows in bands of
#: (4 MiB - 1) // (2304 * 4 B) = 455 rows, 384 on the kernels' 128-row grid
#: (`sparse_indexer_row_chunk`).
BUDGET = "ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB"
SHAPE, CONTEXT, WIDE = "--prefill 512 1", 4096, 9
BANDS = [[0, 384], [384, 512]]
LAUNCH = "reaches launch"
#: A 768-token prefill its capture cuts, under a 1 MiB logits budget, in ATOM's
#: bands at its 384 columns: (2**20 - 1) // (384 * 4 B) = 682 rows, 640 on the
#: kernels' grid, a 640-row leaf and a 128-row one, as long as the decoder's
#: tail. Over 256 cached tokens the point widens the plane to 512 columns,
#: where ATOM scores the step's 768 rows in two calls of 384 rows: by leaf, the
#: call its record holds.
CUT_BUDGET, CUT_SHAPE, CUT_CONTEXT, CUT_WIDTH = "1", "--prefill 768 1", 256, 384
CALLS = {640: [[0, 384]], 128: [[384, 768]]}
#: A step of 25 rows the capture cut, at 48 columns, in ATOM's bands of
#: 1000 // 48 = 20 rows, a 20-row leaf and a 5-row one; past cached tokens
#: the point widens them to 56 columns, where ATOM scores the step's rows in
#: bands of 1000 // 56 = 17: Cell A's 32768 rows, a 32640-row leaf and a
#: 128-row one at 16384 columns, scored in 26112 and 6656 at 20480.
STEP, CAPTURED, WIDER = 25, 48, 56


def _spec(*shape, role="metadata", dtype="torch.int32"):
    stride = [*torch.empty(shape).stride()]
    return {"shape": [*shape], "stride": stride, "role": role, "dtype": dtype}


def _scorer(rows, width):
    """The scorer's call on `rows` rows of a plane `width` wide."""
    args = {"q_fp8": _spec(rows, 1, 2, 4, role="activation")}
    args |= {"context_lens": _spec(rows), "kv_indices": _spec(rows, width // 8)}
    args |= {"out_logits": _spec(rows, width, dtype="torch.float32")}
    return {"op": SCORER, "args": args | {"max_model_len": width}}


def _top_k(rows, width):
    """The routed top-k's call on `rows` rows of a plane `width` wide."""
    args = {"logits": _spec(rows, width, dtype="torch.float32")}
    args |= {"seqLens": _spec(rows), "indices": _spec(rows, 4, role="activation")}
    return {"op": TOP_K, "args": args | {"numRows": rows, "k": 4, "stride0": width}}


def _stub(capacity):
    """A stub on the stand-in runner whose score workspace holds `capacity`
    elements."""
    runner = _Runner()
    runner.attn_metadata_builder = SimpleNamespace(
        cache=SimpleNamespace(workspace=LogitsWorkspace(capacity, "cpu"))
    )
    return ops.Stub(runner, 1000)


def _bands(stub, captured, wider, occurrences=None, measured=None):
    """`Stub._bands` over the leaves (`ops.leaves`) of a step's graph that
    runs each of `captured` `occurrences` times, once by default, each
    `wider` at the point, and measures those `measured` names by index, all
    by default: each measured leaf's calls in turn, None for one timed whole."""
    occurrences = occurrences or [1] * len(captured)
    captured = [op | {"out": []} for op in captured]
    step = [op for op, o in zip(captured, occurrences) for _ in range(o)]
    every, sigs = ops.leaves({"seq": step}), [ops.signature(op) for op in captured]
    measured = range(len(captured)) if measured is None else measured
    found = {sigs[i]: every[sigs[i]] for i in measured}
    got = stub._bands(found, {sigs[i]: (wider[i], []) for i in measured})
    return [got.get(sigs[i]) for i in measured]


def test_a_plane_past_the_workspace_is_cut_in_the_bands_atom_scores_it_in():
    # a workspace of 1000 elements holds 10 rows of a 100-wide plane, all 25
    # of a 40-wide one: the capture's leaf is its pass's rows whole
    stub = _stub(1000)
    for leaf in (_scorer, _top_k):
        got = _bands(stub, [leaf(25, 40)], [leaf(25, 100)])
        assert got == [[(0, 10, 25), (10, 20, 25), (20, 25, 25)]]
        assert _bands(stub, [leaf(10, 40)], [leaf(10, 100)]) == [None]  # held whole


def test_each_call_atom_makes_is_timed_once_in_the_leaf_holding_its_last_row():
    """Before, each leaf was banded on its own rows: the 20-row one in
    [0, 17) and [17, 20), the 5-row one whole, three calls where ATOM makes
    two."""
    stub = _stub(1000)
    for leaf in (_scorer, _top_k):
        captured = [leaf(20, CAPTURED), leaf(5, CAPTURED)]
        got = _bands(stub, captured, [leaf(20, WIDER), leaf(5, WIDER)])
        assert got == [[(0, 17, STEP)], [(17, 25, STEP)]]
        # at the capture's width each is its own band of the step's rows
        assert _bands(stub, captured, captured) == [[(0, 20, STEP)], [(20, 25, STEP)]]


def test_a_leaf_as_long_as_a_band_but_alone_or_of_another_kind_is_its_own_pass():
    """As the decoder tail's 128 rows, scored on a candidate list as wide as
    the ratio-2 plane, are as long as a 32768-token step's last ratio-2 band."""
    stub = _stub(1000)
    for leaf in (_scorer, _top_k):
        other = {"stated": {"compress_ratio": 1}}
        captured = [leaf(20, CAPTURED), leaf(5, CAPTURED) | other]
        got = _bands(stub, captured, [leaf(20, WIDER), leaf(5, WIDER) | other])
        assert got == [[(0, 17, 20), (17, 20, 20)], None]  # as before
        assert _bands(stub, [leaf(5, CAPTURED)], [leaf(5, WIDER)]) == [None]


def test_a_leaf_of_several_bands_of_one_call_a_layer_is_its_own_pass():
    """A step of 45 rows the capture cut at 48 columns in [0, 20), [20, 40)
    and [40, 45): its two 20-row bands are one leaf, run twice a layer, beside
    the 5-row one. Taken as one pass of 25 rows, they bound 25 of the 45 rows
    ATOM scores; each leaf is timed on its own rows instead, as before."""
    stub = _stub(1000)
    for leaf in (_scorer, _top_k):
        captured = [leaf(20, CAPTURED), leaf(5, CAPTURED)]
        wider = [leaf(20, WIDER), leaf(5, WIDER)]
        got = _bands(stub, captured, wider, [2, 1])
        assert got == [[(0, 17, 20), (17, 20, 20)], None]
        # two layers, each scoring the 25-row step in its two calls
        got = _bands(stub, captured, wider, [2, 2])
        assert got == [[(0, 17, STEP)], [(17, 25, STEP)]]


def test_a_band_leaf_measured_without_the_other_times_the_same_calls():
    """As `measure ops --plan` halves one leaf's family over cached tokens
    (`_densify`), or the store holds the other leaf's point. Before, the
    leaf measured alone was banded on its own rows: the 20-row one in
    [0, 17) and [17, 20), the 5-row one whole."""
    stub = _stub(1000)
    for leaf in (_scorer, _top_k):
        captured = [leaf(20, CAPTURED), leaf(5, CAPTURED)]
        wider = [leaf(20, WIDER), leaf(5, WIDER)]
        assert _bands(stub, captured, wider, measured=[0]) == [[(0, 17, STEP)]]
        assert _bands(stub, captured, wider, measured=[1]) == [[(17, 25, STEP)]]


def test_a_band_runs_its_own_rows_in_its_leaf_s_pass():
    leaf = _top_k(25, 100)
    band = ops._band_op(leaf, 10, 20, 25)
    shapes = {path: spec["shape"] for path, spec in ops._specs(band["args"])}
    assert shapes == {"logits": [10, 100], "seqLens": [10], "indices": [10, 4]}
    assert band["args"]["numRows"] == 10 and band["band"] == (10, 25)
    assert ops._pass_rows(band) == 25 == ops._pass_rows(leaf)
    assert leaf["args"]["numRows"] == 25  # the leaf's own call as it was
    band = ops._band_op(_scorer(25, 100), 20, 25, 25)
    shapes = {path: spec["shape"] for path, spec in ops._specs(band["args"])}
    assert shapes["out_logits"] == [5, 100] and shapes["kv_indices"] == [5, 12]
    assert band["args"]["max_model_len"] == 100


def test_a_call_past_its_leaf_s_rows_runs_them_in_the_step_s_pass():
    leaf = _top_k(5, WIDER)  # the step's last band, as long as no pass of its own
    band = ops._band_op(leaf, 17, 25, STEP)
    shapes = {path: spec["shape"] for path, spec in ops._specs(band["args"])}
    assert shapes == {"logits": [8, WIDER], "seqLens": [8], "indices": [8, 4]}
    assert band["args"]["numRows"] == 8 and band["band"] == (17, STEP)
    assert ops._pass_rows(band) == STEP != ops._pass_rows(leaf)


def test_a_band_binds_its_own_rows_of_atom_s_metadata():
    bounds = torch.arange(25, dtype=torch.int32)
    name, view = ops._meta(_spec(10), "seqLens", {"visible": bounds}, skip=10)
    assert name == "visible" and view.tolist() == list(range(10, 20))
    tiles = torch.arange(25 * 12, dtype=torch.int32).view(25, 12)
    _, view = ops._meta(_spec(5, 12), "kv_indices", {"tiles": tiles}, skip=20)
    assert torch.equal(view, tiles[20:])
    with pytest.raises(ValueError, match="no room"):  # past its rows
        ops._meta(_spec(10), "seqLens", {"visible": bounds}, skip=20)


def test_a_banded_leaf_is_one_record_its_bands_summed():
    def band(rows, kernel, cold, warm):
        timed = {"kernels": [kernel], "grids": [[rows[1] - rows[0]]]}
        timed |= {"cold_ns": cold, "warm_ns": warm, "footprint_bytes": 10}
        timed |= {"llc_bytes": 256, "protocol": ops.PROTOCOL}
        return {"rows": rows, "metadata": {"logits": "workspace._logits"}} | timed

    bands = [band([0, 10], "a", 30.0, 20.0), band([10, 25], "b", 50.0, None)]
    got = ops._merged(bands)
    assert got["kernels"] == ["a", "b"] and got["grids"] == [[10], [15]]
    assert (got["cold_ns"], got["warm_ns"], got["footprint_bytes"]) == (80.0, None, 20)
    assert got["metadata"] == {"logits": "workspace._logits"} and got["bands"] == bands
    bands[1] = {"rows": [10, 25], "metadata": {}, "refused": "ValueError: no"}
    assert ops._merged(bands)["refused"] == "ValueError: no"


def _rehearsed(tmp_path_factory, model_dir, budget, shape, context):  # noqa: F811
    """`measure ops` rehearsed off the card on `shape`'s prefill traced under
    a logits `budget` in MiB, under it too, at `context` cached tokens: its
    record of each leaf of the scorer and the top-k (`v41_ops_rehearsal.py`)."""
    prelude = f"import os\nos.environ[{BUDGET!r}] = {budget!r}\n"
    [(done, root)] = traced(
        tmp_path_factory, (f"{shape} -- {CELL_A}", "gfx950", prelude)
    )
    assert done.returncode == 0, done.stderr[-4000:]
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(model_dir / name, root / "model" / name)
    argv = ["--arch", "gfx950", *shape.split(), "--context", context]
    argv += ["--llc-mib", "256", "--store", root / "store", "--", "--model"]
    argv += [root / "model", "-tp", "4", *CELL_A.split(), "--enforce-eager"]
    argv += ["--level", "0"]

    def rehearse(i, op):
        return _run(HARNESS, root / f"rehearsal{i}.json", "--only", op, *argv)

    with pytest.MonkeyPatch.context() as env, ThreadPoolExecutor(2) as pool:
        env.setenv(BUDGET, budget)
        return [r for got in pool.map(rehearse, range(2), PLANES) for r in got]


@pytest.fixture(scope="module")
def rehearsed(tmp_path_factory, model_dir):  # noqa: F811
    """The rehearsal on the prefill traced under the 4 MiB budget."""
    return _rehearsed(tmp_path_factory, model_dir, "4", SHAPE, CONTEXT)


@pytest.fixture(scope="module")
def cut(tmp_path_factory, model_dir):  # noqa: F811
    """The rehearsal on the prefill the capture cut under the 1 MiB budget."""
    return _rehearsed(tmp_path_factory, model_dir, CUT_BUDGET, CUT_SHAPE, CUT_CONTEXT)


def test_a_plane_past_atom_s_workspace_reaches_its_launch_in_atom_s_bands(rehearsed):
    """Before, `measure ops` bound the widened plane whole and refused both
    leaves: ATOM's live metadata had no room for it."""
    banded = {r["op"]: r for r in rehearsed if "bands" in r}
    assert set(banded) == set(PLANES), [(r["op"], r["why"]) for r in rehearsed]
    for op, r in banded.items():
        args = json.loads(r["leaf"])["args"]
        assert args[PLANES[op]]["shape"] == [512, 256]  # as captured
        assert r["verdict"] == LAUNCH and [b["rows"] for b in r["bands"]] == BANDS
        for band in r["bands"]:
            assert band["verdict"] == LAUNCH, band["why"]
            assert band["bound"] == r["bound"]
            # its own rows' bounds and tiles, its plane at the workspace's
            # front, where ATOM scores each band
            first, held = band["rows"][0], band["identity"]
            assert held[PLANES[op]] == "cache.workspace._logits+0"
            assert held[BOUNDS[op]] == f"cache.current_step.visible.2+{4 * first}"
            if op == SCORER:
                tiles = 4 * first * WIDE * args["kv_indices"]["shape"][1]
                assert held["kv_indices"] == f"cache.workspace._tiles.2+{tiles}"
    # the leaves ATOM's workspace holds whole reach theirs as before
    assert {r["verdict"] for r in rehearsed} == {LAUNCH}


def test_a_step_the_capture_cut_reaches_its_launch_in_atom_s_calls(cut):
    """Before, the 640-row leaf was timed in [0, 384) and [384, 640) and the
    128-row leaf whole, on the rows of the decoder's tail: three calls a
    layer where ATOM makes two."""
    for op in PLANES:
        leaves = {}
        for r in (r for r in cut if r["op"] == op):
            plane = json.loads(r["leaf"])["args"][PLANES[op]]["shape"]
            if plane[1] == CUT_WIDTH:  # as captured
                leaves[plane[0]] = r
        calls = {
            rows: [b["rows"] for b in r.get("bands", ())] for rows, r in leaves.items()
        }
        assert calls == CALLS, [(r["op"], r.get("why")) for r in cut]
        for r in leaves.values():
            [band] = r["bands"]
            assert band["verdict"] == LAUNCH, band["why"]
            # its own rows' bounds of the step's, its plane at the front
            held = band["identity"]
            assert held[PLANES[op]] == "cache.workspace._logits+0"
            first = band["rows"][0]
            assert held[BOUNDS[op]] == f"cache.current_step.visible.2+{4 * first}"
