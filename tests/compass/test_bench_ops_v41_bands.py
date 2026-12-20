# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1's FP8 indexer logits plane past ATOM's score workspace under
`compass measure ops`.

A prefill point past cached tokens widens its scorer's and top-k's logits
plane to its rows' KV blocks (`ops._widened`). Where ATOM's score workspace
holds fewer of its rows than the plane has, ATOM scores it in bands of rows
(`LogitsWorkspace.logits_rows`, as `fp8_rows` cuts them), each band at the
workspace's front; `measure ops` times the leaf so, each band's call on its
own rows' bounds and tiles, one record of the leaf with its bands' times
summed. Rehearsed off the card (`v41_ops_rehearsal.py`) on a 512-token
prefill over 4096 cached tokens under a 4 MiB logits budget, both leaves
reach their launch in ATOM's bands.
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

from atom.compass.bench import ops
from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace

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
PRELUDE = f"import os\nos.environ[{BUDGET!r}] = '4'\n"
SHAPE, CONTEXT, WIDE = "--prefill 512 1", 4096, 9
BANDS = [[0, 384], [384, 512]]
LAUNCH = "reaches launch"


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


def test_a_plane_past_the_workspace_is_cut_in_the_bands_atom_scores_it_in():
    # a workspace of 1000 elements holds 10 rows of a 100-wide plane
    runner = _Runner()
    workspace = LogitsWorkspace(1000, "cpu")
    runner.attn_metadata_builder = SimpleNamespace(
        cache=SimpleNamespace(workspace=workspace)
    )
    stub = ops.Stub(runner, 1000)
    assert workspace.logits_rows(25, 100) == 10
    for leaf in (_scorer, _top_k):
        assert stub._bands(leaf(25, 100)) == [(0, 10), (10, 20), (20, 25)]
        assert stub._bands(leaf(10, 100)) == []  # held whole: timed as before


def test_a_band_runs_its_own_rows_in_its_leaf_s_pass():
    leaf = _top_k(25, 100)
    band = ops._band_op(leaf, 10, 20)
    shapes = {path: spec["shape"] for path, spec in ops._specs(band["args"])}
    assert shapes == {"logits": [10, 100], "seqLens": [10], "indices": [10, 4]}
    assert band["args"]["numRows"] == 10 and band["band"] == (10, 25)
    assert ops._pass_rows(band) == 25 == ops._pass_rows(leaf)
    assert leaf["args"]["numRows"] == 25  # the leaf's own call as it was
    band = ops._band_op(_scorer(25, 100), 20, 25)
    shapes = {path: spec["shape"] for path, spec in ops._specs(band["args"])}
    assert shapes["out_logits"] == [5, 100] and shapes["kv_indices"] == [5, 12]
    assert band["args"]["max_model_len"] == 100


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


@pytest.fixture(scope="module")
def rehearsed(tmp_path_factory, model_dir):  # noqa: F811
    """`measure ops` rehearsed off the card on the prefill traced under the
    budget, under it too: its record of each leaf of the scorer and the top-k
    (`v41_ops_rehearsal.py`)."""
    key = f"{SHAPE} -- {CELL_A}", "gfx950", PRELUDE
    [(done, root)] = traced(tmp_path_factory, key)
    assert done.returncode == 0, done.stderr[-4000:]
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(model_dir / name, root / "model" / name)
    argv = ["--arch", "gfx950", *SHAPE.split(), "--context", CONTEXT]
    argv += ["--llc-mib", "256", "--store", root / "store", "--", "--model"]
    argv += [root / "model", "-tp", "4", *CELL_A.split(), "--enforce-eager"]
    argv += ["--level", "0"]

    def rehearse(i, op):
        return _run(HARNESS, root / f"rehearsal{i}.json", "--only", op, *argv)

    with pytest.MonkeyPatch.context() as env, ThreadPoolExecutor(2) as pool:
        env.setenv(BUDGET, "4")
        return [r for got in pool.map(rehearse, range(2), PLANES) for r in got]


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
