# SPDX-License-Identifier: MIT
"""A prefill MoE its DP group runs on pad rows: a replayed token graph at every
rank's bucket, a finishing prefill's decoder tail at `TAIL` rows a request of the
group's widest batch. `measure ops --real` times it at real rows of those, its
real rows' ids drawn at live reach and the rest routed to no expert; `fit ops`
keys those points apart and the price list reads such a step there, at its
gathered rows, and every other step as before."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from test_backend_step_labels import _pair
from test_bench_ops_moe import _expert_leaf, _pointed, _reaching
from test_dp_step_max import prefill as scheduled
from test_dp_step_max import runner
from test_op_graph_arch import config as model_config  # noqa: F401  a fixture
from test_op_work import leaf, t

from atom.utils.tbo.ubatching import sync_dp_metadata
from compass.cost.provenance import Refusal
from compass.engines.atom.bench import ops as bench
from compass.engines.atom.capture.forward import prefill
from compass.engines.atom.runner import projection
from compass.engines.atom.runner.projection import group_finals
from compass.pricing.op.fit import ops as fit_ops
from compass.pricing.op.op_graph import MOE, TAIL
from compass.pricing.step.step_labels import group_tails, label_run


def _moe(rows):
    """A fused MoE over the `rows` its DP group gathers, six experts a row."""
    ids = t([rows, 6], "torch.int32")
    return leaf(MOE, [[rows, 7]], hidden_states=t([rows, 7]), topk_ids=ids)


def _at(rows, shape, ns, context=None):
    """`measure ops`' point of `_moe(rows)` at `shape`."""
    point = {"shape": shape, "context": context, "op": MOE, "cold_ns": ns}
    return point | {"leaf": bench.signature(_moe(rows)), "kernels": ["k"]}


#: Every-row points, a microsecond a gathered row, flat over cached tokens; and
#: `--real` points at G 512 and 1024, 100 us and 0.2 us a real row.
ROWS = [_at(g, f"prefill T={g // 4} B=1 G={g}", 1e3 * g) for g in (256, 512, 2048)]
ROWS += [_at(1024, "prefill T=256 B=1 G=1024", 1024e3, c) for c in (None, 4096)]
ROWS += [_at(1024, "prefill T=256 B=2 G=1024", 2048e3)]  # it moves with its rows
#: Every-row points at the buckets 256 and 512, G at its default.
ROWS += [_at(4 * t, f"prefill T={t} B=1", 4e3 * t) for t in (256, 512)]
LIVE = [
    _at(g, f"prefill T={g // 4} B=1 G={g} R={r}", 100e3 + 200 * r)
    for g in (512, 1024)
    for r in (128, 256, g)
]


def _us(points, rows, t, g, group, finals=None, real=None, b=1):
    """The price, in us, of `_moe(rows)` at a prefill of `t` tokens over `b`
    rows whose group of four gathers `g` rows, each rank sending `group` rows;
    `real` the group's real gathered rows a replayed graph's bound states."""
    params = fit_ops.fit(points)
    fit_ops.held_out(params)
    bound = ("prefill", t, b, g, 0, 0, real, None, (), group, finals)
    got = fit_ops.PriceList(params).price((_moe(rows), bound, None))
    return got if isinstance(got, Refusal) else got.seconds * 1e6


def test_a_replayed_graph_s_moe_reads_its_live_points_at_its_bucket():
    # its recorded part at the bucket of 256: the 1024 rows four ranks' buckets
    # gather, 300 of them the group's real ones, on one row or two
    for b in (1, 2):
        assert _us(ROWS + LIVE, 1024, 256, None, (256,) * 4, real=300, b=b) == (
            pytest.approx(160)
        )
    # a list holding no --real point, one whose points stop below 4 x 512, and
    # a step's own rows: at every row
    assert _us(ROWS, 1024, 256, None, (256,) * 4, real=300) == pytest.approx(1024)
    assert _us(ROWS + LIVE, 2048, 512, None, (512,) * 4, real=300) == (
        pytest.approx(2048)
    )
    assert _us(ROWS + LIVE, 512, 128, 512, (128,) * 4) == pytest.approx(512)
    # a step at its own 300 rows whose group runs the bucket of 256, as a mixed
    # step's does: at the bucket's 1024 rows, its own 300 real
    assert _us(ROWS + LIVE, 300, 200, 300, (256,) * 4) == pytest.approx(160)


def test_a_finishing_tail_reads_128_real_rows_a_prompt_it_finishes():
    # two requests' tails on four ranks, one and then both finishing
    tail = 4 * TAIL * 2
    assert _us(ROWS + LIVE, tail, 300, 1100, (300,) * 4, 1) == pytest.approx(125.6)
    assert _us(ROWS + LIVE, tail, 300, 1100, (300,) * 4, 2) == pytest.approx(151.2)
    # the step's own rows at it are no tail
    assert _us(ROWS + LIVE, 1024, 256, 1024, (256,) * 4, 1) == pytest.approx(1024)


def test_live_points_are_a_family_apart_over_gathered_and_pad_rows():
    params = fit_ops.fit(ROWS + LIVE)
    dims = {(json.loads(n)[0], *f["dims"]) for n, f in params["families"].items()}
    # the every-row points move with their rows, the default-G ones apart;
    # the --real ones, at one B and context, read neither
    assert dims == {
        ("prefill", "B"),
        ("prefill G", "B", "G"),
        ("prefill G R", "G", "pad"),
    }


def test_real_points_move_neither_a_kind_s_context_nor_its_rows_line():
    # --real points that would read as context dependent and fill the rows line
    moved = [
        _at(
            n, f"prefill T={n // 4} B=1 G={n} R={r}", 100e3 + 200 * r + 5e4 * bool(c), c
        )
        for n in (512, 1536)
        for r in (128, n)
        for c in (None, 4096)
    ]
    plain, mixed = fit_ops.fit(ROWS), fit_ops.fit(ROWS + moved)

    def every_row(params):
        return {n: f["dims"] for n, f in params["families"].items() if " R" not in n}

    assert every_row(mixed) == every_row(plain)
    assert fit_ops.moe_lines(mixed["families"]) == fit_ops.moe_lines(plain["families"])


def test_group_tails_counts_the_prompts_the_group_finishes_at_each_step():
    line = {"is_dummy_run": False, "named": []}
    ranks = [
        [line | {"step": 3, "named": [["a"], ["b"]]}, line | {"step": 4}],
        [line | {"step": 3, "named": [["c"]]}, line | {"step": 5, "named": [["d"]]}],
    ]
    assert group_tails(ranks) == {3: 3, 5: 1}


def _synced(monkeypatch, tokens=300):
    """ATOM's DP sync of a prefill step on three ranks, rank i finishing i + 1
    prompts."""

    def gather(out, local, group=None):
        for i, row in enumerate(out):
            row.copy_(local)
            row[4] = i + 1

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    return sync_dp_metadata(
        dp_group=None,
        dp_size=3,
        scheduled_tokens=tokens,
        scheduled_bs=2,
        is_prefill=True,
        tbo_on=False,
        running_tokens_per_dp_rank=np.zeros(3),
        final_requests=1,
    )


def test_group_finals_sums_the_prompts_atom_s_dp_sync_gathers(monkeypatch):
    sync = _synced(monkeypatch)

    assert sync.max_final_requests_across_dp == 3 and group_finals(sync) == 6
    sync.max_final_requests_across_dp = 0
    assert group_finals(sync) is None


def test_a_real_prefill_point_draws_its_real_rows_at_live_reach(monkeypatch, tmp_path):
    stub, reach = _reaching(monkeypatch, tmp_path)
    stub.runner.config.parallel_config = SimpleNamespace(data_parallel_size=1)
    shape = prefill(8, 2)._replace(real=4)

    record, copies = _pointed(stub, shape, _expert_leaf(8))

    # EP on, as at P; off, a leaf takes no expert mask and draws there too
    assert record["reach"] == reach.digest == bench.at_reach(reach, shape, _moe(8))
    assert record["routing"]["reach"]["bin"] == [4, 8]
    for copy in copies:
        ids = copy["topk_ids"]
        assert (ids[4:] == -1).all() and (ids[:4] >= 0).all()
    # EP off, the table must state 1
    stub.runner.model[-1].use_ep = False
    with pytest.raises(ValueError, match="the reach table states ep 4, the run 1"):
        bench._reach(stub.runner, stub.moe)


def test_a_simulated_finishing_step_s_view_states_the_prompts_its_group_finishes(
    monkeypatch,
):
    batch = scheduled(8)
    mode = SimpleNamespace(
        sync=_synced(monkeypatch, tokens=8),
        is_prefill=True,
        tbo_collective_active=False,
        running_tokens_are_unified=True,
        running_tokens=8,
        use_cudagraph=False,
        running_bs=1,
    )

    view = projection.batch_view(batch, mode, runner(None, dp_size=3))

    assert view.group_tail and view.group_finals == 6
    # one rank's step states none
    assert projection.batch_view(batch, mode, runner(None)).group_finals is None


def test_a_recorded_finishing_step_s_view_states_the_prompts_its_group_finishes(
    tmp_path,
):
    records = _pair(tmp_path, ((3,), (2,)))[0]
    ranks = [[json.loads(x) | {"moe_rows": 1} for x in r.open()] for r in records]
    steps = [a["step"] for a, b in zip(*ranks) if not a["rows"][0][2]][:2]
    # at the first prefill step rank 0 finishes one prompt and rank 1 two
    for line, named in ((ranks[0][steps[0]], 1), (ranks[1][steps[0]], 2)):
        line["named"] = [[steps[0], "digest", f"req-{n}"] for n in range(named)]
    for r, lines in zip(records, ranks):
        r.write_text("".join(json.dumps(x) + "\n" for x in lines))

    (zero, _), _ = label_run(records)

    finals = {s.step: s.view.group_finals for s in zero}
    assert finals[steps[0]] == 3 and finals[steps[1]] is None


def test_a_real_point_times_its_shape_s_target_moe_on_its_group_s_rows(monkeypatch):
    gemm = leaf("aiter.gemm_a16w16.default", [[1024, 7]], A=t([1024, 7]))
    held = {
        "moe": (_moe(1024), []),
        "its rows alone": (_moe(256), []),
        "drafted": (_moe(1024) | {"drafted": True}, []),
        "gemm": (gemm, []),
    }
    monkeypatch.setattr(bench, "leaves_at", lambda *a, **k: dict(held))
    config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=4))
    shape = prefill(256, 1)._replace(real=300)

    got, context, found = bench.padded_moe(None, config, shape, 7)

    # its group's four ranks' 256 rows, G at its default, stated
    assert got == shape._replace(gathered=1024) and context == 7
    assert list(found) == ["moe"]


def test_measure_ops_real_times_each_prefill_shape_at_each_real_count(
    tmp_path, monkeypatch, model_config  # noqa: F811
):
    config = SimpleNamespace(**vars(model_config))
    config.pipeline_parallel_size = config.prefill_context_parallel_size = 1
    config.enable_dp_attention = False
    config.compilation_config = SimpleNamespace(level=0)
    monkeypatch.setattr(
        "compass.engines.atom.bench.measure.atom_config", lambda a: config
    )
    monkeypatch.setattr("compass.cost.node.hip_visible", lambda g: "0")
    monkeypatch.setattr(
        "compass.engines.atom.drive.gpu.quiet", lambda g, out: nullcontext()
    )
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    monkeypatch.setattr("compass.engines.atom.run.step_grid.keyed", lambda c: {})
    asked = []
    monkeypatch.setattr(
        bench, "leaves_at", lambda st, c, s, **k: asked.append(("all", s)) or {}
    )
    monkeypatch.setattr(
        bench, "padded_moe", lambda st, c, s, x: asked.append(("moe", s)) or (s, x, {})
    )
    monkeypatch.setattr(bench, "_reach_table", lambda: (_ for _ in ()).throw(EOFError))
    argv = ["--store", str(tmp_path / "store"), "--out", str(tmp_path / "out")]
    argv += ["--llc-mib", "256", "--gpu", "0", "--prefill", "256", "1"]
    atom_args = ["--", "--model", config.model, "--enforce-eager"]

    with pytest.raises(EOFError):  # every shape's leaves found, before timing
        bench.main([*argv, "--real", "300", "--real", "600", *atom_args])

    shape = prefill(256, 1)
    assert asked == [
        ("all", shape),
        ("moe", shape._replace(real=300)),
        ("moe", shape._replace(real=600)),
    ]
    with pytest.raises(ValueError, match="--real times a --prefill shape"):
        bench.main(
            [*argv, "--width", "4", "--context", "9", "--real", "300", *atom_args]
        )


def test_a_real_prefill_point_under_a_drafter_runs_its_real_rows_a_token_each(
    monkeypatch, tmp_path
):
    stub, _ = _reaching(monkeypatch, tmp_path)
    stub.runner.config.parallel_config = SimpleNamespace(data_parallel_size=1)
    op, shape = _expert_leaf(8), prefill(8, 2)._replace(real=4)
    rule = SimpleNamespace(block_size=16, drafts=1, batch=lambda v, b, s: (b, s))
    with (
        patch.object(bench, "_function", return_value=lambda **kwargs: None),
        patch.object(bench, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(bench, "_replay", return_value=[1.0] * bench.REPEATS),
    ):
        [record] = stub.point(rule, shape, 20, {bench.signature(op): (op, [{}])})

    # one rank's batch holds its 4 real rows of the 8 its MoE runs: a prefill
    # row verifies no draft, so it runs one token a row
    assert stub.real == (4, 1, 8)
    assert [row[0] for row in record["rows"]] == [2, 2]
