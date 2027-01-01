# SPDX-License-Identifier: MIT
"""The DP group's `all_gatherv` on RCCL and every `reduce_scatterv` price from
the family of their split's rest, the rows the ranks but one send where the
others send within a row of each other: at one G, one rank holding all and a
spread split each from their own points; a split that sets no rank apart, a
rest no point holds and a list fitted before the key decline by name; aiter's
gather keeps its bytes. A step's split is every rank's rows its gather sends,
as ATOM's DP sync settles them: a projected step's, a DP dummy's priced as its
prefilling peer's, a recorded step's read off every rank's line, and those
`compass run --coverage` and `compass measure ops --coverage` read.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_backend_step_linear_fit import _engine_file, traced
from test_work import SPEC

from atom.utils.forward_context import ForwardMode
from atom.utils.region_graph import TokenGraph
from compass.cost.provenance import Refusal
from compass.cost.records import RUN_JSON, STEPS
from compass.engines.atom.bench import ops as bench
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.runner import projection
from compass.pricing.op.capture.peers import split
from compass.pricing.op.fit import ops
from compass.pricing.op.op_graph import OpGraphBackend
from compass.pricing.step.step_labels import label_run

GATHER, SCATTER = bench.DP_GROUP
DP = 4
#: A row's bf16 columns, 2048 bytes: aiter gathers while the largest rank
#: sends at most 2 MiB a rank times four ranks, 4096 rows.
WIDTH = 1024
#: RCCL's points, each its split and its gather's and its reduce-scatter's
#: cold ns: one rank holding all at G 8000 and 16000, and a spread split at
#: G 8000, whose gather takes twice and reduce-scatter 0.8 times as long.
MEASURED = [
    ((7997, 1, 1, 1), 3e5, 4e5),
    ((15997, 1, 1, 1), 5e5, 8e5),
    ((5000, 1000, 1000, 1000), 6e5, 3.2e5),
]
#: A bound no collective's price reads.
AT = ("prefill", 1, 1, None, 0, 0)
#: An eager run's engine file: it records no prefill token-graph bucket.
EAGER = {"data_parallel_size": DP, "prefill_buckets": [], "enable_tbo": False}
#: Why a split that sets no rank apart declines.
UNSTATED = "sets no rank apart from others within a row of each other"


def _exchange(op, sizes):
    """ATOM's DP gather or reduce-scatter of `sizes`, each rank's rows, this
    rank's first: a gather's `x` its rows and output every rank's, a
    reduce-scatter's the other way round."""
    own, every = sizes[0], sum(sizes)
    rows, out = (own, every) if op == GATHER else (every, own)
    x = {"shape": [rows, WIDTH], "stride": [WIDTH, 1], "dtype": "torch.bfloat16"}
    x |= {"role": "activation"}
    args = {"x": [x] if op == GATHER else x, "sizes": list(sizes)}
    return {"op": op, "kind": "opaque_leaf", "args": args, "out": [[out, WIDTH]]}


def _points(op, measured=MEASURED, kernel="nccl"):
    """`measure ops`' points of `op` at each of `measured`."""
    column = 1 if op == GATHER else 2
    return [
        {"shape": f"prefill T={m[0][0]} B=1 G={sum(m[0])}", "context": 0, "op": op}
        | {"leaf": bench.signature(_exchange(op, m[0])), "cold_ns": m[column]}
        | {"exchange": bench.exchange(_exchange(op, m[0])), "kernels": [kernel]}
        for m in measured
    ]


def _params(*kinds):
    params = ops.fit([p for op in kinds for p in _points(op)])
    ops.held_out(params)
    return params


def _graph(phase, tokens, seqs, output, gathered=None, **_):
    """A step's gather and reduce-scatter as the capture states them at
    `gathered` rows: this rank's `tokens` first, its peers the rest evenly."""
    sizes = split(gathered, tokens, DP)
    return {"seq": [_exchange(GATHER, sizes), _exchange(SCATTER, sizes)]}


def _backend():
    listed = ops.PriceList(_params(GATHER, SCATTER))
    return OpGraphBackend(SPEC, _graph, kv="bf16", dp=DP, price_list=listed)


@pytest.mark.parametrize("op", [GATHER, SCATTER], ids=["gather", "scatter"])
def test_at_one_g_one_rank_s_line_and_a_spread_split_price_from_their_own_points(op):
    listed = ops.PriceList(_params(op))
    ns = {m[0]: m[1 if op == GATHER else 2] for m in MEASURED}

    def priced(sizes):
        return listed.price((_exchange(op, sizes), AT, None)).seconds

    one, spread = (7997, 1, 1, 1), (5000, 1000, 1000, 1000)
    assert priced(one) == pytest.approx(ns[one] * 1e-9)
    assert priced(spread) == pytest.approx(ns[spread] * 1e-9)
    # G 12000 on one rank's line, between its points at 8000 and 16000
    middle = (ns[one] + ns[15997, 1, 1, 1]) / 2
    assert priced((11997, 1, 1, 1)) == pytest.approx(middle * 1e-9)


@pytest.mark.parametrize("op", [GATHER, SCATTER], ids=["gather", "scatter"])
def test_a_split_no_point_states_declines_naming_its_rows_or_its_rest(op):
    listed = ops.PriceList(_params(op))

    unstated = listed.price((_exchange(op, (6000, 4000, 1, 1)), AT, None))
    unmeasured = listed.price((_exchange(op, (6000, 2000, 2000, 2000)), AT, None))

    assert unstated.reason == f"{op}: its split [6000, 4000, 1, 1] {UNSTATED}"
    assert unmeasured.reason == f"{op}: no point of its split's rest 6000 was measured"


def test_a_list_fitted_before_the_key_declines_a_keyed_leaf_and_aiter_keeps_bytes():
    evens = [((2000,) * 4, 1e5, 1e5), ((4000,) * 4, 2e5, 2e5)]
    points = _points(GATHER) + _points(SCATTER)
    params = ops.fit(points + _points(GATHER, evens, "aiter_allgatherv"))
    ops.held_out(params)
    # aiter's gather at G 12000, its largest rank under 4096 rows: its bytes'
    aiter = _exchange(GATHER, (3500, 2834, 2833, 2833))
    assert ops.PriceList(params).price((aiter, AT, None)).seconds == pytest.approx(
        1.5e-4
    )
    del params["split_rest"]
    old = ops.PriceList(params)

    why = "the price list keys it by no split of its rows; refit it"
    for op in (GATHER, SCATTER):
        got = old.price((_exchange(op, (7997, 1, 1, 1)), AT, None))
        assert isinstance(got, Refusal) and got.reason == f"{op}: {why}"
    assert old.price((aiter, AT, None)).seconds == pytest.approx(1.5e-4)


def _decided(monkeypatch, own, rank, eager=True, tbo=False, refused=False):
    """Rank `rank`'s view of a step whose ranks schedule `own` tokens, one
    prefill each or none, as `projection.batch_view` builds it from the
    `ForwardMode` ATOM's `decide` settles, the DP sync's all-gather answered
    with each peer's row; with `refused`, each rank's attention refusing the
    step a graph."""
    fields = 9 if tbo else 5

    def all_gather(gathered, local, group=None):
        for r, slot in enumerate(gathered):
            row = [own[r], int(own[r] > 0), int(own[r] > 0)] + [0] * (fields - 3)
            slot.copy_(local if r == rank else torch.tensor(row, dtype=torch.int32))

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    n, held = own[rank], int(own[rank] > 0)
    batch = SimpleNamespace(
        has_prefill=bool(n),
        total_tokens_num=n,
        total_seqs_num=held,
        total_seqs_num_prefill=held,
        num_scheduled_tokens=np.array([n] * held, dtype=np.int32),
        context_lens=np.array([n] * held, dtype=np.int32),
        is_dummy_run=False,
        produces_output=lambda: bool(n),
        final_prefill_requests=lambda: held,
        num_spec_step=0,
    )
    settled = np.zeros(DP, dtype=np.int32)
    mode = ForwardMode.decide(
        batch=batch,
        dp_size=DP,
        dp_group=None,
        enforce_eager=eager,
        step_needs_eager=refused,
        capture_sizes=np.array([1, 2, 4], dtype=np.int32),
        is_block_drafter=False,
        tbo_on=tbo,
        local_tbo=(False, False, 0, 0),
        max_seqlen_q=1,
        running_tokens_per_dp_rank=settled,
    )
    parallel = SimpleNamespace(data_parallel_size=DP, data_parallel_rank=rank)
    runner = SimpleNamespace(
        config=SimpleNamespace(parallel_config=parallel),
        running_tokens_per_dp_rank=settled,
    )
    return projection.batch_view(batch, mode, runner)


def test_a_dp_dummy_s_projected_step_prices_its_gathers_as_its_prefilling_peer(
    monkeypatch,
):
    # rank 1 prefills 7997 tokens beside three idle ranks: each sends a row
    backend, own = _backend(), (0, 7997, 0, 0)

    dummy, peer = (backend.price(_decided(monkeypatch, own, r)) for r in (0, 1))

    # both at one rank's point at G 8000: 3e5 ns gathering, 4e5 scattering
    assert [dummy.seconds, peer.seconds] == pytest.approx([7e-4, 7e-4])


@pytest.mark.parametrize(
    "own, eager, tbo, refused, rows",
    [
        ((0, 7997, 0, 0), True, False, False, (1, 7997, 1, 1)),
        ((2444, 1897, 0, 0), True, False, False, (2444, 1897, 1, 1)),
        ((0, 7997, 0, 0), True, True, False, (2, 7997, 2, 2)),
        ((0, 3000, 0, 0), False, False, False, (4096,) * 4),
        ((0, 5000, 0, 0), False, False, False, (1, 5000, 1, 1)),
        ((0, 3000, 0, 0), False, False, True, (1, 3000, 1, 1)),
    ],
    ids=[
        "idle-row",
        "two-prefilling",
        "idle-under-tbo",
        "token-graph",
        "past-the-largest-bucket",
        "graph-refused",
    ],
)
def test_a_recorded_step_s_rows_are_those_atom_s_dp_sync_settles(
    monkeypatch, own, eager, tbo, refused, rows
):
    from compass.cost.records import group_rows

    monkeypatch.setattr(TokenGraph, "captured_sizes", lambda phase=None: (1024, 4096))
    lines = [
        [{"step": 0, "is_dummy_run": not n, "rows": [[n or 1, n or 1, False]]}]
        for n in own
    ]
    for (line,) in lines if refused else ():
        line["group_needs_eager"] = True
    # an eager run records no token graph
    buckets = [] if eager else [1024, 4096]

    projected = {
        _decided(monkeypatch, own, r, eager, tbo, refused).group_rows for r in range(DP)
    }

    assert projected == {rows}
    assert group_rows(lines, buckets, tbo) == {0: rows}


def _lines(steps, rank):
    """Rank `rank`'s record lines of `steps`, each every rank's tokens, one
    prefill each, a rank with none running a DP dummy of one row."""
    out, t = [], 0
    for i, own in enumerate(steps):
        n = own[rank]
        line = {"step": i, "dp_rank": rank, "is_dummy_run": not n}
        line |= {"produces_output": True, "rung": None, "named": []}
        line |= {"rows": [[n or 1, n or 1, False]], "batch": [[i, n or 1, n or 1]]}
        line |= {"moe_rows": sum(own), "moe_tokens": sum(own)}
        line |= {"t_enter_ns": t, "t_launch_ns": [t, t], "t_recv_ns": [t, t]}
        line |= {"d_busy_ns": 1_000_000, "t_exit_ns": t + 1_000_000}
        out.append(traced(line))
        t += 2_000_000
    return out


def _recorded(path, steps, engine=EAGER, key=None):
    """A record directory of `steps` on `DP` ranks, each rank's lines
    (`_lines`) beside the engine file they ran under, an eager one by default,
    and the host key `key` where given."""
    (path / STEPS).mkdir(parents=True)
    (path / RUN_JSON).write_text("{}")
    paths = []
    for rank in range(DP):
        record = path / STEPS / f"dp{rank}.jsonl"
        record.write_text("".join(json.dumps(x) + "\n" for x in _lines(steps, rank)))
        _engine_file(record, engine)
        if key is not None:
            record.with_suffix(".key.json").write_text(json.dumps(key))
        paths.append(record)
    return paths


@pytest.mark.parametrize("keyed", [True, False], ids=["in-its-host-key", "nowhere"])
def test_a_record_older_than_its_engine_file_s_buckets_reads_them_or_declines(
    tmp_path, keyed
):
    # one rank prefills 3000 tokens; its engine file states no buckets
    graphs = {"architecture": None, "token": {"prefill": [1024, 4096]}}
    key = {"engine": {"launch_graphs": graphs}} if keyed else None
    engine = {"data_parallel_size": DP, "enable_tbo": False}
    paths = _recorded(tmp_path, [(3000, 0, 0, 0)], engine, key)

    [sample] = label_run([str(p) for p in paths])[0][0]

    if keyed:  # every rank replays the 4096-row bucket
        assert sample.view.group_rows == (4096,) * 4
        return
    assert sample.view.group_rows == ()
    cost = _backend().price(sample.view)
    why = "its record states no prefill token-graph bucket, so not the rows its ranks sent"
    reasons = {r.reason for t in cost.terms for r in t.refusals}
    assert {f"{op}: {why}" for op in (GATHER, SCATTER)} <= reasons


def test_a_recorded_dp_step_prices_its_gathers_at_the_rows_its_ranks_sent(tmp_path):
    paths = _recorded(tmp_path, [(7997, 0, 0, 0), (11997, 0, 0, 0)])

    samples = label_run([str(p) for p in paths])[0][0]

    # G 8000 on its points; G 12000 halfway along one rank's line
    priced = [_backend().price(s.view).seconds for s in samples]
    assert priced == pytest.approx([7e-4, 1e-3])
    assert [s.view.group_rows for s in samples] == [(7997, 1, 1, 1), (11997, 1, 1, 1)]


def test_compass_run_coverage_counts_a_stated_split_covered_where_it_is_measured(
    tmp_path,
):
    _recorded(tmp_path, [(7997, 0, 0, 0), (6000, 4000, 0, 0)])
    steps = drive_run._steps(
        str(tmp_path), None, dict.fromkeys(drive_run.SHAPING), False
    )

    report = drive_run.op_coverage(_backend(), steps)

    # step 1's two prefilling ranks set none apart
    assert (report["steps"], report["covered"]) == (3, 1)
    whys = {w for kind in report["left out, by leaf kind"].values() for w in kind}
    assert whys == {f"its split [#, #, #, #] {UNSTATED}"}


def test_measure_ops_coverage_counts_a_stated_split_covered_where_it_is_measured(
    tmp_path, monkeypatch
):
    _recorded(tmp_path, [(7997, 0, 0, 0)])

    def graph(store, config, shape, *_, **__):
        return {
            "region": _graph(
                shape.phase, shape.tokens, shape.seqs, True, shape.gathered
            )
        }

    monkeypatch.setattr(bench, "graph", graph)
    config = SimpleNamespace(
        enable_tbo=False, enable_tbo_decode=False, speculative_config=None
    )
    records = _points(GATHER) + _points(SCATTER)

    report = bench.coverage(None, None, config, [str(tmp_path)], records, "gfx942")

    # the prefilling rank and its three dummies, each at the group's rows
    assert report["by phase"] == {"prefill": {"steps": 4, "covered": 4}}
