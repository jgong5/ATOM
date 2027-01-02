# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass run --op-graph --coverage`: the steps a price list covers, by phase
and by leaf kind, over the records `test_drive_run_step_grid` drives.
"""

import json
from types import SimpleNamespace

import pytest
from test_bench_ops_real_rows import _Asked
from test_capture_v4_pro import CONFIG as V4_PRO
from test_drive_run import (
    IDENTITY,
    flags,
    plant,
    unstarted,
)
from test_drive_run_step_grid import recorded
from test_drive_runfile_measured import published
from test_drive_runfile_op_graph import price_list_key
from test_memory_readings import DOCUMENT
from test_op_graph import BENT, GEMM, HEAD, g, listed, pt
from test_op_work_v4 import MORI
from test_run_step_grid import deployment
from test_step_grid_plan import (
    ENGINE,
    LADDER,
    MIXED,
    SHORT,
)
from test_work import SPEC

from compass.core.clock import RefusalTally
from compass.cost.artifacts import Kind
from compass.cost.cost import CostTerm
from compass.cost.provenance import Method, Provenance
from compass.cost.records import RUN_JSON, STEPS
from compass.cost.resolver import CostSource
from compass.cost.work import Work
from compass.engines.atom import run as compass_run
from compass.engines.atom.capture.forward import Shape, structure
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.drive import serve
from compass.engines.atom.validate import bound
from compass.pricing.op import op_graph
from compass.pricing.op.capture import population_shapes
from compass.pricing.op.op_graph import LISTED, OpGraphBackend


def step_line(*rows, rung=None):
    """A step-record line of `rows`, each ``(query, context, decode)``."""
    return {"rows": [list(r) for r in rows], "rung": rung, "produces_output": True}


def decode_gemm(phase, *shape):
    """A decode step's graph, one GEMM; a prefill has none."""
    return {"seq": [g(2, 64, 64)]} if phase == "decode" else None


def test_op_coverage_counts_covered_steps_by_phase_and_why_each_kind_left_one_out():
    backend = OpGraphBackend(SPEC, decode_gemm, kv="bf16", price_list=BENT)
    steps = [
        step_line(*[(1, 2000, True)] * 2, rung=2),  # on a measured point
        step_line(*[(1, 1500, True)] * 2, rung=2),  # along the line the fit declined
        step_line(*[(1, 1000, True)] * 4, rung=4),  # past the measured widths
        step_line((8, 8, False)),  # no graph at its shape
    ]

    report = drive_run.op_coverage(backend, [(str(i), s) for i, s in enumerate(steps)])

    assert report == {
        "steps": 4,
        "covered": 1,
        "share": 0.25,
        "by phase": {
            "decode": {"steps": 3, "covered": 1},
            "prefill": {"steps": 1, "covered": 0},
        },
        "left out, by leaf kind": {
            GEMM: {
                "the fit declined context at B = #: context = # reads +#% off its "
                "neighbours": 1,
                "B = # is outside the measured # to #": 1,
            },
            "step refused": {
                "no op_graph holds a prefill step of # tokens over # sequences; "
                "compass trace ops captures one": 1
            },
        },
    }


def test_op_coverage_counts_a_step_once_per_kind_however_many_whys_it_has():
    def two_gemms(phase, *shape):
        return {"seq": [g(2, 64, 64), g(2, 128, 64)]}

    backend = OpGraphBackend(SPEC, two_gemms, kv="bf16", price_list=BENT)
    step = step_line(*[(1, 1500, True)] * 2, rung=2)

    report = drive_run.op_coverage(backend, [("0", step)])

    assert report["left out, by leaf kind"] == {
        GEMM: {"no point of its signature was measured": 1}
    }


def op_graph_run(tmp_path, monkeypatch, steps, price_list):
    """Serve from the planted server, which writes the record `steps`, with
    ATOM's arguments resolving the deployment `bundle` does and the store
    holding `price_list`'s params at its run's key when one is given, each
    graph `decode_gemm`."""
    bounds = {k: ENGINE[k] for k in ("max_num_seqs", "max_num_batched_tokens")}
    r = deployment(tmp_path, **bounds, capture_sizes=LADDER)
    monkeypatch.setattr(drive_run, "_config", lambda atom_args, arch=None: r.config)
    monkeypatch.setattr(compass_run, "_op_graphs", lambda *args, **kw: decode_gemm)
    if price_list:
        key = price_list_key(tmp_path)
        published(tmp_path, r, Kind.PRICE_LIST, key, price_list.params)
    (tmp_path / "authority").mkdir()
    summary = tmp_path / "authority" / compass_run.SUMMARY_FILE
    summary.write_text(json.dumps({"schedule": {"refusals": RefusalTally().record()}}))
    plant(tmp_path, monkeypatch, steps, summary)


def test_an_op_graph_run_records_its_price_list_s_coverage_in_run_json(
    tmp_path, monkeypatch
):
    directory = recorded(tmp_path, monkeypatch, MIXED)
    lines = [json.loads(x) for x in (directory / "steps/dp0.jsonl").open()]
    lines = [line for line in lines if not line["is_dummy_run"]]
    decode = [line for line in lines if all(row[2] for row in line["rows"])]
    # The GEMM measured at each decode step's width and longest row.
    widths = {
        (line["rung"] or len(line["rows"]), max(row[1] for row in line["rows"]))
        for line in decode
    }
    points = [pt(g(2, 64, 64), f"decode B={b}", 1e3, c) for b, c in widths]
    op_graph_run(tmp_path, monkeypatch, directory / STEPS, listed(*points))

    drive_run.main(flags(tmp_path, "--op-graph", "--coverage", str(directory)))

    coverage = json.loads((tmp_path / "out" / RUN_JSON).read_text())["coverage"]
    left_out = coverage.pop("left out, by leaf kind")
    prefill = len(lines) - len(decode)
    assert 0 < len(decode) < len(lines)
    assert coverage == {
        "inputs": [str(directory)],
        "steps": len(lines),
        "covered": len(decode),
        "share": len(decode) / len(lines),
        "by phase": {
            "decode": {"steps": len(decode), "covered": len(decode)},
            "prefill": {"steps": prefill, "covered": 0},
        },
    }
    assert left_out.keys() == {"step refused"}
    assert sum(left_out["step refused"].values()) == prefill


def test_coverage_of_an_op_graph_run_with_no_price_list_refuses_before_any_server(
    tmp_path, monkeypatch
):
    directory = recorded(tmp_path, monkeypatch, SHORT)
    op_graph_run(tmp_path, monkeypatch, directory / STEPS, None)
    monkeypatch.setattr(serve, "serve", unstarted)

    with pytest.raises(ValueError, match="^--coverage: the store holds no price_list"):
        drive_run.main(flags(tmp_path, "--op-graph", "--coverage", str(directory)))


class Asked(CostSource):
    """A price list that prices every leaf, keeping the kinds it was asked for."""

    name = LISTED

    def __init__(self):
        self.kinds = set()

    def price(self, request):
        self.kinds.add(kind := request[0]["op"])
        return CostTerm(f"op.{kind}", 1e-6, Provenance(Method.MEASURED))


def test_coverage_of_a_v4_pro_ep8_run_asks_its_price_list_at_atom_s_ep_width(
    tmp_path, monkeypatch
):
    # The nightly DPA-TP8 EP8 deployment, its server's own flags among ATOM's
    # arguments. ATOM's MoE spans its eight DP ranks, as `compass run` reads
    # off the model it builds.
    (tmp_path / "v4").mkdir()
    (tmp_path / "v4" / "config.json").write_bytes(V4_PRO.read_bytes())
    atom = ["--model", str(tmp_path / "v4"), "-tp", "8", "--kv_cache_dtype", "fp8"]
    atom += ["--enable-dp-attention", "--enable-expert-parallel"]
    atom += ["--server-port", "8000"]
    directory = recorded(tmp_path, monkeypatch, SHORT)
    bounds = {k: ENGINE[k] for k in ("max_num_seqs", "max_num_batched_tokens")}
    r = deployment(
        tmp_path, **bounds, capture_sizes=LADDER, enable_expert_parallel=True
    )
    monkeypatch.setattr(drive_run, "_config", lambda atom_args, arch=None: r.config)
    kinds = ("aiter.fused_moe_.default", MORI + "dispatch", MORI + "combine")
    region = {"seq": [{"op": kind, "args": {}} for kind in kinds]}
    monkeypatch.setattr(compass_run, "_op_graphs", lambda *a, **kw: lambda *s: region)
    asked = Asked()
    monkeypatch.setattr(compass_run, "_price_list", lambda *args: asked)
    widths = set()

    def work(leaf, view, tp, kv, ep):
        widths.add((leaf["op"], ep))
        return Work()

    monkeypatch.setattr(op_graph, "work", work)
    run = {"store": str(tmp_path / "store"), "machine": DOCUMENT}
    run |= {compass_run.OP_GRAPH: True, compass_run.PRICE_LIST: {}}

    report = drive_run.check([str(directory)], run, atom)

    assert report["covered"] == report["steps"] > 0
    assert asked.kinds == set(kinds)
    assert widths == {(kind, 8) for kind in kinds}


@pytest.mark.parametrize("layout", [["-tp", "8"], ["-tp", "4", "-dp", "2"]])
def test_coverage_of_a_v4_pro_dpa_run_reads_graphs_at_the_widths_its_ranks_run(
    tmp_path, monkeypatch, layout
):
    # The nightly DPA-TP8 EP8 deployment, and a DP 2 x TP 4 one of the same
    # eight ranks. Its record states each rank's TP 1, as `CoreManager`
    # rewrites it; ATOM's MoE spans all eight.
    (tmp_path / "v4").mkdir()
    (tmp_path / "v4" / "config.json").write_bytes(V4_PRO.read_bytes())
    atom = ["--model", str(tmp_path / "v4"), *layout, "--kv_cache_dtype", "fp8"]
    atom += ["--index-cache-dtype", "fp4"]  # what V4 resolves on gfx950
    atom += ["--enable-dp-attention", "--enable-expert-parallel"]
    atom += ["--max-num-seqs", "8", "--max-num-batched-tokens", "64"]
    atom += ["--max-model-len", "2048", "--cudagraph-capture-sizes", str(LADDER)]
    directory = recorded(tmp_path, monkeypatch, SHORT)
    kinds = ("aiter.fused_moe_.default", MORI + "dispatch", MORI + "combine")
    region = {"seq": [{"op": kind, "args": {}} for kind in kinds]}
    structures = []

    def graphs(root, config, arch, env=None):
        structures.append(structure(config, "decode", True, arch))
        return lambda *shape: region

    monkeypatch.setattr(compass_run, "_op_graphs", graphs)
    asked = Asked()
    monkeypatch.setattr(compass_run, "_price_list", lambda *args: asked)
    widths = set()

    def work(leaf, view, tp, kv, ep):
        widths.add((leaf["op"], tp, ep))
        return Work()

    monkeypatch.setattr(op_graph, "work", work)
    run = {"store": str(tmp_path / "store"), "machine": DOCUMENT}
    run |= {compass_run.OP_GRAPH: True, compass_run.PRICE_LIST: {}}

    report = drive_run.check([str(directory)], run, atom)

    assert report["covered"] == report["steps"] > 0
    assert asked.kinds == set(kinds)
    assert widths == {(kind, 1, 8) for kind in kinds}
    assert [s.endswith(" tp=1 dp=8 ep=8 decode eager") for s in structures] == [True]


#: Each rank's lines, each its rows, the rows its MoE gathers and whether it is
#: a dummy run. At step 0 each of two DP ranks prefills 9000 tokens, past the
#: 8192-token bar the test sets, so the group splits it, each rank at its token
#: midpoint. At step 1 rank 1 runs a dummy decode, which cannot split, so rank 0
#: runs whole.
FIRST, SECOND = [6000, 6000, False], [3000, 3000, False]


GROUP = [
    [([FIRST, SECOND], 18000, False), ([[9000, 9000, False]], 9001, False)],
    [([SECOND, FIRST], 18000, False), ([[1, 1, True]], 9001, True)],
]


#: One rank prefilling as much: no peer vetoes its split.
ALONE = [[([FIRST, SECOND], None, False)]]


#: Each of two ranks decoding 3 rows, padded to 4, which `--enable-tbo all` splits.
DECODES = [[([[1, 900, True]] * 3, 8, False)]] * 2
SPLIT = {"target_bs": 4, "tbo_tokens": [[2, 2], [2, 2]]}


@pytest.mark.parametrize(
    "ranks,stated",
    [(GROUP, {}), (ALONE, {}), (DECODES, SPLIT)],
    ids=["group", "one-rank", "decodes"],
)
def test_coverage_under_tbo_reads_a_step_its_dp_group_split_as_its_micro_batches(
    tmp_path, monkeypatch, ranks, stated
):
    # The store holds the graphs `trace ops --population` traces from the
    # record, all priced.
    monkeypatch.setenv("ATOM_TBO_PREFILL_MIN_TOKENS", "8192")
    directory = tmp_path / "record"
    (directory / STEPS).mkdir(parents=True)
    (directory / RUN_JSON).write_text(json.dumps(IDENTITY))
    for rank, steps in enumerate(ranks):
        lines = [
            {"step": n, "dp_rank": rank, "is_dummy_run": dummy, "rows": rows}
            | {"rung": None, "produces_output": True}
            | stated
            | ({} if gathered is None else {"moe_rows": gathered})
            for n, (rows, gathered, dummy) in enumerate(steps)
        ]
        path = directory / STEPS / f"dp{rank}.jsonl"
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        engine = ENGINE | {"tensor_parallel_size": 1}
        path.with_suffix(".engine.json").write_text(json.dumps(engine))
    bounds = {k: ENGINE[k] for k in ("max_num_seqs", "max_num_batched_tokens")}
    dp = SimpleNamespace(data_parallel_size=len(ranks), data_parallel_rank=0)
    tbo = {"enable_tbo": True, "enable_tbo_decode": True}
    r = deployment(tmp_path, **bounds, **tbo, capture_sizes=LADDER, parallel_config=dp)
    monkeypatch.setattr(drive_run, "_config", lambda atom_args, arch=None: r.config)
    traced = set(population_shapes([str(directory)], tbo=True, tbo_decode=True))

    def graph(phase, t, seqs, output, gathered=None, micro_batch=False, width=None):
        shape = Shape(phase, t, seqs, gathered, width, micro_batch)
        if shape.at(len(ranks)) in traced:
            return {"seq": [g(t, 64, 64), HEAD, g(t, 64, 64)]}

    monkeypatch.setattr(compass_run, "_op_graphs", lambda *args, **kw: graph)
    monkeypatch.setattr(compass_run, "_price_list", lambda *args: Asked())
    run = {"store": str(tmp_path / "store"), "machine": DOCUMENT}
    run |= {compass_run.OP_GRAPH: True, compass_run.PRICE_LIST: {}}

    report = drive_run.check([str(directory)], run, ["--model", str(tmp_path)])

    served = sum(not dummy for steps in ranks for *_, dummy in steps)
    assert report["left out, by leaf kind"] == {}
    phase = "decode" if stated else "prefill"
    assert report["by phase"] == {phase: {"steps": served, "covered": served}}


def test_coverage_under_tbo_reads_one_rank_s_split_step_as_split(tmp_path):
    # ALONE's 9000 tokens clear the default 8192-token bar; no peer vetoes it.
    steps = tmp_path / STEPS
    steps.mkdir()
    (tmp_path / RUN_JSON).write_text(json.dumps(IDENTITY))
    rows, _, _ = ALONE[0][0]
    line = {"step": 0, "dp_rank": 0, "is_dummy_run": False, "rows": rows}
    (steps / "dp0.jsonl").write_text(json.dumps(line) + "\n")
    (steps / "dp0.engine.json").write_text("{}")
    here = dict.fromkeys(drive_run.SHAPING)

    [(_, read)] = drive_run._steps(str(tmp_path), None, here, tbo=True)

    assert read["tbo_tokens"] == ((4500,), (4500,))


DECODE = step_line(*DECODES[0][0][0]) | {"target_bs": 4}
PAIR = step_line(*[(1, 900, True)] * 2)


@pytest.mark.parametrize(
    "ranks,tbo_decode,engine,split",
    [
        ([DECODE | SPLIT] * 2, True, {}, ((2, 2), (2, 2))),
        ([DECODE | SPLIT] * 2, False, {}, None),
        # Beside a prefilling rank no decode splits, nor does one of two rows.
        ([DECODE, step_line((9000, 9000, False))], True, {}, None),
        ([PAIR] * 2, True, {}, None),
        # Lines older than the field, and ones of `--enable-tbo prefill`.
        ([PAIR | {"target_bs": 4}] * 2, True, {}, ValueError),
        ([DECODE] * 2, True, {"enable_tbo_decode": False}, None),
        # The rank whose record lacks the step may have prefilled.
        ([DECODE, None], True, {}, None),
    ],
    ids=["split", "prefill-mode", "beside", "pair", "older", "ran-whole", "lacks"],
)
def test_coverage_and_the_bound_gate_take_a_decode_s_split_off_its_lines(
    tmp_path, ranks, tbo_decode, engine, split
):
    (tmp_path / STEPS).mkdir()
    (tmp_path / RUN_JSON).write_text(json.dumps(IDENTITY))
    line = {"step": 0, "is_dummy_run": False, "moe_rows": 8, "d_busy_ns": 10**6}
    for rank, own in enumerate(ranks):
        path = tmp_path / STEPS / f"dp{rank}.jsonl"
        path.write_text(json.dumps(line | own) if own else "")
        path.with_suffix(".engine.json").write_text(json.dumps(engine))
    here = dict.fromkeys(drive_run.SHAPING)

    def coverage():
        read = drive_run._steps(str(tmp_path), None, here, True, tbo_decode)
        return {own["tbo_tokens"] for _, own in read}

    def gate():
        views = [v for _, v, _ in bound.steps(tmp_path, True, tbo_decode=tbo_decode)]
        return {getattr(v, "micro_batch_tokens", None) for v in views}

    for reader in (coverage, gate):
        if split is ValueError:
            with pytest.raises(ValueError, match=f"{tmp_path}: .* no `tbo_tokens`"):
                reader()
        else:
            assert reader() == {split}


@pytest.mark.parametrize(
    "stated,asked",
    # The group's 5 real tokens; with each dummy's row, the two dummies' one;
    # none on an older line.
    [({"moe_tokens": 5}, 5), ({"moe_tokens": 7}, 6), ({}, None)],
    ids=["empty-dummies", "scheduled-dummies", "older"],
)
def test_coverage_asks_a_padded_dp_decode_at_its_real_rows_as_the_bound(
    tmp_path, stated, asked
):
    """Two ranks decode 2 and 3 rows at rung 4 beside two dummy forwards."""
    (tmp_path / STEPS).mkdir()
    (tmp_path / RUN_JSON).write_text(json.dumps(IDENTITY))
    for rank, n in enumerate((2, 3, 0, 0)):
        line = step_line(*[(1, 900, True)] * (n or 1), rung=4) | stated
        line |= {"step": 0, "dp_rank": rank, "is_dummy_run": not n}
        line |= {"moe_rows": 16, "d_busy_ns": 10**6}
        path = tmp_path / STEPS / f"dp{rank}.jsonl"
        path.write_text(json.dumps(line) + "\n")
        path.with_suffix(".engine.json").write_text("{}")
    listed, by_bound = _Asked(), _Asked()
    graphs = {"kv": "bf16", "dp": 4}

    here = dict.fromkeys(drive_run.SHAPING)
    steps = drive_run._steps(str(tmp_path), None, here, tbo=False)
    drive_run.op_coverage(
        OpGraphBackend(SPEC, decode_gemm, price_list=listed, **graphs), steps
    )

    assert [b[6] for b in listed.bounds] == [asked] * 2
    if stated:
        backend = OpGraphBackend(SPEC, decode_gemm, price_list=by_bound, **graphs)
        for _, view, _ in bound.steps(tmp_path):
            backend.price(view)
        assert listed.bounds == by_bound.bounds


def test_coverage_of_one_rank_reads_no_dummies(tmp_path):
    (tmp_path / STEPS).mkdir()
    (tmp_path / RUN_JSON).write_text(json.dumps(IDENTITY))
    line = step_line((1, 900, True), rung=4) | {"step": 0, "is_dummy_run": False}
    (tmp_path / STEPS / "dp0.jsonl").write_text(json.dumps(line) + "\n")
    (tmp_path / STEPS / "dp0.engine.json").write_text("{}")
    here = dict.fromkeys(drive_run.SHAPING)

    [(_, read)] = drive_run._steps(str(tmp_path), None, here, tbo=False)

    assert (read["group_dummies"], read["empty_dummies"]) == (0, False)
