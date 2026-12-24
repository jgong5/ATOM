# SPDX-License-Identifier: MIT
"""An op-graph prefill-decode run whose sides run two layouts prices each side
from its own layout's price list.

DeepSeek-V4.1-Flash's 1P1D runs P at DEPA2 (two DP-attention ranks, expert
parallelism on) and D at DPA4 (four, off), so their `price_list` keys differ.
`runfile.prefill_decode` builds the run file `deploy.sh run` hands both sides,
each engine loads its list through `run._price_list`, `--coverage` reads it
through `drive.run.check`, and grading's warm-over-cold rows through
`validate._warm_over_cold`. Lists are published to a temporary store as `fit ops`
publishes them.
"""

import argparse
import json
from types import SimpleNamespace

import platforms
import pytest
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_bench_ops import _graph, _leaf, _t
from test_bench_ops_layout_keys import EP_OFF, EP_ON, FUSED
from test_bench_ops_plan import bench  # noqa: F401  a fixture
from test_drive_run import IDENTITY
from test_drive_runfile_measured import published
from test_drive_runfile_op_graph import price_list_key
from test_memory_readings import DOCUMENT
from test_op_graph import BENT, FLAT, g, listed, pt
from test_run_step_grid import deployment
from test_step_grid_plan import ENGINE, LADDER

from compass.cost.artifacts import Kind
from compass.cost.records import RUN_JSON, STEPS
from compass.engines.atom import run as compass_run
from compass.engines.atom.bench import ops
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.drive import runfile
from compass.engines.atom.run import PRICE_LIST
from compass.tools.validate.__main__ import _warm_over_cold

#: Each side's ATOM arguments past the model, and the layout its price list's
#: key states past the suite's (`price_list_key`).
SIDES = {
    "P": (
        ["-tp", "2", "--enable-dp-attention", "--enable-expert-parallel"],
        {"dp": 2, "enable_dp_attention": True, "enable_expert_parallel": True},
    ),
    "D": (
        ["-tp", "4", "--enable-dp-attention"],
        {"dp": 4, "enable_dp_attention": True},
    ),
}
#: A list that prices no leaf of `g(2, 64, 64)`: its GEMM has other weights.
OTHER = listed(
    *[
        pt(g(b, 32, 32), f"decode B={b}", ns, c)
        for b, ns in ((2, 5e3), (4, 7e3))
        for c in (100, 1000)
    ]
)


def sides(tmp_path) -> dict:
    """Each side's worker's runner, its config laid out as `CoreManager` lays
    it out, each TP rank a DP rank of TP 1."""
    bounds = {k: ENGINE[k] for k in ("max_num_seqs", "max_num_batched_tokens")}
    return {
        name: deployment(
            tmp_path,
            **bounds,
            capture_sizes=LADDER,
            parallel_config=SimpleNamespace(
                data_parallel_size=layout["dp"],
                data_parallel_rank=0,
                pipeline_parallel_rank=0,
            ),
            enable_dp_attention=True,
            enable_expert_parallel=layout.get("enable_expert_parallel", False),
        )
        for name, (_, layout) in SIDES.items()
    }


def stored(tmp_path, r, name, params):
    """`params` published as side `name`'s price list."""
    key = price_list_key(tmp_path, **SIDES[name][1])
    return published(tmp_path, r, Kind.PRICE_LIST, key, params)


def atom(tmp_path, name) -> list[str]:
    return ["--model", str(tmp_path), *SIDES[name][0]]


def pd_run(tmp_path, prefill="P", decode="D") -> dict:
    """`deploy.sh run --op-graph`'s run file of a `prefill` and a `decode` side."""
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)
    flags = ["--op-graph", *platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)]
    args = parser.parse_args([*flags, "--store", str(tmp_path / "store")])
    pair = atom(tmp_path, prefill), atom(tmp_path, decode)
    return runfile.prefill_decode(args, *pair, "intra_node")


def loaded(run, r) -> dict:
    """What each side's engine loads as its price list from `run`."""
    machine = compass_run._machine(run)
    return {n: compass_run._price_list(run, s.config, machine) for n, s in r.items()}


def test_two_layouts_name_both_lists_under_one_digest_and_each_side_loads_its_own(
    tmp_path,
):
    r = sides(tmp_path)
    entries = [
        stored(tmp_path, r[n], n, p.params) for n, p in (("P", FLAT), ("D", BENT))
    ]

    run, swapped = pd_run(tmp_path), pd_run(tmp_path, "D", "P")

    keys = [price_list_key(tmp_path, **SIDES[n][1]) for n in ("P", "D")]
    assert run[PRICE_LIST] == keys and swapped[PRICE_LIST] == keys[::-1]
    digest = run["backend"]["digest"]
    assert digest == swapped["backend"]["digest"]
    assert digest not in {e.digest for e in entries}
    assert len(run["backend"]["provenance"]["entries"]) == 2
    got = {n: listing.params for n, listing in loaded(run, r).items()}
    assert got == {"P": FLAT.params, "D": BENT.params}


@pytest.mark.parametrize("held,lacking", [("D", "P"), ("P", "D")])
def test_a_side_whose_list_the_store_lacks_prices_by_its_roofline(
    tmp_path, monkeypatch, held, lacking
):
    r = sides(tmp_path)
    entry = stored(tmp_path, r[held], held, FLAT.params)
    graph = {"seq": [g(2, 64, 64)]}
    monkeypatch.setattr(compass_run, "_op_graphs", lambda *a, **kw: lambda *s: graph)

    run = pd_run(tmp_path)

    assert run[PRICE_LIST] == [price_list_key(tmp_path, **SIDES[held][1])]
    assert run["backend"]["digest"] == entry.digest
    machine = compass_run._machine(run)
    backend = {n: compass_run.op_graph(run, s.config, machine) for n, s in r.items()}
    assert backend[held].resolver.sources[0].params == FLAT.params
    assert backend[lacking].resolver is None


def test_a_one_layout_pair_names_its_one_list_as_a_lone_server_does(tmp_path):
    r = sides(tmp_path)
    entry = stored(tmp_path, r["D"], "D", FLAT.params)

    run = pd_run(tmp_path, "D", "D")

    assert run[PRICE_LIST] == price_list_key(tmp_path, **SIDES["D"][1])
    assert run["backend"]["digest"] == entry.digest


def record(tmp_path):
    """A record of one decode step of two rows, which `g(2, 64, 64)` prices."""
    directory = tmp_path / "record"
    (directory / STEPS).mkdir(parents=True, exist_ok=True)
    (directory / RUN_JSON).write_text(json.dumps(IDENTITY))
    line = {"step": 0, "dp_rank": 0, "is_dummy_run": False, "rung": 2}
    line |= {"rows": [[1, 1000, True]] * 2, "produces_output": True}
    (directory / STEPS / "dp0.jsonl").write_text(json.dumps(line) + "\n")
    engine = ENGINE | {"tensor_parallel_size": 1}
    (directory / STEPS / "dp0.engine.json").write_text(json.dumps(engine))
    return str(directory)


def coverage(tmp_path, monkeypatch, run, r, name) -> dict:
    """`--coverage` of `record` at side `name`, under its ATOM arguments."""
    monkeypatch.setattr(drive_run, "_config", lambda *a, **kw: r[name].config)
    monkeypatch.setattr(drive_run, "_ep_width", lambda *a: SIDES[name][1]["dp"])
    graph = {"seq": [g(2, 64, 64)]}
    monkeypatch.setattr(compass_run, "_op_graphs", lambda *a, **kw: lambda *s: graph)
    return drive_run.check([record(tmp_path)], run, atom(tmp_path, name))


def test_coverage_reads_each_side_s_own_list(tmp_path, monkeypatch):
    r = sides(tmp_path)
    stored(tmp_path, r["P"], "P", OTHER.params)
    stored(tmp_path, r["D"], "D", FLAT.params)
    run = pd_run(tmp_path)

    covered = {n: coverage(tmp_path, monkeypatch, run, r, n)["covered"] for n in r}

    assert covered == {"P": 0, "D": 1}


def test_coverage_of_a_side_whose_list_the_store_lacks_refuses(tmp_path, monkeypatch):
    r = sides(tmp_path)
    stored(tmp_path, r["D"], "D", FLAT.params)
    run = pd_run(tmp_path)

    assert coverage(tmp_path, monkeypatch, run, r, "D")["covered"] == 1
    with pytest.raises(ValueError, match="^--coverage: the store holds no price_list"):
        coverage(tmp_path, monkeypatch, run, r, "P")


def test_warm_over_cold_rows_each_side_s_list_apart(
    bench, tmp_path, monkeypatch  # noqa: F811
):
    # A GEMM and a fused all-reduce measured EP off, ratio 0.5; the all-reduce
    # again EP on, ratio 1.5, where the GEMM's point answers already.
    store, root, _, run = bench
    x = ("x", _t([2, 8], "activation"))
    region = _graph(_leaf("aiter.gemm", x), _leaf(FUSED, x, ("group_name", "tp:0")))
    point = {"shape": "decode B=2", "context": 9, "cold_ns": 1.0}
    for n, layout in enumerate((EP_OFF, EP_ON)):
        at = "compass.engines.atom.run.memory.key_fields"
        monkeypatch.setattr(at, lambda c, layout=layout: layout)
        records = [
            point | {"op": op["op"], "leaf": sig, "warm_over_cold": 0.5 + n}
            for sig, (op, _) in ops.leaves(region["region"]).items()
            if n == 0 or op["op"] == FUSED
        ]
        (tmp_path / str(n)).mkdir()
        key = ops.keys(None, run)
        ops.publish(store, key, None, run, "measure ops", records, tmp_path / str(n))
    stated = {k: v for k, v in key("decode B=2", 9, "x").values.items() if k != "point"}
    lists = [stated | layout for layout in (EP_OFF, EP_ON)]

    rows = _warm_over_cold({"store": root, PRICE_LIST: lists})

    def one(r):
        return f"1 of 1 points timed warm; min {r:.3f}, median {r:.3f}, max {r:.3f}"

    off, on = (f"warm over cold enable_expert_parallel={b}" for b in (False, True))
    assert {(result, op): value for result, op, value, _ in rows} == {
        (off, "aiter.gemm"): one(0.5),
        (off, FUSED): one(0.5),
        (on, "aiter.gemm"): one(0.5),
        (on, FUSED): one(1.5),
    }
