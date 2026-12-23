# SPDX-License-Identifier: MIT
"""`compass advice SPACE OUT`, through the `compass` entry and `python -m`: a
space file expanded into its candidates and points, and each way a space is
refused."""

import copy
import json
import subprocess
import sys

import pytest

from compass.tools import cli
from compass.tools.advice.space import expand

MODEL = "/models/deepseek-ai/DeepSeek-V4-Pro"
CONCURRENCY = [1, 2, 4, 8, 16, 32, 64, 128, 256]
SINGLE = "recipes/DeepSeek-V4-Agentic-InferenceX.md"
MESH = "recipes/mesh/DeepSeek-V4.md"
SEQS = "a fixed 512 keeps one readings entry per configuration; the recipe has 2x"
PREFIX = "on, as the agentic workload and the single-node recipe have it"
UTIL = "0.75 per decode side, Mooncake's dmabuf limit on the development nodes"
BLOCK = "not set: ATOM forces 256 on any DeepSeek-V4 checkpoint"
MTP3 = {
    "--method": "mtp",
    "--num-speculative-tokens": 3,
    "--spec-decode-acceptance-length": 2.49,
}
ONE_NODE = {
    "--index_cache_dtype": "fp4",
    "--gpu-memory-utilization": 0.9,
    "--max-num-batched-tokens": 16384,
    "--attn-prefill-chunk-size": 16384,
    "--level": 3,
    "--cudagraph-mode": "FULL",
    **MTP3,
}
DPA = {**ONE_NODE, "--enable-dp-attention": True, "--enable-tbo": True}
TBO_ENV = {"GPU_MAX_HW_QUEUES": 5, "ATOM_NUMA_BIND": 1}
DP_ENV = {
    **TBO_ENV,
    "ATOM_DP_SESSION_AFFINITY": 1,
    "ATOM_DP_LB_REQ_EQUIV": 512,
    "ATOM_ENABLE_PREFILL_DELAYER": 1,
    "ATOM_PREFILL_DECODE_INTERVAL": 10,
}
MESH_DEPARTS = {"--enable-prefix-caching": PREFIX, "--block-size": BLOCK}
#: The DeepSeek-V4-Pro development template's five configurations, one value
#: each of one dimension, with their recipes' main arguments.
TEMPLATE = {
    "model": MODEL,
    "machine": {"device": "mi355x", "ptl": "disabled"},
    "store": "/data/compass/store",
    "workload": {
        "traces": "/data/cc-traces/traces.jsonl",
        "select": "0-255",
        "concurrency": CONCURRENCY,
    },
    "slo": {"min_interactivity_p90": 30, "max_ttft_p90_s": 5},
    "common": {
        "args": {
            "--tensor-parallel-size": 8,
            "--kv_cache_dtype": "fp8",
            "--enable_prefix_caching": True,
            "--max-num-seqs": 512,
        },
        "env": {"AITER_BF16_FP8_MOE_BOUND": 0, "ATOM_MOE_GU_ITLV": 1},
    },
    "dimensions": {
        "config": {
            "S1": {
                "basis": f"{SINGLE}, TP",
                "args": ONE_NODE,
                "departures": {"--max_num_seqs": SEQS},
            },
            "S2": {
                "basis": f"{SINGLE}, DP attention",
                "args": DPA,
                "env": DP_ENV,
                "departures": {"--max-num-seqs": SEQS},
            },
            "S5": {
                "basis": f"{SINGLE}, DP attention with LMCache",
                "args": DPA,
                "env": {**DP_ENV, "ATOM_KV_OFFLOAD": "lmcache_mp"},
                "departures": {"--max-num-seqs": SEQS},
            },
            "P1": {
                "basis": f"{MESH}, pure TP",
                "deployment": "1p1d",
                "args": {"--trust-remote-code": True},
                "prefill": {"args": {"--gpu-memory-utilization": 0.75}},
                "decode": {"args": {"--gpu-memory-utilization": 0.75}},
                "departures": {**MESH_DEPARTS, "--gpu-memory-utilization": UTIL},
            },
            "P3": {
                "basis": f"{MESH}, DPA",
                "deployment": "1p1d",
                "args": {"--trust-remote-code": True, "--enable-dp-attention": True},
                "prefill": {
                    "args": {"--gpu-memory-utilization": 0.72, "--enable-tbo": True},
                    "env": TBO_ENV,
                },
                "decode": {"args": {"--gpu-memory-utilization": 0.75}},
                "departures": {
                    **MESH_DEPARTS,
                    "--gpu-memory-utilization": UTIL + "; 0.72 on prefill",
                },
            },
        }
    },
}


def advise(tmp_path, space, out="out") -> dict:
    path = tmp_path / "space.json"
    path.write_text(space if isinstance(space, str) else json.dumps(space))
    cli.main(["advice", str(path), str(tmp_path / out)])
    return json.loads((tmp_path / out / "candidates.json").read_text())


def refusal(tmp_path, space) -> str:
    with pytest.raises(SystemExit) as refused:
        advise(tmp_path, space)
    assert not (tmp_path / "out").exists()
    return str(refused.value)


def small(**fields) -> dict:
    """A space of two candidates, with `fields` in place of its own."""
    space = {
        "model": "/m",
        "machine": {"device": "mi355x", "ptl": "disabled"},
        "store": "/s",
        "workload": {"traces": "/t.jsonl", "select": "agentx", "concurrency": [1, 4]},
        "slo": {},
        "common": {"basis": "a recipe", "args": {"--max-num-seqs": 512}},
        "dimensions": {
            "tp": {
                "tp4": {"args": {"--tensor-parallel-size": 4}},
                "tp8": {"args": {"--tensor-parallel-size": 8}},
            }
        },
    }
    return copy.deepcopy({**space, **fields})


def test_the_template_expands_twice_into_the_same_candidates_and_points(
    tmp_path, capsys
):
    first = advise(tmp_path, TEMPLATE, "first")
    second = advise(tmp_path, TEMPLATE, "second")

    written = [
        (tmp_path / d / "candidates.json").read_bytes() for d in ("first", "second")
    ]
    assert written[0] == written[1] and first == second
    names = ["S1", "S2", "S5", "P1", "P3"]
    assert [c["name"] for c in first["candidates"]] == names
    assert [p["name"] for p in first["points"]] == [
        f"{c}-c{n}" for c in names for n in CONCURRENCY
    ]
    s1, _, s5, p1, p3 = first["candidates"]
    assert (s1["deployment"], s1["basis"]) == ("single", f"{SINGLE}, TP")
    assert s1["departures"] == {"--max-num-seqs": SEQS}
    assert s1["instances"]["server"]["args"][:6] == [
        "--model",
        MODEL,
        "--tensor-parallel-size",
        "8",
        "--kv-cache-dtype",
        "fp8",
    ]
    assert s5["instances"]["server"]["env"]["ATOM_KV_OFFLOAD"] == "lmcache_mp"
    assert list(p1["instances"]) == ["prefill", "decode"]
    prefill, decode = p3["instances"]["prefill"], p3["instances"]["decode"]
    assert "--enable-tbo" in prefill["args"] and "--enable-tbo" not in decode["args"]
    assert (
        prefill["env"]["GPU_MAX_HW_QUEUES"] == "5"
        and "GPU_MAX_HW_QUEUES" not in decode["env"]
    )
    assert decode["args"][-2:] == ["--gpu-memory-utilization", "0.75"]
    assert first["points"][-1]["instances"] == {
        side: {"args": one["args"], "env": one["env"]}
        for side, one in p3["instances"].items()
    }
    out = capsys.readouterr().out
    assert (
        f"P3: 1p1d, {MESH}, DPA\n  --enable-prefix-caching departs: {PREFIX}\n" in out
    )
    assert out.endswith(
        f"5 candidates and 45 points in {tmp_path / 'second' / 'candidates.json'}\n"
    )


def test_a_product_less_its_exclusions_keeps_the_dimensions_order(tmp_path):
    space = small(
        dimensions={
            "tp": {"tp4": {}, "tp8": {}},
            "mtp": {"off": {}, "mtp1": {}, "mtp3": {}},
        },
        exclude=[{"tp": "tp4", "mtp": "mtp1"}, {"mtp": "mtp3", "tp": "tp8"}],
    )

    expansion = advise(tmp_path, space)

    assert [c["name"] for c in expansion["candidates"]] == [
        "tp4-off",
        "tp4-mtp3",
        "tp8-off",
        "tp8-mtp1",
    ]
    assert expansion["candidates"][1]["values"] == {"tp": "tp4", "mtp": "mtp3"}


def test_a_per_concurrency_argument_is_its_factor_times_each_point_s_concurrency(
    tmp_path,
):
    space = small(
        common={"basis": "a recipe", "per_concurrency": {"--max-num-seqs": 2}}
    )

    expansion = advise(tmp_path, space)

    server = expansion["candidates"][0]["instances"]["server"]
    assert server["per_concurrency"] == {"--max-num-seqs": 2}
    assert "--max-num-seqs" not in server["args"]
    assert [p["instances"]["server"]["args"][-2:] for p in expansion["points"]] == [
        ["--max-num-seqs", "2"],
        ["--max-num-seqs", "8"],
    ] * 2


@pytest.mark.parametrize(
    "change, named",
    [
        (lambda s: s.update(searched=1), "space.json: unknown field 'searched'"),
        (lambda s: s["machine"].update(gpus=8), "machine: unknown field 'gpus'"),
        (lambda s: s["workload"].update(trace=1), "workload: unknown field 'trace'"),
        (lambda s: s["slo"].update(ttft=1), "slo: unknown field 'ttft'"),
        (lambda s: s["common"].update(arg={}), "common: unknown field 'arg'"),
        (
            lambda s: s["dimensions"]["tp"]["tp8"].update(prefill={"basis": "b"}),
            "dimensions.tp.tp8.prefill: unknown field 'basis'",
        ),
        (lambda s: s.pop("slo"), "space.json: no 'slo'"),
        (
            lambda s: s["common"]["args"].update({"-tp": 8}),
            "common.args: '-tp' takes a long flag",
        ),
        (
            lambda s: s["common"].update(departures={"-tp": "a"}),
            "common.departures: '-tp' takes a long flag, --name, or a variable's name",
        ),
        (
            lambda s: s["workload"].update(select="9-3"),
            "workload.select takes A-B, A at most B, or agentx",
        ),
    ],
)
def test_an_unknown_or_malformed_field_is_refused_by_name(tmp_path, change, named):
    space = small()
    change(space)

    assert named in refusal(tmp_path, space)


@pytest.mark.parametrize(
    "common, tp8, named",
    [
        (
            {},
            {"args": {"--max_num_seqs": 256}},
            "tp8: --max-num-seqs 512 in common, but --max-num-seqs 256 in dimensions",
        ),
        (
            {},
            {"args": {"--model": "/other"}},
            "candidate tp8: --model /m in model, but --model /other in dimensions.tp.tp8",
        ),
        (
            {},
            {"per_concurrency": {"--max-num-seqs": 2}},
            "512 in common, but --max-num-seqs 2x the concurrency in dimensions.tp.tp8",
        ),
        (
            {},
            {
                "args": {
                    "--no-enable_prefix_caching": True,
                    "--enable-prefix-caching": True,
                }
            },
            "--no-enable-prefix-caching in dimensions.tp.tp8, but --enable-prefix-",
        ),
        (
            {"deployment": "single"},
            {"deployment": "1p1d"},
            "deployment single in common, but deployment 1p1d in dimensions.tp.tp8",
        ),
        (
            {},
            {"basis": "another recipe"},
            "basis a recipe in common, but basis another recipe in dimensions.tp.tp8",
        ),
        (
            {"departures": {"--level": "a"}},
            {"departures": {"--level": "b"}},
            "--level departs: a in common, but --level departs: b in dimensions.tp.tp8",
        ),
        (
            {"departures": {"--max_num_seqs": "a"}},
            {"departures": {"--max-num-seqs": "b"}},
            "--max-num-seqs departs: a in common, but --max-num-seqs departs: b in",
        ),
        (
            {},
            {"deployment": "1p1d", "env": {"A": 1}, "decode": {"env": {"A": 2}}},
            "A=1 in dimensions.tp.tp8, but A=2 in dimensions.tp.tp8.decode",
        ),
        (
            {},
            {"prefill": {}},
            "candidate tp8 is single-node, and dimensions.tp.tp8 gives it a prefill side",
        ),
    ],
)
def test_contradictory_values_are_refused_naming_both(tmp_path, common, tp8, named):
    space = small()
    space["common"].update(common)
    space["dimensions"]["tp"]["tp8"].update(tp8)

    assert named in refusal(tmp_path, space)


def test_one_key_twice_or_one_concurrency_twice_is_refused(tmp_path):
    text = json.dumps(small()).replace('"store": "/s"', '"store": "/s", "store": "/r"')
    assert "'store' is given twice in one object" in refusal(tmp_path, text)

    space = small(workload={"traces": "/t", "select": "agentx", "concurrency": [4, 4]})
    assert "workload.concurrency lists 4 twice" in refusal(tmp_path, space)


def test_an_excluded_combination_is_not_judged(tmp_path):
    space = small(exclude=[{"tp": "tp8"}])
    space["dimensions"]["tp"]["tp8"]["args"]["--max-num-seqs"] = 256

    expansion = advise(tmp_path, space)

    assert [c["name"] for c in expansion["candidates"]] == ["tp4"]


@pytest.mark.parametrize(
    "fields, named",
    [
        ({"dimensions": {}}, "dimensions names none, so it expands to no candidate"),
        ({"dimensions": {"tp": {}}}, "dimensions.tp has no value"),
        (
            {"exclude": [{"tp": "tp4"}, {"tp": "tp8"}]},
            "the exclusions remove every combination of the dimensions",
        ),
        (
            {"workload": {"traces": "/t", "select": "0-9", "concurrency": []}},
            "workload.concurrency lists none, so it expands to no point",
        ),
        ({"exclude": [{"pp": "pp2"}]}, "exclude[0]: unknown dimension 'pp'"),
        ({"exclude": [{"tp": "tp2"}]}, "exclude[0]: tp has no value 'tp2'"),
        (
            {"common": {}},
            "candidate tp4 names no ATOM basis",
        ),
    ],
)
def test_an_empty_expansion_or_a_candidate_with_no_basis_is_refused(
    tmp_path, fields, named
):
    assert named in refusal(tmp_path, small(**fields))


def test_compass_advice_reads_only_the_space_it_is_given(tmp_path):
    with pytest.raises(SystemExit, match="^compass advice: .*No such file") as refused:
        cli.main(["advice", str(tmp_path / "absent.json"), str(tmp_path / "out")])

    assert str(tmp_path / "absent.json") in str(refused.value)
    assert not (tmp_path / "out").exists()


def test_python_m_runs_compass_advice(tmp_path):
    advise(tmp_path, small(), "first")
    advice = [sys.executable, "-m", "compass.tools.advice"]

    done = subprocess.run(
        [*advice, str(tmp_path / "space.json"), str(tmp_path / "second")],
        capture_output=True,
        text=True,
        check=False,
    )
    refused = subprocess.run(
        [*advice, str(tmp_path / "absent.json"), str(tmp_path / "out")],
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    written = [
        (tmp_path / d / "candidates.json").read_bytes() for d in ("first", "second")
    ]
    assert written[0] == written[1]
    assert refused.returncode == 1 and "Traceback" not in refused.stderr
    assert refused.stderr.startswith("compass advice: ")
    assert not (tmp_path / "out").exists()


#: Cell X's shapes, one value each of one dimension.
SHAPES = {"4p4d": (4, 4), "5p4d": (5, 4), "4p3d": (4, 3)}
TAKES_A_SHAPE = "takes single or <x>p<y>d, x and y positive integers with no leading"


def shapes(**fields) -> dict:
    """`small`'s space over `SHAPES`, each side's arguments in common."""
    common = {
        "basis": "a recipe",
        "prefill": {"args": {"--tensor-parallel-size": 2}},
        "decode": {"args": {"--tensor-parallel-size": 4}},
    }
    dimensions = {"shape": {shape: {"deployment": shape} for shape in SHAPES}}
    return small(**{"common": common, "dimensions": dimensions, **fields})


@pytest.mark.parametrize("config", ["/calib/cellX.json", "dsv41"])
def test_each_shape_is_a_candidate_and_each_point_counts_its_instances(
    tmp_path, config
):
    # The calibration config by an absolute path, or by its name in
    # scripts/compass/pair/, as given.
    expansion = advise(tmp_path, shapes(calibration_config=config))

    assert expansion["calibration_config"] == config
    candidates, points = expansion["candidates"], expansion["points"]
    assert [(c["name"], c["deployment"]) for c in candidates] == [
        (shape, shape) for shape in SHAPES
    ]
    assert [(p["candidate"], p["counts"]) for p in points] == [
        (shape, {"prefill": x, "decode": y})
        for shape, (x, y) in SHAPES.items()
        for _ in (1, 4)
    ]
    # One entry a side, alike at every shape: the counts stay out of it.
    assert {json.dumps(p["instances"]) for p in points} == {
        json.dumps(
            {
                side: {
                    "args": ["--model", "/m", "--tensor-parallel-size", tp],
                    "env": {},
                }
                for side, tp in (("prefill", "2"), ("decode", "4"))
            }
        )
    }


def test_single_and_1p1d_points_read_as_before_with_their_counts(tmp_path):
    expansion = advise(tmp_path, TEMPLATE)

    assert expansion["calibration_config"] is None
    points = {p["name"]: p for p in expansion["points"]}
    s1, p1 = points["S1-c1"], points["P1-c1"]
    assert list(p1) == ["name", "candidate", "concurrency", "counts", "instances"]
    assert (s1["counts"], p1["counts"]) == ({"server": 1}, {"prefill": 1, "decode": 1})
    assert list(s1["instances"]) == ["server"]
    assert list(p1["instances"]) == ["prefill", "decode"]


@pytest.mark.parametrize(
    "change, named",
    [
        (
            lambda s: s["dimensions"]["shape"]["4p4d"].update(deployment="0p1d"),
            f"dimensions.shape.4p4d.deployment {TAKES_A_SHAPE}",
        ),
        (
            lambda s: s["dimensions"]["shape"]["4p4d"].update(deployment="01p1d"),
            f"dimensions.shape.4p4d.deployment {TAKES_A_SHAPE}",
        ),
        (
            lambda s: s["dimensions"]["shape"]["4p4d"].update(deployment="2p"),
            f"dimensions.shape.4p4d.deployment {TAKES_A_SHAPE}",
        ),
        (
            lambda s: s.update(calibration_config="calib/cellX.json"),
            (
                "space.json: calibration_config takes a config's name in "
                "scripts/compass/pair/ or an absolute path"
            ),
        ),
    ],
)
def test_a_malformed_shape_or_a_relative_calibration_config_is_refused(
    tmp_path, change, named
):
    space = shapes()
    change(space)

    assert named in refusal(tmp_path, space)


def test_per_concurrency_is_refused_above_one_instance_a_side_and_kept_on_1p1d(
    tmp_path,
):
    space = shapes(
        dimensions={"shape": {s: {"deployment": s} for s in ("2p1d", "1p1d")}}
    )
    space["common"]["decode"]["per_concurrency"] = {"--max-num-seqs": 2}

    assert (
        "candidate 2p1d: 2p1d runs more than one instance of a side and takes no "
        "per_concurrency, but its decode side sets --max-num-seqs per_concurrency"
    ) in refusal(tmp_path, space)

    expansion = advise(tmp_path, {**space, "exclude": [{"shape": "2p1d"}]})

    assert [p["instances"]["decode"]["args"][-2:] for p in expansion["points"]] == [
        ["--max-num-seqs", "2"],
        ["--max-num-seqs", "8"],
    ]


def test_a_p_d_candidate_s_topology_is_its_file_a_relative_one_from_the_space_file(
    tmp_path,
):
    space = shapes()
    space["dimensions"]["shape"]["4p4d"]["topology"] = "topologies/4p4d.json"
    space["dimensions"]["shape"]["5p4d"]["topology"] = "/t/5p4d.json"

    expansion = advise(tmp_path, space)

    held = {c["name"]: c.get("topology") for c in expansion["candidates"]}
    here = tmp_path.resolve()
    assert held == {
        "4p4d": str(here / "topologies" / "4p4d.json"),
        "5p4d": "/t/5p4d.json",
        "4p3d": None,
    }


@pytest.mark.parametrize(
    "where, value, named",
    [
        ("common", "a.json", "topology {}/a.json in common, but topology /b.json in"),
        (
            "tp8",
            "t.json",
            "tp8 is single-node, and dimensions.tp.tp8 gives it a topology",
        ),
        ("tp8", 1, "dimensions.tp.tp8.topology takes its topology file's path"),
        ("prefill", "t.json", "common.prefill: unknown field 'topology'"),
    ],
    ids=["set apart", "single-node", "not a path", "on a side"],
)
def test_a_topology_set_apart_on_one_server_or_on_a_side_is_refused_by_name(
    tmp_path, where, value, named
):
    if where == "tp8":
        space = small()
        space["dimensions"]["tp"]["tp8"]["topology"] = value
    else:
        space = shapes()
        space["dimensions"]["shape"]["4p4d"]["topology"] = "/b.json"
        block = space["common"] if where == "common" else space["common"][where]
        block["topology"] = value

    assert named.format(tmp_path.resolve()) in refusal(tmp_path, space)


def test_seeds_join_the_expansion_as_given_its_points_the_same_and_none_unset(
    tmp_path,
):
    plain = advise(tmp_path, small(), "plain")
    seeded = advise(tmp_path, small(seeds=[3, 0]), "seeded")

    assert (plain["seeds"], seeded["seeds"]) == (None, [3, 0])
    # A seed is no point of its own: compass advice runs each point once per seed.
    assert seeded["points"] == plain["points"]


NOT_A_SEED = "space.json: seeds takes a list of send-order seeds, non-negative integers"


@pytest.mark.parametrize(
    "seeds, named",
    [
        ([], "space.json: seeds lists none; left out, each point runs once"),
        ([0, 1, 0], "space.json: seeds lists 0 twice"),
        ([5, 5], "space.json: seeds lists 5 twice"),
        ([-1], NOT_A_SEED),
        ([1.0], NOT_A_SEED),
        ([True], NOT_A_SEED),
        (["0"], NOT_A_SEED),
        (0, NOT_A_SEED),
    ],
    ids=[
        "none",
        "0 twice",
        "5 twice",
        "negative",
        "float",
        "bool",
        "string",
        "no list",
    ],
)
def test_seeds_listing_none_a_seed_twice_or_one_not_a_non_negative_integer_are_refused(
    tmp_path, seeds, named
):
    assert named in refusal(tmp_path, small(seeds=seeds))


def test_seeds_beside_a_point_offloading_to_an_lmcache_server_are_refused(tmp_path):
    given = small(seeds=[0, 1])
    # An empty server block holds no server flag, so no point offloads.
    given["dimensions"]["tp"]["tp8"]["lmcache_server"] = {}
    (tmp_path / "space.json").write_text(json.dumps(given))
    assert expand(tmp_path / "space.json")["seeds"] == [0, 1]

    given["dimensions"]["tp"]["tp8"]["lmcache_server"] = {"--l1-size-gb": 8}

    assert (
        "space.json: seeds, and point tp8-c1 offloads to an lmcache server at a port "
        "of its own, which the runs of its seeds, started at once, would share"
    ) in refusal(tmp_path, given)
