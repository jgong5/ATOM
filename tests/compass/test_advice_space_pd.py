# SPDX-License-Identifier: MIT
"""`space.expand` on a space whose deployment is ``pd``: a prefill and a decode
shape whose counts `compass advice` sizes, its points holding none, the SLO a
space holding one may leave out, and each way such a space is refused; and on
a 1P1D space whose blocks give its router arguments, ``router``."""

import copy
import json

import pytest

from compass.tools.advice.space import expand

#: Two arms of a mesh routing search, each its `atomesh launch` words: A,
#: cache_aware at 1.0/0/1.0 with the engine picking ranks; B, by DP rank at
#: 0.8/2/2.0.
ARMS = {
    "A": [
        *("--policy", "cache_aware", "--cache-threshold", "1.0"),
        *("--balance-abs-threshold", "0", "--balance-rel-threshold", "1.0"),
    ],
    "B": [
        *("--dp-aware", "--policy", "cache_aware", "--cache-threshold", "0.8"),
        *("--balance-abs-threshold", "2", "--balance-rel-threshold", "2.0"),
    ],
}
#: `test_advice_space.py`'s words for a malformed deployment, with pd after.
TAKES_A_SHAPE = (
    "deployment takes single or <x>p<y>d, x and y positive integers with no "
    "leading zero, or pd"
)


def sized(**fields) -> dict:
    """Two prefill shapes over one decode shape, sized at c = 64 and 128, with
    no SLO and `fields` in place of its own."""
    space = {
        "model": "/m",
        "machine": {"device": "mi355x", "ptl": "disabled"},
        "store": "/s",
        "workload": {
            "traces": "/t.jsonl",
            "select": "agentx",
            "concurrency": [64, 128],
        },
        "common": {
            "basis": "a recipe",
            "deployment": "pd",
            "decode": {"args": {"--tensor-parallel-size": 4}},
        },
        "dimensions": {
            "prefill": {
                "tp4": {"prefill": {"args": {"--tensor-parallel-size": 4}}},
                "tp8": {"prefill": {"args": {"--tensor-parallel-size": 8}}},
            }
        },
    }
    return copy.deepcopy({**space, **fields})


def expanded(tmp_path, space) -> dict:
    path = tmp_path / "space.json"
    path.write_text(json.dumps(space))
    return expand(path)


def refusal(tmp_path, space) -> str:
    with pytest.raises(ValueError) as refused:
        expanded(tmp_path, space)
    return str(refused.value)


def tp(n: str) -> list:
    return ["--model", "/m", "--tensor-parallel-size", n]


def test_each_pd_candidate_is_one_shape_pair_and_its_points_hold_no_counts(
    tmp_path,
):
    first, second = expanded(tmp_path, sized()), expanded(tmp_path, sized())

    assert json.dumps(first) == json.dumps(second)
    candidates, points = first["candidates"], first["points"]
    assert [(c["name"], c["deployment"]) for c in candidates] == [
        ("tp4", "pd"),
        ("tp8", "pd"),
    ]
    assert [
        {side: one["args"] for side, one in c["instances"].items()} for c in candidates
    ] == [{"prefill": tp(n), "decode": tp("4")} for n in ("4", "8")]
    assert [(p["name"], p["counts"]) for p in points] == [
        (f"{c}-c{n}", None) for c in ("tp4", "tp8") for n in (64, 128)
    ]
    assert points[-1]["instances"] == {
        "prefill": {"args": tp("8"), "env": {}},
        "decode": {"args": tp("4"), "env": {}},
    }


def test_with_no_slo_a_space_holding_a_pd_candidate_reads_ttft_p90_at_most_5_s(
    tmp_path,
):
    space = sized()
    del space["common"]["deployment"]
    space["dimensions"]["prefill"]["tp4"]["deployment"] = "pd"
    space["dimensions"]["prefill"]["tp8"]["deployment"] = "1p1d"

    expansion = expanded(tmp_path, space)

    assert expansion["slo"] == {"max_ttft_p90_s": 5}
    assert [p["counts"] for p in expansion["points"]] == [None, None] + [
        {"prefill": 1, "decode": 1}
    ] * 2
    slo = {"min_interactivity_p90": 30, "max_ttft_p90_s": 2}
    assert expanded(tmp_path, {**space, "slo": slo})["slo"] == slo
    # Its pd candidate excluded, the space holds none and needs its SLO.
    assert "space.json: no 'slo', which only a space holding a pd candidate" in (
        refusal(tmp_path, {**space, "exclude": [{"prefill": "tp4"}]})
    )


@pytest.mark.parametrize(
    "change, named",
    [
        (
            lambda s: s["workload"].update(select="0-255"),
            (
                "candidate tp4 is pd, sized on AgentX sessions, and workload.select "
                "is 0-255, not agentx"
            ),
        ),
        (
            lambda s: s["dimensions"]["prefill"]["tp8"]["prefill"].update(
                per_concurrency={"--max-num-seqs": 2}
            ),
            (
                "candidate tp8: pd may run, as compass advice sizes it, more than one "
                "instance of a side and takes no per_concurrency, but its prefill side "
                "sets --max-num-seqs per_concurrency"
            ),
        ),
        (
            lambda s: s["common"]["decode"].update(
                per_concurrency={"--max-num-seqs": 2}
            ),
            (
                "candidate tp4: pd may run, as compass advice sizes it, more than one "
                "instance of a side and takes no per_concurrency, but its decode side "
                "sets --max-num-seqs per_concurrency"
            ),
        ),
        (
            lambda s: s["dimensions"]["prefill"]["tp8"].update(topology="/t.json"),
            "candidate tp8 is pd, and dimensions.prefill.tp8 gives it a topology",
        ),
        (
            lambda s: s["common"].update(deployment="2pd"),
            f"common.{TAKES_A_SHAPE}",
        ),
    ],
    ids=["off agentx", "prefill scaled", "decode scaled", "topology", "malformed"],
)
def test_a_pd_space_is_refused_by_name(tmp_path, change, named):
    space = sized()
    change(space)

    assert named in refusal(tmp_path, space)


def routed() -> dict:
    """A 1P1D space whose dimension ``arm`` gives arm A, arm B and ``none``
    their blocks: A's and B's routers their `ARMS`, none's no ``router``."""
    arms = {arm: {"router": words} for arm, words in ARMS.items()} | {"none": {}}
    return sized(
        slo={},
        common={"basis": "a recipe", "deployment": "1p1d"},
        dimensions={"arm": arms},
    )


def test_a_p_d_candidate_holds_its_router_words_and_one_giving_none_holds_none(
    tmp_path,
):
    candidates = expanded(tmp_path, routed())["candidates"]

    assert [c.get("router") for c in candidates] == [ARMS["A"], ARMS["B"], None]
    assert "router" not in candidates[-1]


@pytest.mark.parametrize(
    "change, named",
    [
        (
            lambda s: s["common"].update(router=ARMS["A"]),
            (
                f"candidate B: router {' '.join(ARMS['A'])} in common, but "
                f"router {' '.join(ARMS['B'])} in dimensions.arm.B"
            ),
        ),
        (
            lambda s: s["common"].update(deployment="single"),
            "candidate A is single-node, and dimensions.arm.A gives it a router",
        ),
        (
            lambda s: s["dimensions"]["arm"]["A"].update(router="--dp-aware"),
            (
                "dimensions.arm.A.router takes a list of atomesh launch "
                "arguments, each a string"
            ),
        ),
        (
            lambda s: s["dimensions"]["arm"]["A"].update(
                router=["--cache-threshold", 0.8]
            ),
            (
                "dimensions.arm.A.router takes a list of atomesh launch "
                "arguments, each a string"
            ),
        ),
        (
            lambda s: s["dimensions"]["arm"]["none"].update(
                prefill={"router": ARMS["B"]}
            ),
            "dimensions.arm.none.prefill: unknown field 'router'",
        ),
    ],
    ids=["set apart", "single-node", "a string", "a number", "a side's"],
)
def test_a_router_two_blocks_set_apart_or_on_one_server_is_refused_by_name(
    tmp_path, change, named
):
    space = routed()
    change(space)

    assert named in refusal(tmp_path, space)
