# SPDX-License-Identifier: MIT
"""`scripts/compass/pair/design.py`: a side pair's designed segments, written
from its config's `design` and each side's ATOM arguments as ATOM's parser
reads them. CPU only."""

import copy
import hashlib
import importlib.util
import json
import math
import shlex
from pathlib import Path

import pytest

from compass.tools.advice.space import expand

ROOT = Path(__file__).resolve().parents[2]
PAIR = ROOT / "scripts" / "compass" / "pair"
SPACE = ROOT / "scripts/compass/spaces/deepseek-v4.1-cell-x-mi355x-pit2.json"
_spec = importlib.util.spec_from_file_location("pair_design", PAIR / "design.py")
pair = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pair)

#: IRSW4's segments and plans, by the sha256 LLM-Booster#799's package lists
#: for `tools/recording/kit/traces/`.
IRSW4 = {
    "sd.jsonl": "26f70718a863c693f6fd5437c2b3e935ea73a1e853dadbbaaf60bd5213abc1b6",
    "sp.jsonl": "5714e6fdf92126d7d9220af22ae4d937bace1b8e474f9ea98914678a064bfd66",
    "b40.jsonl": "6dc91bf3bbd92afb4747b109d8ae12d0bd847f94d64d21024ed36c43d83b7977",
    "b48.jsonl": "b52196b83049d92ad338ed9db2591e6c1dd4be236b1845133bdd40009cb65506",
    "ldp.jsonl": "37fd19c13babd29533b78bd5ba5c6640a3b909e07701dd140f4bbebdd4006869",
    "ldl.jsonl": "5c954c676f4bfef49fd2ddd0a2aae01630a19edb62d911ddb55e36c779c5e142",
    "ldl2.jsonl": "cbf1fdd37139387364fe34b8aac7651e6ad57b2eb786ea1acc564692fe4f1345",
    "pb64.jsonl": "b718992c4249be26c0da0b21735c5eccc3ca56f03234bea25f0441988683dc46",
    "pbadd.jsonl": "ecd569947b512938c733c581a614b9a7de21cbcd932c578e634d9e27eef8ead8",
    "plan.json": "9d58af252f51f88f39dbb8c6a4ff2f32168c11db7044aadff3fb2ede112a791c",
    "pbadd.plan.json": "875d4fe761f41978d1f0de5bd3a016360256abccadca8b491d8933a452e6e766",
}
#: A small pair: two prefill ranks of 4 sequences, two drafting decode ranks of 8.
P = shlex.split(
    "-tp 2 --enable-dp-attention --max-num-seqs 4 --max-num-batched-tokens 4096 "
    "--cudagraph-capture-sizes [1,2,4]"
)
D = shlex.split(
    "-tp 2 --enable-dp-attention --max-num-seqs 8 --cudagraph-capture-sizes [1,2,4,8] "
    "--method dspark --num-speculative-tokens 3 --spec-decode-acceptance-length 2.5"
)
STEPS = {"8": 20.0, "4": 15.0, "2": 12.0, "1": 10.0}


def small() -> dict:
    """dsv41.json's design, its sizes cut down to the small pair."""
    design = copy.deepcopy(json.loads((PAIR / "dsv41.json").read_text())["design"])
    design["sd"] |= {"spread": [0.5, 1.5], "dwell_s_at": {}, "step_ms": STEPS}
    design["ldl"] |= {"levels": [1024, 2048, 4096], "groups": 3, "children": 2}
    design["ldl"] |= {"suffix": [64, 128], "dense_from": 4, "step_ms": STEPS}
    design["pbadd"] |= {"tokens": [64], "history": [0, 1024], "reps": 1}
    design["pbadd"] |= {"fill_k": [2], "fill_tokens": [64], "fill_history": [0]}
    design["pbadd"]["fill_reps"] = 1
    return design


def write(tmp_path, design, prefill=P, decode=D) -> Path:
    config = tmp_path / "pair.json"
    config.write_text(json.dumps({"design": design}))
    pair.main(
        [str(tmp_path / "out"), str(config), "--prefill", *prefill, "--decode", *decode]
    )
    return tmp_path / "out"


def lines(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_cell_x_s_two_sides_give_irsw4s_segments_and_plans(tmp_path, monkeypatch):
    sides = expand(SPACE)["points"][0]["instances"]
    prefill, decode = (sides[side]["args"] for side in ("prefill", "decode"))
    monkeypatch.chdir(tmp_path)  # IRSW4's plan names OUT as given: traces_v5
    config = str(PAIR / "dsv41.json")
    pair.main(["traces_v5", config, "--prefill", *prefill, "--decode", *decode])

    out = tmp_path / "traces_v5"
    got = {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in IRSW4}
    assert got == IRSW4


def test_each_side_s_arguments_size_its_segments(tmp_path):
    out = write(tmp_path, small())
    plan = json.loads((out / "plan.json").read_text())

    # One sd lane a decode rank in each of --max-num-seqs groups, a lane's output
    # the forced acceptance length times the steps to its end.
    sd = plan["sd"]
    ends = [e for e in sd["group_end_steps"][:-1] for _ in range(2)]
    ends += sd["last_group_end_steps"]
    assert [x["requests"][0]["out"] for x in lines(out / "sd.jsonl")] == [
        1 + math.ceil(2.5 * e) for e in ends
    ]
    assert list(sd["rung_steps"]) == ["8", "4", "2", "1"]
    # sp's waves: --max-num-seqs, then each prefill capture size down; a lane
    # turns once for each wave that holds its slot on its rank.
    assert plan["sp"]["waves_lanes_a_rank"] == [4, 4, 2, 1]
    turns = [len(x["requests"]) for x in lines(out / "sp.jsonl")]
    assert turns == [4, 4, 3, 3, 2, 2, 2, 2]
    # Bursts of N a prefill rank, pb<--max-num-seqs> twice that; pbadd's cells.
    bursts = ("b40", "b48", "pb4", "pbadd")
    assert [plan["segments"][n]["traces"] for n in bursts] == [80, 96, 16, 3]
    # pbadd's shields fill the prefill's step budget but the margin.
    entry = json.loads((out / "pbadd.plan.json").read_text())
    assert (entry["shield_tokens"], entry["targets"]) == (4096 - 256, 2 * (1 + 1 + 2))
    assert plan["segments"]["pbadd"] == entry


@pytest.mark.parametrize(
    "sd, decode, refusal",
    [
        ({"extra": 1}, D, r"sd lacks \[\] and holds \['extra'\]"),
        ({"spread": [1.0]}, D, "sd.spread holds 1 members"),
        (
            {"step_ms": {r: ms for r, ms in STEPS.items() if r != "2"}},
            D,
            r"rungs \[2\]",
        ),
        ({}, [*D, "--max-num-seqs", "9"], "9 rows a decode rank pass its widest"),
        ({}, D[:-2], "no --spec-decode-acceptance-length"),
    ],
)
def test_design_py_refuses_what_it_cannot_design(tmp_path, sd, decode, refusal):
    design = small()
    design["sd"] |= sd
    with pytest.raises(SystemExit, match=refusal):
        write(tmp_path, design, P, decode)
    assert not (tmp_path / "out").exists()
