# SPDX-License-Identifier: MIT
"""`scripts/compass/cal_coverage.py`: the share of a record's steps a law's own
hull, or the hull of a population's steps, holds."""

import json
import subprocess
import sys
from pathlib import Path

from test_step_linear_mixed import KNOWN, OPERATORS

from compass.cost.shape import DUTY_TAU
from compass.pricing.step.step_linear import KDA, KDA_CHUNK

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compass" / "cal_coverage.py"
ROOT = SCRIPT.parents[2]
VECTOR = {"step": 0.001, "tokens": 1e-6, "query_square": 0.0, "query_cached": 0.0}


def _law(path: Path) -> Path:
    decode = {"step": 0.01, "context": 1e-8, "graph_padding": 0.0}
    law = {
        "provenance": "test",
        "prefill": {
            "coefficients": VECTOR,
            "hull": {
                "equal": {"query_cached": 0},
                "facets": [
                    [-1, 0, 64],
                    [1, 0, -4096],
                    [0, -1, 4096],
                    [0, 1, -(4096**2)],
                ],
            },
        },
        "decode": {
            "1": {
                "coefficients": decode,
                "hull": {
                    "equal": {"graph_padding": 0},
                    "facets": [[-1, 100], [1, -1000]],
                },
            }
        },
        "draft": {"provenance": "dropped", "decode": {}},
    }
    path.write_text(json.dumps({"params": law}))
    return path


def _record(path: Path, contexts, rung=1, **prefill) -> Path:
    lines = [
        {
            "step": i,
            "dp_rank": 0,
            "is_dummy_run": False,
            "produces_output": True,
            "rows": [[1, c, True]],
            "rung": rung,
            "d_busy_ns": 10_000_000,
        }
        for i, c in enumerate(contexts)
    ]
    lines.append(
        {
            "step": len(lines),
            "dp_rank": 0,
            "is_dummy_run": False,
            "produces_output": True,
            "rows": [[2048, 2048, False]],
            "rung": None,
            "d_busy_ns": 30_000_000,
            **prefill,
        }
    )
    (path / "steps").mkdir(parents=True)
    (path / "steps" / "dp0.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in lines)
    )
    return path


def _rows(*args) -> dict:
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT)},
        check=True,
    ).stdout
    return {
        line.split(" | ")[0].strip(): line.split(" | ")[1:]
        for line in out.splitlines()
        if line.count(" | ") == 4 and not line.strip().startswith("vector")
    }


def test_the_law_s_own_hull_holds_the_steps_inside_it(tmp_path):
    law = _law(tmp_path / "law.json")
    rows = _rows(law, _record(tmp_path / "real", [500, 900, 2000, 5000]))
    assert rows["decode rung 1"] == ["4", "50.0%", "0.0", "50.0%"]
    assert rows["prefill"][:2] == ["1", "100.0%"]


def test_a_population_s_hull_replaces_the_law_s(tmp_path):
    law = _law(tmp_path / "law.json")
    real = _record(tmp_path / "real", [500, 900, 2000, 5000])
    dry = _record(tmp_path / "dry", [300, 1200, 2400, 4000, 5100])
    rows = _rows(law, real, "--population", dry)
    assert rows["decode rung 1"][:2] == ["4", "100.0%"]
    # A step range of the population leaves its deep steps out.
    rows = _rows(law, real, "--population", f"{dry}:0-2")
    assert rows["decode rung 1"][:2] == ["4", "75.0%"]


def test_a_step_is_counted_under_the_engine_vector_that_prices_it(tmp_path):
    file = _law(tmp_path / "law.json")
    params = json.loads(file.read_text())["params"]
    tokens = {"equal": {}, "facets": [[1, 0, 0, 0, 0, 0, 0, -1000]]}
    ones = {
        "equal": {},
        "facets": [[0, 0, 0, 0, 0, 0, 0, 1, -5000]],
    }  # to 5000 `ones_context`
    slot = {"equal": {}, "facets": [[0, 0, 0, 1, -8000]]}
    vectors = {
        key: {"coefficients": KNOWN[key], "hull": hull, "slot": 2}
        for key, hull in (("prefill", tokens), ("prefill_ones", ones), ("eager", slot))
    }
    for key in "prefill", "prefill_ones":
        vectors[key] |= {"order": "query_tokens", "at_once": 1}
    params |= {"operators": OPERATORS, "decode": {"eager": vectors.pop("eager")}}
    file.write_text(json.dumps({"params": params | vectors}))

    record = _record(tmp_path / "real", [500, 9000], rung=None)
    steps = record / "steps" / "dp0.jsonl"
    line = json.loads(steps.read_text().splitlines()[-1])
    rows = [
        [[900, 900, False]],
        [[1, 4000, True], [2000, 2000, False]],
        [[1, 9000, True], [2000, 2000, False]],
        [[1, 9000, True], [1, 100, True], [2000, 2000, False]],
        [[1, 3000, True], [1, 5001, True]],  # twice its longer context, past 8000
    ]
    added = [line | {"step": 3 + i, "rows": r} for i, r in enumerate(rows)]
    with steps.open("a") as out:
        out.writelines(json.dumps(x) + "\n" for x in added)
    counted = _rows(file, record)
    assert counted["prefill"][:2] == ["2", "50.0%"]
    assert counted["prefill_ones"][:2] == ["3", "33.3%"]
    assert counted["decode rung eager"][:2] == ["3", "33.3%"]


def _group_record(path: Path, tokens) -> Path:
    """Two ranks' prefill steps, one a chunk of each of `tokens`: rank 0 a
    2000-token chunk on a 500k-token history beside it."""
    (path / "steps").mkdir(parents=True)
    for r in range(2):
        lines = [
            {
                "step": i,
                "dp_rank": r,
                "is_dummy_run": False,
                "produces_output": False,
                "rows": [[2000, 502_000, False]] if r == 0 else [[n, n, False]],
                "rung": None,
                "moe_rows": 2000 + n,
                "moe_tokens": 2000 + n,
                "d_busy_ns": 300_000_000,
            }
            for i, n in enumerate(tokens)
        ]
        (path / "steps" / f"dp{r}.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in lines)
        )
    return path


def test_a_prefill_its_group_ran_eagerly_is_counted_under_its_eager_vector(tmp_path):
    """The rank a step is priced at is the one that holds the group's largest
    rest, which waits for its peer's longer history: the new tokens' rank."""
    file = _law(tmp_path / "law.json")
    law = json.loads(file.read_text())
    prefill = law["params"]["prefill"]
    prefill["coefficients"] = {**VECTOR, "history": 4e-7, "padding": 0.0}
    prefill["buckets"] = [4096]
    names = ["query_cached", "history"]
    held = {"equal": {**dict.fromkeys(names, 0)}, "facets": prefill["hull"]["facets"]}
    prefill["hull"] = held | {"equal": {**held["equal"], "padding": 0}}
    facets = [[-1, 0, 8000], [1, 0, -10_000], [0, -1, 8000**2], [0, 1, -(10_000**2)]]
    prefill["eager"] = {
        "coefficients": {**VECTOR, "tokens": 1e-5, "history": 4e-7},
        "hull": held | {"facets": facets},
    }
    file.write_text(json.dumps(law))
    real = _group_record(tmp_path / "real", [3000, 9000, 9500, 12_000])

    rows = _rows(file, real)
    assert rows["prefill eager"] == ["3", "66.7%", "0.9", "66.7%"]
    assert rows["prefill"][0] == "1" and rows["prefill all"][0] == "4"
    assert "eager" not in rows  # the decodes a prefilling peer runs beside, 0 s

    dry = _group_record(tmp_path / "dry", [8000, 9000, 9500, 12_000, 14_000, 16_000])
    rows = _rows(file, real, "--population", dry)
    assert rows["prefill eager"][:2] == ["3", "100.0%"]


def test_a_kda_law_holds_a_step_at_the_counts_its_line_states(tmp_path):
    file = _law(tmp_path / "law.json")
    law = json.loads(file.read_text())
    prefill = law["params"]["prefill"]
    prefill["coefficients"] = {**VECTOR, **dict.fromkeys(KDA, 1e-4)}
    prefill["kda_chunk"] = KDA_CHUNK
    prefill["hull"]["equal"] |= dict(zip(KDA, (1, 2, 3, 4, 0)))
    file.write_text(json.dumps(law))
    plain = _record(tmp_path / "plain", [500])
    assert _rows(file, plain)["refused"][0] == "1"
    real = _record(tmp_path / "real", [500], kda=[1, 2, 3, 4])
    assert _rows(file, real)["prefill"][:2] == ["1", "100.0%"]


def _dp_law(path: Path, column: str, facets, **duty) -> Path:
    """`_law` whose prompt vector holds `column` too, its hull `facets` over
    (tokens, query_square, `column`)."""
    law = json.loads(_law(path).read_text())
    law["params"]["prefill"] = {
        "coefficients": {**VECTOR, column: 1e-7},
        "hull": {"equal": {"query_cached": 0}, "facets": facets},
        **duty,
    }
    path.write_text(json.dumps(law))
    return path


def _edit(record: Path, edit) -> Path:
    """`record`, each line changed by `edit(rank, line)`."""
    for r, path in enumerate(sorted((record / "steps").glob("dp*.jsonl"))):
        lines = [json.loads(x) for x in path.read_text().splitlines()]
        for line in lines:
            edit(r, line)
        path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return record


def test_a_dp_prefill_is_held_at_the_duty_its_record_s_stamps_give(tmp_path):
    """The first step enters after no prefill, all its peer's rows cold; the
    next after 20 time constants of one, none of them."""
    facets = [[0, 0, -1, 100]]
    law = tmp_path / "law.json"
    _dp_law(law, "cold_peer_rows", facets, duty_tau=DUTY_TAU)
    record = _group_record(tmp_path / "real", [3000, 3000])
    assert _rows(law, record)["refused"][0] == "2"  # no stamps, no duty

    def stamp(rank, line):
        enter = line["step"] * 20 * DUTY_TAU
        line["t_enter_ns"] = int(enter * 1e9)
        line["t_exit_ns"] = int((enter + 20 * DUTY_TAU) * 1e9)

    rows = _rows(law, _edit(record, stamp))
    assert rows["prefill"][:2] == ["2", "50.0%"] and "refused" not in rows


def test_a_prefill_its_group_split_holds_no_serial_moe_rows(tmp_path):
    law = _dp_law(tmp_path / "law.json", "serial_moe_rows", [[0, 0, 1, 0]])
    record = _group_record(tmp_path / "real", [3000, 3000])
    assert _rows(law, record)["prefill"][:2] == ["2", "0.0%"]

    def split(rank, line):
        if line["step"]:
            line["tbo_tokens"] = [[1000, 1500], [1000, 1500]]

    assert _rows(law, _edit(record, split))["prefill"][:2] == ["2", "50.0%"]


def test_an_eager_decode_beside_a_prefilling_peer_refuses_no_step(tmp_path):
    """The law holds no eager decode vector: such a decode costs 0 s beside a
    prefill, whose rank the step is counted at, and refuses with none."""
    law = _law(tmp_path / "law.json")
    record = _group_record(tmp_path / "real", [2000, 2000])

    def decode(rank, line):
        if rank == 1 or line["step"]:
            line["rows"] = [[1, 500, True]]

    rows = _rows(law, _edit(record, decode))
    assert rows["prefill"][0] == "1" and rows["refused"][0] == "1"
