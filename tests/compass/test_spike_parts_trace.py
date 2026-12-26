# SPDX-License-Identifier: MIT
"""The op-level spike's `parts.py trace` (#5075): its parts list every shape
their whole record lists (`population_steps`), a DSpark drafter's at its DP
group's batch too, though a part holds none of the group's other lines, and
no part a shape another does."""

import importlib.util
import json
from pathlib import Path

from compass.pricing.op.capture import population_shapes

PARTS = Path(__file__).resolve().parents[2] / "spike/dsv41_op_level/parts.py"
ENGINE = {"speculative": ["dspark", 5], "ladder": [1, 2, 4, 8, 16]}
DRAFTS = 5


def _parts():
    spec = importlib.util.spec_from_file_location("parts", PARTS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _line(step, rows, rung=None, dummy=False):
    return {
        "step": step,
        "is_dummy_run": dummy,
        "produces_output": not dummy,
        "rows": rows,
        "rung": rung,
        "moe_rows": 512,  # each step's group padded to one token bucket
    }


def _record(path: Path) -> Path:
    """A DP2 DSpark record whose rank 0 runs one prefill line at steps 0 and
    1, beside rank 1's decode of 1 and then 3 rows (group batch 1, then 4),
    and whose rank 1's dummy prefill view at steps 2 and 3 runs beside rank
    0's prefill of 1 and then 6 rows (group batch 1, then 8)."""
    steps = path / "steps"
    steps.mkdir(parents=True)
    (path / "run.json").write_text("{}")
    (steps / "dp0.engine.json").write_text(json.dumps(ENGINE))
    ranks = [
        [
            _line(0, [[64, 64, False]]),
            _line(1, [[64, 64, False]]),
            _line(2, [[32, 32, False]]),
            _line(3, [[16, 16, False]] * 6),
        ],
        [
            _line(0, [[1, 100, True]], rung=1),
            _line(1, [[1, 100, True]] * 3, rung=4),
            _line(2, [[1, 1, False]], dummy=True),
            _line(3, [[1, 1, False]], dummy=True),
        ],
    ]
    for r, lines in enumerate(ranks):
        text = "".join(json.dumps(x) + "\n" for x in lines)
        (steps / f"dp{r}.jsonl").write_text(text)
    return path


def test_trace_parts_list_each_drafter_at_its_dp_group_s_batch(tmp_path):
    record = _record(tmp_path / "record")
    whole = population_shapes([str(record)], run_drafts=DRAFTS)
    widths = {s.width for s in whole if s.phase == "prefill"}
    assert {4, 8} <= widths  # group batches past the lines' own rows

    _parts().trace(tmp_path / "out", 2, [record])
    held = [
        set(population_shapes([str(p)], run_drafts=DRAFTS))
        for p in sorted((tmp_path / "out").iterdir())
    ]
    assert set().union(*held) == set(whole)
    assert sum(map(len, held)) == len(set(whole))  # no shape in two parts
