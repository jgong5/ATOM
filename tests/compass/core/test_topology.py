# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every LP's channel table comes from its engine's adapter.

`topology_base.json.xz` holds each run file the run module's `channel_table`
read in the tests that build one, with the table and members it gave, or the
error it raised, recorded before the builders moved to ATOM's adapter.
`compass.engines.topology` gives each the same. The traffic LP in
`compass_harness` builds its table there and imports no `atom` module.
"""

import ast
import json
import lzma
from pathlib import Path

import pytest

from compass import engines

HERE = Path(__file__).resolve().parent
CASES = json.loads(lzma.decompress((HERE / "topology_base.json.xz").read_bytes()))
HARNESS = HERE.parents[2] / "compass_harness" / "compass_harness"


def state(table, members) -> dict:
    """What a channel table declares, in its own order, and the members."""
    t = vars(table)
    return {
        "lps": [lp.name for lp in table.registry.ids()],
        "channels": [
            [c.name, c.source.name, c.target.name, c.lookahead_s, str(c.receive)]
            for c in t["_channels"].values()
        ],
        "offering": list(t["_offering"]),
        "quiet": list(t["_quiet"]),
        "promising": list(t["_promising"]),
        "paired": [lp.name for lp in t["_paired"]],
        "reactions": {
            lp.name: {k: dict(v) for k, v in r.items()}
            for lp, r in t["_reactions"].items()
        },
        "decode_lead": t["decode_lead"],
        "members": (
            None if members is None else {lp.name: m for lp, m in members.items()}
        ),
    }


@pytest.mark.parametrize("case", CASES, ids=range(len(CASES)))
def test_a_run_file_naming_no_engine_gets_the_table_it_got_before(case, monkeypatch):
    monkeypatch.delenv("OFFLOAD_MP_LOOKUP_THREAD", raising=False)
    for name, value in case["env"].items():
        monkeypatch.setenv(name, value)
    expected = case["expected"]
    if "error" in expected:
        with pytest.raises(Exception) as raised:
            engines.topology(case["run"])
        assert [type(raised.value).__name__, str(raised.value)] == expected["error"]
    else:
        assert state(*engines.topology(case["run"])) == expected


def test_a_run_file_naming_atom_gets_atom_s_table():
    case = next(c for c in CASES if "error" not in c["expected"])
    run = case["run"] | {"engine": "atom"}
    assert state(*engines.topology(run)) == case["expected"]


def test_no_harness_module_imports_atom():
    imported = {
        (path.name, name)
        for path in HARNESS.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        for name in (
            [a.name for a in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        )
        if name == "atom" or name.startswith("atom.")
    }
    assert not imported
