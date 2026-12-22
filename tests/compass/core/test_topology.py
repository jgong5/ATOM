# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every LP's channel table comes from its engine's adapter.

`topology_base.json.xz` holds each run file the run module's `channel_table`
read in the tests that build one, with the table and members it gave, or the
error it raised, recorded before the builders moved to ATOM's adapter; each
run file's machine has since gained the `device.vendor` the schema requires,
and each table a prefill frontend's refusal channels and reactions, `answer`.
`compass.engines.topology` gives each the same. It is a function of the run
file, the lmcache lookup thread included, and loads no `atom` module; the
traffic LP in `compass_harness` builds its table there and imports none.
"""

import ast
import json
import lzma
import subprocess
import sys
from pathlib import Path

import pytest

from compass import engines
from compass.core.runfile import ENV
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv import fabric
from compass.engines.atom.topology import LOOKUP_THREAD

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


def recorded(key: str) -> dict:
    """The first recorded run file that states `key` and gave a table."""
    return next(
        c["run"] for c in CASES if c["run"].get(key) and "error" not in c["expected"]
    )


def lmcache_run(lookup_thread: bool) -> dict:
    run = recorded("lmcache")
    return run | {"lmcache": run["lmcache"] | {LOOKUP_THREAD: lookup_thread}}


def fabric_run() -> dict:
    """A prefill-decode run whose ``fabric`` entry prices each decode rank's
    posts on the NIC model."""
    pool = {"owners": [{"node": "A", "nic": "rdma6"}], "requesters": ["P"]}
    return {
        "router_s": 0.0015,
        "router_in_s": 9e-6,
        "kv_write_req_s": 0.000106,
        "prefill_data_parallel_size": 2,
        "decode_data_parallel_size": 4,
        "fabric": {
            "nic_model": True,
            "store_owner_model": False,
            "topology": {
                "nodes": {"A": {"kind": "pit2-mi355x"}},
                "instances": {
                    "P": {"node": "A", "gpus": [4, 5]},
                    "D": {"node": "A", "gpus": [0, 1, 2, 3]},
                },
                "write_nic": "matched_rail",
                "store": {"model": "dsv41", "pools": [pool]},
            },
            "params": json.loads(fabric.PARAMS_FILE.read_text()),
        },
    }


#: Builds the table of the run file in argv[1] in a fresh interpreter, and
#: prints its LPs and every ``atom`` module then loaded.
LOADS = """
import json, sys
from compass import engines
table, _ = engines.topology(json.loads(sys.argv[1]))
print(json.dumps([
    [lp.name for lp in table.registry.ids()],
    sorted(m for m in sys.modules if m.partition(".")[0] == "atom"),
]))
"""


@pytest.mark.parametrize(
    "run, lp",
    [
        (CASES[0]["run"], "engine"),
        (lmcache_run(True), "lmcache"),
        (fabric_run(), "fabric"),
        (recorded("mooncake_store"), "mooncake_store"),
        (recorded("pipeline_parallel_size"), "engine-pp1"),
        (recorded("decode_lead"), "router"),
    ],
    ids=["plain", "lmcache", "fabric", "mooncake_store", "pipelined", "decode_lead"],
)
def test_the_topology_of_a_run_file_loads_no_atom_module(run, lp):
    out = subprocess.run(
        [sys.executable, "-c", LOADS, json.dumps(run)],
        cwd=HERE.parents[2],
        capture_output=True,
        text=True,
        check=True,
    )
    lps, loaded = json.loads(out.stdout)
    assert lp in lps and loaded == []


def test_the_lookup_thread_is_the_run_file_s_not_the_environment_s(monkeypatch):
    monkeypatch.setenv("OFFLOAD_MP_LOOKUP_THREAD", "1")
    off = state(*engines.topology(lmcache_run(False)))
    monkeypatch.delenv("OFFLOAD_MP_LOOKUP_THREAD")
    on = state(*engines.topology(lmcache_run(True)))
    assert off["offering"] == []
    assert set(on["offering"]) == {
        "frontend->engine:request#dp0",
        "lmcache->engine:lookup#dp0",
    }


@pytest.mark.parametrize(
    "stated, switch, refused",
    [
        (False, None, False),
        (True, "1", False),
        (False, "1", True),
        (True, None, True),
        (True, "0", True),
    ],
)
def test_a_launch_whose_lookup_thread_switch_disagrees_with_the_run_file_is_refused(
    stated, switch, refused, tmp_path, monkeypatch
):
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"bound_s": 10.0, "lmcache": {LOOKUP_THREAD: stated}}))
    monkeypatch.setenv(ENV, str(path))
    monkeypatch.delenv("OFFLOAD_MP_LOOKUP_THREAD", raising=False)
    if switch is not None:
        monkeypatch.setenv("OFFLOAD_MP_LOOKUP_THREAD", switch)
    if refused:
        with pytest.raises(ValueError, match="OFFLOAD_MP_LOOKUP_THREAD is"):
            compass_run.spec()
    else:
        assert compass_run.spec()["lmcache"] == {LOOKUP_THREAD: stated}


def test_a_lookup_thread_that_is_not_true_or_false_is_refused():
    run = lmcache_run(False)
    run["lmcache"][LOOKUP_THREAD] = 1
    with pytest.raises(TypeError, match="lookup_thread is 1"):
        engines.topology(run)
