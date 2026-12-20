# SPDX-License-Identifier: MIT
"""An ``lmcache_offload`` prefill in sizing and the backtest: the entry every
start of a candidate naming one takes (`check.serving`), the prefill's CPU
tier read from it under the instance's variables (`size_inputs.inputs`), and
a roof4 grid point rebuilt with its run file's entry and, where its env
script defines ``role_env``, each side's variables as its sim script
exports them (`size.configuration`)."""

import json
from pathlib import Path

import pytest
from test_advice_size_backtest import EXPORTED, _grid, _inputs, _row, _sides
from test_advice_size_inputs import MACHINE, point, rank, started

from compass.engines.atom.advice import check, size_inputs
from compass.engines.atom.advice.size_inputs import SizeRefusal, inputs
from compass.tools.advice import size

#: The K3 Cell A fit's sizes, every Kimi-K3 grid point's entry: a chunk of
#: 1024 tokens a rank of TP8, and a state image.
ENTRY = {"chunk_size": 1024, "tensor_parallel_size": 8, "chunk_bytes": 2138112}
ENTRY |= {"lookup_s": [0.0, 0.0], "store_s": [0.0, 0.0], "load_s": [0.0, 0.0]}
STATE = {"state_bytes": 31583232, "state_store_s": 0.3, "state_load_s": 0.02}
#: Kimi-K3's prefill variables (env_kimi.sh's role P8) that size its tier.
OFFLOADING = {
    "ATOM_KV_OFFLOAD": "lmcache",
    "LMCACHE_LOCAL_CPU": "True",
    "LMCACHE_MAX_LOCAL_CPU_SIZE": "224",
    "LMCACHE_CHUNK_SIZE": "1024",
    "OFFLOAD_STATE_CPU_SIZE": "128",
}
#: The roles a grid's env script names, as env_kimi.sh's do.
ROLES = """
role_env() { case $1 in P8) echo C=8 F=1 ;; D8) echo E=8 ;; esac; }
case_of() { case $1 in M1) echo 1 1 P8 D8 ;; esac; }
"""


def _serving(candidate, at):
    one = {"instances": point()["instances"], "counts": {"prefill": 1, "decode": 1}}
    return check.serving(MACHINE, candidate, one, size_inputs.ROOFLINE, "/s", at)[0]


def test_a_candidate_s_offload_entry_reaches_its_start_and_none_starts_as_before(
    tmp_path,
):
    bare = {"name": "pd", "deployment": "1p1d"}
    without = _serving(bare, tmp_path / "at")
    named = _serving(bare | {"lmcache_offload": "/e.json"}, tmp_path / "at")
    at = named.index("--lmcache-offload")
    assert named[at + 1] == "/e.json" and at < named.index("--prefill")
    assert named[:at] + named[at + 2 :] == without
    single = {"instances": {"server": {"args": ["--model", "/m"], "env": {}}}}
    command, _ = check.serving(
        MACHINE,
        {"name": "s", "deployment": "single", "lmcache_offload": "/e.json"},
        single,
        size_inputs.ROOFLINE,
        "/s",
        tmp_path / "one",
    )
    assert command[command.index("--lmcache-offload") + 1] == "/e.json"


@pytest.mark.parametrize(
    "fields, tier, less",
    [
        # 224 GiB less the 128 GiB state tier, in 2,138,112-byte chunks.
        (STATE, 48210 * 1024, True),
        # No state tier priced: the whole pool.
        ({}, 112490 * 1024, False),
        # One chunk size a rank: the largest is read.
        ({"chunk_bytes": [2138112] * 7 + [2 * 2138112]}, 56245 * 1024, False),
    ],
)
def test_an_offloading_prefill_s_tier_is_its_entry_s_chunks_in_its_pool(
    tmp_path, fields, tier, less
):
    path = tmp_path / "entry.json"
    path.write_text(json.dumps(ENTRY | fields))
    at = started(tmp_path / "s")
    got = inputs(at, MACHINE, {"lmcache_offload": str(path)}, point(OFFLOADING), [])
    assert got["tier"].value == tier
    source = got["tier"].source
    assert source.startswith("LMCACHE_MAX_LOCAL_CPU_SIZE 224 GiB")
    assert ("less OFFLOAD_STATE_CPU_SIZE 128 GiB" in source) == less
    assert f"over {path}'s chunk_bytes" in source


@pytest.mark.parametrize(
    "case, said",
    [
        ("pipelined", "a pipelined prefill's lmcache_offload pool is shared"),
        ("no room", "LMCACHE_MAX_LOCAL_CPU_SIZE 128 GiB less OFFLOAD_STATE_CPU_SIZE"),
    ],
)
def test_a_tier_this_cannot_read_is_refused_naming_the_prefill_and_its_arguments(
    tmp_path, case, said
):
    path = tmp_path / "entry.json"
    path.write_text(json.dumps(ENTRY | STATE))
    env = OFFLOADING
    more = [rank("P", stage=1)] if case == "pipelined" else []
    if case == "no room":
        env = OFFLOADING | {"LMCACHE_MAX_LOCAL_CPU_SIZE": "128"}
    pd = point(env)
    args = " ".join(pd["instances"]["prefill"]["args"])
    at = started(tmp_path / "s", more=more)
    with pytest.raises(SizeRefusal, match=f"^prefill side {args}: CPU tier: {said}"):
        inputs(at, MACHINE, {"lmcache_offload": str(path)}, pd, [])


def _kimi_like(tmp_path, *points):
    """`_grid`'s roof4 grid, its env script defining ``role_env`` and each
    point's run file holding `ENTRY` as its ``lmcache_offload`` entry."""
    summaries, traces = _grid(tmp_path, *points)
    env = summaries.parent / "bin" / "env_m.sh"
    env.write_text(env.read_text() + ROLES)
    for ran in summaries.parent.glob("results/*/run.json"):
        recorded = json.loads(ran.read_text())
        recorded["run_file"]["lmcache_offload"] = ENTRY | STATE
        ran.write_text(json.dumps(recorded))
    return summaries, traces


def test_a_grid_defining_role_env_rebuilds_each_side_s_variables_and_its_entry(
    tmp_path,
):
    offloading = ["--lmcache-offload", "/gone/k.json"]
    summaries, traces = _kimi_like(tmp_path, (_row("m_c8", gpus=8), offloading, 2))
    row = json.loads((summaries / "g.jsonl").read_text())
    point = size.configuration(row, summaries, tmp_path / "out")
    roles = {"PREFILL_ENV": "C=8 F=1", "DECODE_ENV": "E=8", "TRACES": str(traces)}
    p_env = EXPORTED | roles | {"C": "8", "F": "1", "D": "4"}
    d_env = EXPORTED | roles | {"E": "8"}
    del d_env["A"]
    assert point.instances["prefill"]["env"] == p_env
    assert point.instances["decode"]["env"] == d_env
    entry = tmp_path / "out" / "entries" / "m_c8.lmcache_offload.json"
    assert point.offload == str(entry)
    assert json.loads(entry.read_text()) == ENTRY | STATE
    candidate = size._candidate(point)
    assert candidate["lmcache_offload"] == str(entry)
    assert candidate["mooncake_store"] == point.entry
    one = {"instances": point.instances, "counts": {"prefill": 1, "decode": 1}}
    command, _ = check.serving(
        point.machine, candidate, one, size_inputs.ROOFLINE, "/task", tmp_path / "at"
    )
    assert command[command.index("--lmcache-offload") + 1] == str(entry)
    assert _sides(command)["prefill"] == (p_env, point.instances["prefill"]["args"])
    unknown = row | {"tag": "m_c8", "case": "M9"}
    with pytest.raises(ValueError, match="case_of names no roles for case M9"):
        size.configuration(unknown, summaries, tmp_path / "other")


def test_an_offloading_pair_starts_once_with_its_run_file_s_entry(
    tmp_path, monkeypatch
):
    starts = []
    monkeypatch.setattr(size_inputs, "start", lambda *a: starts.append(a[1]))
    monkeypatch.setattr(size_inputs, "inputs", lambda *a: _inputs(10.0))
    offloading = ["--lmcache-offload", "/gone/k.json"]
    summaries, _ = _kimi_like(
        tmp_path,
        (_row("m_1p_c8", gpus=6), offloading, 1),
        (_row("m_2p_c8", gpus=8), offloading, 2),
    )
    points = tmp_path / "points.json"
    points.write_text(json.dumps({"M": {"pair": ["m_1p_c8", "m_2p_c8"]}}))
    out = tmp_path / "out"
    size.main(
        ["--backtest", str(summaries), "--points", str(points)]
        + ["--store", "/s", "/task", "--out", str(out)]
    )
    (candidate,) = starts
    assert json.loads(Path(candidate["lmcache_offload"]).read_text()) == ENTRY | STATE
