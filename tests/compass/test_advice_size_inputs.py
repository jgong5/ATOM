# SPDX-License-Identifier: MIT
"""Each side's sizing inputs, read from a 1P1D start's directory, the recipe
and one transfer's price; each side's prompt ceiling against the lanes'
longest prompt; and the backtest's own start of a shape pair.

A start's directory is written here as a start leaves it: each rank's size
record, each engine's prompt ceiling, TP rank 0 of the prefill's planned
transfer (`run.publish_transfer`) and the run file, its machine spec the
MI355X datasheet's over the tree's ``ionic-400g`` network file."""

import json
import tempfile
from pathlib import Path

import pytest
from test_advice_replay import _one_chain
from test_mooncake_store_lp import _entry
from test_mooncake_store_pp import _pp_entry

import compass.cost
from atom.entrypoints.openai.api_server import (
    ContextLengthError,
    _validate_pool_capacity,
)
from compass.cost import node
from compass.cost.artifacts import ArtifactStore
from compass.cost.kv_transfer import Scope, TransferModel
from compass.cost.records import RUN_FILE
from compass.cost.spec.fit_device import compose
from compass.engines.atom import run
from compass.engines.atom.advice import check
from compass.engines.atom.advice.size_inputs import (
    SizeRefusal,
    check_ceilings,
    inputs,
    start,
)
from compass.engines.atom.runner.overrides import CEILING_RECORD, SIZE_PROBE
from compass.tools.advice import __main__ as advice
from compass.tools.advice import replay

NETWORK = Path(compass.cost.__file__).parent / "networks" / "ionic-400g.json"
MACHINE = {"device": "mi355x", "ptl": "disabled", "network": str(NETWORK)}
PREFILL = ["-tp", "2", "--model", "/m", "--state-checkpoint-interval-tokens", "64"]
DECODE = ["-tp", "2", "--model", "/m", "--method", "mtp"]
ACCEPTED = ["--spec-decode-acceptance-length", "1.5"]
PIPELINED = ["-pp", "2", "--model", "/m"]
DP2 = ["-dp", "2", "--model", "/m", "--method", "mtp"]
#: The decode's kv settings, as deploy.sh merges them into its kv config.
ADMITS = {"DECODE_KV_EXTRA": json.dumps({"pd_admission": {"enabled": True}})}
#: Two chunks of a 20-token prompt, and a decode's steps of 1 to 4 rows.
CHUNKS = [(16, 0.1), (4, 0.02)]
ROWS = [0.01 * b for b in range(1, 5)]
DEFAULT = "atomesh's default (atom/mesh/src/cliargs.rs::CliArgs)"
#: Each engine's prompt ceiling `written` writes, past every prompt here.
CEILING = 10**9


def point(prefill_env=None, decode=DECODE + ACCEPTED, decode_env=ADMITS, **more):
    prefill = more.pop("prefill", PREFILL)
    return {
        "name": "pd-c8",
        "candidate": "pd",
        "counts": {"prefill": 1, "decode": 1},
        "instances": {
            "prefill": {"args": prefill, "env": prefill_env or {}},
            "decode": {"args": decode, "env": decode_env},
        },
    } | more


def spec():
    return compose(
        "mi355x", ArtifactStore(tempfile.mkdtemp()), "disabled", network_file=NETWORK
    )


def step(rows, query, seconds):
    return {"rows": rows, "query": query, "context": 30, "seconds": seconds}


def chunks(scale=1.0):
    return [step(1, q, s * scale) for q, s in CHUNKS]


def rows(scale=1.0):
    return [step(b, 2, s * scale) for b, s in enumerate(ROWS, 1)]


def rank(side, steps=None, stage=0, dp_rank=0, tp_rank=0, dp=1, **more):
    """A rank's size record: 1000 blocks of 16 tokens, 4096 bytes each, a
    2-block state checkpoint, eight slots; its designed steps priced, as TP
    rank 0 prices them, where `steps` is given."""
    record = {
        "side": side,
        "dp_rank": dp_rank,
        "tp_rank": tp_rank,
        "stage": stage,
        "blocks": 1000,
        "block_size": 16,
        "block_bytes": 4096,
        "pool_entries": {"kv": 1000, "state": 8},
        "pool_entry_bytes": {"kv": 4096, "state": 512},
        "pool_entries_per_req": {"state": 1},
        "checkpoint_units": 2,
        "dp": dp,
        "dcp": 1,
        "max_num_seqs": 8,
    } | more
    return record | ({"steps": {"8": steps}} if steps is not None else {})


def written(at: Path, records, planned) -> Path:
    """A start's directory as its ranks write it: each record beside its
    engine's clock file, and there its engine's prompt ceiling, `CEILING`;
    each prefill stage's planned block and slot (`planned`, by stage) beside
    its TP rank 0's, and the run file."""
    at.mkdir()
    for r in records:
        clock = f"now-engine-{r['side']}-pp{r['stage']}.dp{r['dp_rank']}"
        (at / f"{clock}.{r['tp_rank']}.size.json").write_text(json.dumps(r))
        ceiling(at, clock, r["side"], CEILING)
    for stage, (block, slot) in planned.items():
        planned_at = run._block_file(at / f"now-engine-P-pp{stage}.dp0.bin")
        run.publish_transfer(planned_at, block, 1, slot, slot_after_blocks=True)
    ran = {"machine": spec().echo(), "kv_link": "inter_node"}
    (at / RUN_FILE).write_text(json.dumps(ran))
    return at


def ceiling(at: Path, clock: str, side: str, tokens: int) -> None:
    """The prompt ceiling of `side`'s engine whose clock file is `clock`, in
    the start `at`: `tokens`."""
    record = {"side": side, "max_pool_tokens": tokens}
    (at / f"{clock}{CEILING_RECORD}").write_text(json.dumps(record))


def started(at: Path, refused=None, dp=1, more=()) -> Path:
    """A 1P1D start's directory, each side TP2 and the decode at DP `dp`, its
    third decode step refused with `refused` where given."""
    decode = rows()
    if refused:
        decode[2] = {"rows": 3, "query": 2, "context": 30, "refused": refused}
    records = [
        rank("P", chunks()),
        rank("P", tp_rank=1),
        rank("D", decode, dp=dp),
        rank("D", tp_rank=1, dp=dp),
        *more,
    ]
    return written(at, records, {0: (4096, 512)})


def test_a_start_serves_its_point_on_the_roofline_under_the_probe_till_each_rank_writes(
    tmp_path, monkeypatch
):
    seen = {}

    class Started:
        def end(self):
            seen["ended"] = True

    def launched(command, env, at, until):
        seen.update(command=command, env=env)
        at.mkdir()
        for name in ("P0.0", "P0.1", "P1.0", "P1.1", "D.0", "D.1"):
            assert not until()
            (at / f"now-engine-{name}.size.json").write_text("{}")
        assert until()
        return Started()

    monkeypatch.setattr(node, "launched", launched)
    at, probe = tmp_path / "start", tmp_path / "probe.json"
    candidate = {"name": "pd", "deployment": "pd"}
    two = point(counts={"prefill": 2, "decode": 1})
    start(MACHINE, candidate, two, "/store", probe, at)
    command = seen["command"]
    assert command[:3] == [check.DEPLOY, at, "run"]
    assert command.count("--prefill") == 2 and command.count("--decode") == 1
    assert "--step-roofline" in command and "--step-linear" not in command
    assert command[command.index("--network") + 1] == str(NETWORK)
    assert command[command.index("--router") + 2 :] == list(check.ROUTER)
    assert seen["env"] == ADMITS | {SIZE_PROBE: str(probe)} and seen["ended"]


def test_each_side_s_pool_and_prices_carry_their_values_and_sources(tmp_path):
    got = inputs(started(tmp_path / "s"), MACHINE, {}, point(), [])
    # A prefill keeps 4 blocks of tokens and a 2-block checkpoint every 64.
    assert got["prefill.kv"].value == pytest.approx(16000 * 4 / 6)
    assert (
        "less 2 blocks a state checkpoint every 64 tokens" in got["prefill.kv"].source
    )
    assert got["decode.kv"].value == 16000
    sides = [
        got[f"{s}.{k}"].value for s in ("prefill", "decode") for k in ("slots", "dp")
    ]
    assert sides == [8, 1, 8, 1]
    assert got["prefill.gpus"].value == got["decode.gpus"].value == 2
    assert got["mu"].value == {"8": pytest.approx(20 / 0.12)}
    assert got["itl"].value == {"8": pytest.approx([s / 1.5 for s in ROWS])}
    assert "--spec-decode-acceptance-length 1.5" in got["itl"].source
    # ATOM's controller's own default: 0.15 of the pool, no reserve.
    assert got["admission"].value == (pytest.approx(0.15), 0)


def test_a_side_reads_its_slowest_stage_and_dp_rank_and_its_fewest_blocks(tmp_path):
    none = {"checkpoint_units": 0}
    records = [
        rank("P", chunks(), **none),
        rank("P", chunks(1.5), stage=1, blocks=900, block_bytes=8192, **none),
        rank("D", rows(), dp=2),
        rank("D", rows(2.0), dp=2, dp_rank=1),
    ]
    at = written(tmp_path / "s", records, {0: (4096, 0), 1: (8192, 0)})
    pd = point(prefill=PIPELINED, decode=DP2 + ACCEPTED)
    got = inputs(at, MACHINE, {}, pd, [])
    assert got["prefill.kv"].value == 900 * 16
    assert [got[f"decode.{k}"].value for k in ("kv", "slots", "dp")] == [32000, 16, 2]
    assert got["prefill.gpus"].value == got["decode.gpus"].value == 2
    # Stage 1 and DP rank 1 are the slower ones.
    assert got["mu"].value == {"8": pytest.approx(20 / (1.5 * 0.12))}
    assert got["itl"].value == {"8": pytest.approx([2 * s / 1.5 for s in ROWS])}
    fixed, a_token = got["transfer"].value
    model = TransferModel.from_spec(spec(), 8192, Scope.INTER_NODE)
    for blocks in (1, 10, 1000):
        assert fixed + blocks * 16 * a_token == pytest.approx(model.duration_s(blocks))


def test_the_router_s_words_name_its_policies_and_atomesh_s_defaults_the_rest(tmp_path):
    at = started(tmp_path / "s")
    got = inputs(
        at, MACHINE, {}, point(), ["--prefill-policy=round_robin", "--dp-aware"]
    )
    assert [got[k] for k in ("prefill_policy", "decode_policy", "threshold")] == [
        ("round_robin", "router --prefill-policy"),
        ("cache_aware", f"{DEFAULT} --policy"),
        (0.3, f"{DEFAULT} --cache-threshold"),
    ]
    assert got["dp_aware"].value is True
    got = inputs(
        at, MACHINE, {}, point(), ["--policy", "random", "--cache-threshold", "1"]
    )
    assert [got[k].value for k in ("prefill_policy", "decode_policy", "threshold")] == [
        "random",
        "random",
        1.0,
    ]
    assert got["dp_aware"].value is False


def test_with_no_router_words_given_the_candidate_s_blocks_give_them(tmp_path):
    at = started(tmp_path / "s")
    candidate = {"router": ["--dp-aware", "--cache-threshold", "0.5"]}
    got = inputs(at, MACHINE, candidate, point())
    assert got["dp_aware"].value is True
    assert got["threshold"] == (0.5, "router --cache-threshold")
    # A backtest point's recorded words, none here, stand for the candidate's.
    got = inputs(at, MACHINE, candidate, point(), [])
    assert got["dp_aware"].value is False
    assert got["threshold"] == (0.3, f"{DEFAULT} --cache-threshold")


def test_a_transfer_is_priced_as_the_simulated_connector_prices_one_on_the_network(
    tmp_path,
):
    got = inputs(started(tmp_path / "s"), MACHINE, {}, point(), [])
    fixed, a_token = got["transfer"].value
    # The slot follows the blocks in a second write.
    model = TransferModel.from_spec(spec(), 4096, Scope.INTER_NODE, 512, 0, True)
    for blocks in (1, 10, 1000):
        assert fixed + blocks * 16 * a_token == pytest.approx(model.duration_s(blocks))


def test_the_store_and_a_cpu_tier_are_read_in_tokens(tmp_path):
    # A DP-2 prefill of two TP ranks a DP rank.
    prefill = [
        rank("P", chunks() if tp == 0 else None, dp_rank=r, tp_rank=tp, dp=2)
        for r in (0, 1)
        for tp in (0, 1)
    ]
    records = [*prefill, rank("D", rows()), rank("D", tp_rank=1)]
    at = written(tmp_path / "s", records, {0: (4096, 512)})
    master = ["--rpc_thread_num=4", "--eviction_high_watermark_ratio=0.5"]
    for name, capacity in (("one", 1400), ("pooled", [1400, 1400, 1400, 700])):
        entry = _pp_entry(capacity_bytes=capacity, master=master)
        (tmp_path / f"{name}.json").write_text(json.dumps(entry))
    candidate = {
        "mooncake_store": str(tmp_path / "one.json"),
        "lmcache_server": ["--l1-size-gb", "1", "--eviction-policy", "LRU"],
    }
    got = inputs(at, MACHINE, candidate, point({"ATOM_KV_OFFLOAD": "lmcache_mp"}), [])
    # Four stages' chunks of 3, 3, 3 and 5 bytes, each of 256 tokens.
    assert got["store"].value == pytest.approx(1400 * 0.5 / (14 / 256))
    # One DP rank's two TP ranks, each a 4096-byte block of 16 tokens.
    assert got["tier"].value == 2**30 / (2 * 4096 / 16)
    assert inputs(at, MACHINE, {}, point(), [])["tier"].value == 0
    # A pool a writer rank: the last rank's pool holds the fewest tokens.
    pooled = {"mooncake_store": str(tmp_path / "pooled.json")}
    got = inputs(at, MACHINE, pooled, point(), [])
    assert got["store"].value == pytest.approx(700 * 0.5 / (5 / 256))
    # A size no float holds is refused by its field.
    for name in ("capacity_bytes", "chunk_bytes"):
        entry = _entry(master=master, **{name: 10**400})
        (tmp_path / "pooled.json").write_text(json.dumps(entry))
        with pytest.raises(SizeRefusal, match=f"Store: mooncake_store.{name} is 10"):
            inputs(at, MACHINE, pooled, point(), [])


def test_with_no_pd_admission_the_decode_admits_freely_and_needs_no_network(tmp_path):
    pd = point(decode_env={})
    got = inputs(started(tmp_path / "s"), {"device": "mi355x"}, {}, pd, [])
    assert got["admission"].value is None


@pytest.mark.parametrize(
    "case, side, said",
    [
        ("no record", "prefill", "pool record: the start wrote none"),
        ("refused", "decode", "step prices: at concurrency 8, the step of 3 rows"),
        ("no acceptance", "decode", "ITL: --method mtp states no --spec-decode"),
        ("no network", "decode", "transfer price: pd_admission holds a credit"),
        ("no capacity", "prefill", "CPU tier: lmcache server flags: the following"),
        ("affinity", "decode", "DP load balance: ATOM_DP_SESSION_AFFINITY keeps"),
        ("pipelined", "decode", "ITL: a pipelined decode's step is no one rank's"),
    ],
)
def test_each_missing_input_is_refused_naming_its_side_arguments_and_input(
    tmp_path, case, side, said
):
    at, machine, candidate, pd = tmp_path / "s", MACHINE, {}, point()
    if case == "no record":
        at.mkdir()
    else:
        refused = "cost:x" if case == "refused" else None
        stage = [rank("D", rows(), stage=1)] if case == "pipelined" else []
        started(at, refused, dp=2 if case == "affinity" else 1, more=stage)
    if case == "no acceptance":
        pd = point(decode=DECODE)
    if case == "no network":
        machine = {"device": "mi355x"}
    if case == "no capacity":
        pd = point({"ATOM_KV_OFFLOAD": "lmcache_mp"})
        candidate = {"lmcache_server": ["--eviction-policy", "LRU"]}
    if case == "affinity":
        pd = point(decode_env=ADMITS | {"ATOM_DP_SESSION_AFFINITY": "true"})
    args = " ".join(pd["instances"][side]["args"])
    with pytest.raises(SizeRefusal, match=f"^{side} side {args}: {said}"):
        inputs(at, machine, candidate, pd, [])


def atom_s_line(prompt: int, ceiling: int) -> str:
    """What ATOM's frontend answers a `prompt`-token prompt with on a pool
    holding at most `ceiling` tokens."""
    with pytest.raises(ContextLengthError) as refused:
        _validate_pool_capacity(prompt, ceiling)
    return str(refused.value)


def test_a_side_whose_least_engine_ceiling_is_below_the_prompt_refuses_with_atom_s_line(
    tmp_path,
):
    # A DP-2 decode whose DP rank 1's engine holds the shorter prompt.
    records = [rank("P", chunks()), rank("D", rows(), dp=2), rank("D", dp=2, dp_rank=1)]
    at = written(tmp_path / "s", records, {0: (4096, 512)})
    ceiling(at, "now-engine-D-pp0.dp0", "D", 16000)
    ceiling(at, "now-engine-D-pp0.dp1", "D", 14400)
    pd = point(decode=DP2 + ACCEPTED)
    check_ceilings(at, pd, 14400)
    args = " ".join(pd["instances"]["decode"]["args"])
    said = f"decode side {args}: prompt ceiling: {atom_s_line(14401, 14400)}"
    with pytest.raises(SizeRefusal) as refused:
        check_ceilings(at, pd, 14401)
    assert str(refused.value) == said
    assert "14400" in said and "14401" in said
    (tmp_path / "none").mkdir()
    with pytest.raises(SizeRefusal, match="^prefill side .*: prompt ceiling: the"):
        check_ceilings(tmp_path / "none", pd, 1)


def one_chain(tmp_path: Path):
    """A one-chain traces file in `tmp_path` and its replay's lanes at
    concurrency 8."""
    traces = tmp_path / "traces.jsonl"
    traces.write_text(json.dumps(_one_chain(50)) + "\n")
    return str(traces), replay.lanes(replay.chains(str(traces)), 8)


def searched(tmp_path: Path, traces: str, lanes, held: int) -> tuple[dict, dict]:
    """`_searches` over `lanes` of `traces` on a pd point at concurrency 8,
    started as `started` leaves it but for its prefill's engine, which holds
    `held` tokens: its searches and its states."""
    pd = point(counts=None, concurrency=8)
    expansion = {
        "candidates": [{"name": "pd"}],
        "points": [pd],
        "machine": MACHINE,
        "workload": {"traces": traces},
    }
    at = tmp_path / "s"
    if not at.exists():
        started(at)
    ceiling(at, "now-engine-P-pp0.dp0", "P", held)
    start = {"state": "searchable", "start": str(at)}
    found = {"pd": {"state": "searchable", "points": {"pd-c8": start}}}
    return advice._searches(expansion, found, {8: lanes}), found


def refusal_state(prompt: int, held: int) -> dict:
    """The pd candidate's state, refused on its prefill side holding `held`
    tokens against a `prompt`-token prompt."""
    said = (
        f"prefill side {' '.join(PREFILL)}: prompt ceiling: {atom_s_line(prompt, held)}"
    )
    return {"state": "refused", "why": [said], "made_by": [], "points": {}}


def test_sizing_refuses_a_pair_whose_instance_cannot_hold_the_lanes_longest_prompt(
    tmp_path,
):
    traces, lanes = one_chain(tmp_path)
    longest = max(e.request.isl for e in lanes.events)

    assert list(searched(tmp_path, traces, lanes, longest)[0]) == ["pd-c8"]
    searches, found = searched(tmp_path, traces, lanes, longest - 1)
    assert searches == {}
    assert found["pd"] == refusal_state(longest, longest - 1)


def test_a_warm_up_request_counts_toward_the_lanes_longest_prompt(tmp_path):
    traces, lanes = one_chain(tmp_path)
    counted = max(e.request.isl for e in lanes.events if e.counted)
    # A lane's first warm-up request, one token past every counted one.
    k, warm = next((k, e) for k, e in enumerate(lanes.events) if not e.counted)
    events = list(lanes.events)
    events[k] = warm._replace(request=warm.request._replace(isl=counted + 1))
    lanes = lanes._replace(events=tuple(events))

    searches, found = searched(tmp_path, traces, lanes, counted)
    assert searches == {}
    assert found["pd"] == refusal_state(counted + 1, counted)
