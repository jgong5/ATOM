# SPDX-License-Identifier: MIT
"""Each side's sizing inputs, read from a 1P1D start's directory, the recipe
and one transfer's price; and the backtest's own start of a shape pair.

A start's directory is written here as a start leaves it: each rank's size
record, TP rank 0 of the prefill's planned transfer (`run.publish_transfer`)
and the run file, its machine spec the MI355X datasheet's over the tree's
``crs005-013-ionic`` network file."""

import json
import tempfile
from pathlib import Path

import pytest
from test_mooncake_store_pp import _pp_entry

import compass.cost
from compass.cost.artifacts import ArtifactStore
from compass.cost.spec.fit_device import compose
from compass.engines.atom import run
from compass.engines.atom.advice import check
from compass.engines.atom.advice.size_inputs import SizeRefusal, inputs, start
from compass.engines.atom.drive import serve
from compass.engines.atom.kv.transfer import Scope, TransferModel
from compass.engines.atom.runner.overrides import SIZE_PROBE

NETWORK = Path(compass.cost.__file__).parent / "networks" / "crs005-013-ionic.json"
MACHINE = {"device": "mi355x", "ptl": "disabled", "network": str(NETWORK)}
PREFILL = ["-tp", "2", "--model", "/m", "--state-checkpoint-interval-tokens", "64"]
DECODE = ["-tp", "2", "--model", "/m", "--method", "mtp"]
ACCEPTED = ["--spec-decode-acceptance-length", "1.5"]
#: The decode's kv settings, as deploy.sh merges them into its kv config.
ADMITS = {"DECODE_KV_EXTRA": json.dumps({"pd_admission": {"enabled": True}})}
#: Two chunks of a 20-token prompt, and a decode's steps of 1 to 4 rows.
CHUNKS = [(16, 0.1), (4, 0.02)]
ROWS = [0.01 * b for b in range(1, 5)]
DEFAULT = "atomesh's default (atom/mesh/src/cliargs.rs::CliArgs)"


def point(prefill_env=None, decode=DECODE + ACCEPTED, decode_env=ADMITS):
    return {
        "name": "pd-c8",
        "candidate": "pd",
        "counts": {"prefill": 1, "decode": 1},
        "instances": {
            "prefill": {"args": PREFILL, "env": prefill_env or {}},
            "decode": {"args": decode, "env": decode_env},
        },
    }


def spec():
    return compose(
        "mi355x", ArtifactStore(tempfile.mkdtemp()), "disabled", network_file=NETWORK
    )


def step(rows, query, seconds):
    return {"rows": rows, "query": query, "context": 30, "seconds": seconds}


def started(at: Path, refused=None, dp=1) -> Path:
    """A 1P1D start's directory, each side TP2, 1000 blocks of 16 tokens a
    rank and a 2-block state checkpoint, as its ranks write it."""
    at.mkdir()
    for side in ("P", "D"):
        for rank in range(2):
            record = {
                "side": side,
                "dp_rank": 0,
                "tp_rank": rank,
                "stage": 0,
                "blocks": 1000,
                "block_size": 16,
                "block_bytes": 4096,
                "pool_entries": {"kv": 1000, "state": 8},
                "pool_entry_bytes": {"kv": 4096, "state": 512},
                "pool_entries_per_req": {"state": 1},
                "checkpoint_units": 2,
                "dp": dp if side == "D" else 1,
                "dcp": 1,
                "max_num_seqs": 8,
            }
            if rank == 0:
                steps = (
                    [step(1, q, s) for q, s in CHUNKS]
                    if side == "P"
                    else [step(b, 2, s) for b, s in enumerate(ROWS, 1)]
                )
                if refused and side == "D":
                    steps[2] = {
                        "rows": 3,
                        "query": 2,
                        "context": 30,
                        "refused": refused,
                    }
                record["steps"] = {"8": steps}
            (at / f"now-engine-{side}.{rank}.size.json").write_text(json.dumps(record))
    block = run._block_file(at / "now-engine-P.bin")
    run.publish_transfer(block, 4096, 2, 512, slot_after_blocks=True)
    ran = {"machine": spec().echo(), "kv_link": "inter_node"}
    (at / serve.RUN_FILE).write_text(json.dumps(ran))
    return at


def test_a_start_serves_its_point_on_the_roofline_under_the_probe_till_each_rank_writes(
    tmp_path, monkeypatch
):
    seen = {}

    class Started:
        cpu_s = 12.5

        def end(self):
            seen["ended"] = True

    def launched(command, env, at, until):
        seen.update(command=command, env=env)
        at.mkdir()
        for name in ("P.0", "P.1", "D.0", "D.1"):
            assert not until()
            (at / f"now-engine-{name}.size.json").write_text("{}")
        assert until()
        return Started()

    monkeypatch.setattr(check, "launched", launched)
    at, probe = tmp_path / "start", tmp_path / "probe.json"
    candidate = {"name": "pd", "deployment": "pd"}
    assert start(MACHINE, candidate, point(), "/store", probe, at) == 12.5
    command = seen["command"]
    assert command[:3] == [check.DEPLOY, at, "run"]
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
    at = started(tmp_path / "s")
    master = ["--rpc_thread_num=4", "--eviction_high_watermark_ratio=0.5"]
    (tmp_path / "store.json").write_text(
        json.dumps(_pp_entry(capacity_bytes=1400, master=master))
    )
    candidate = {
        "mooncake_store": str(tmp_path / "store.json"),
        "lmcache_server": ["--l1-size-gb", "1", "--eviction-policy", "LRU"],
    }
    got = inputs(at, MACHINE, candidate, point({"ATOM_KV_OFFLOAD": "lmcache_mp"}), [])
    # Four stages' chunks of 3, 3, 3 and 5 bytes, each of 256 tokens.
    assert got["store"].value == pytest.approx(1400 * 0.5 / (14 / 256))
    # Two TP ranks' 4096-byte blocks of 16 tokens.
    assert got["tier"].value == 2**30 / (2 * 4096 / 16)
    assert inputs(at, MACHINE, {}, point(), [])["tier"].value == 0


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
    ],
)
def test_each_missing_input_is_refused_naming_its_side_arguments_and_input(
    tmp_path, case, side, said
):
    at, machine, candidate, pd = tmp_path / "s", MACHINE, {}, point()
    if case == "no record":
        at.mkdir()
    else:
        started(at, "cost:x" if case == "refused" else None, 2 if case == "affinity" else 1)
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
