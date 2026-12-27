# SPDX-License-Identifier: MIT
"""The M3.1 1P1D decode side: decode admission (`pd_admission`) over the simulated connector, as over Mooncake's
consumer; `deploy.sh`'s per-side kv settings (PREFILL_KV_EXTRA / DECODE_KV_EXTRA); the KV pool pinned to the real
record's count (``COMPASS_KV_BLOCKS``); a finished receive reported N polls late (``COMPASS_KV_RECV_POLLS``); a
write landed (``ATOM_PD_MINIMAX_LANDING``) only where ATOM lands it, each stage's at what its own layers and draft land.

The engines are `test_kv_remote_prefill`'s (real schedulers stepped in `EngineCore`'s order on scripted clocks); the
deployment is `test_deploy_sh`'s planted one."""

import gzip
import importlib.util
import json
import shutil
import signal
import subprocess
from types import SimpleNamespace

import pytest
from test_deploy_sh import _until, argv, planted  # noqa: F401  a fixture
from test_dp_slice import DP_MACHINE
from test_kv_remote_prefill import PROMPT, SEND, R, admit, at, geometry, pd, prefilled  # noqa: F401  fixtures
from test_pd_planned_block import BUILD, CUT_STAGES, CUT_WRITES, TREE, build_each
from test_pd_planned_block import _connector, publish, served  # noqa: F401  a fixture
from test_run_modules_dspark_draft import DRAFT
from test_run_modules_dspark_draft import M3 as M3_CONFIG

from compass.engines.atom import run as compass_run
from compass.engines.atom.kv import connector
from compass.engines.atom.runner import overrides
from atom.config import ParallelConfig
from atom.kv_transfer.disaggregation.pd_admission import PdAdmissionController
from atom.kv_transfer.disaggregation.sharded_transfer import consumer_head_slices
from atom.kv_transfer.disaggregation.types import PageUnitSpec, pair_units
from atom.model_engine.sequence import SequenceStatus

# -- pd_admission --------------------------------------------------------------------------------------------------


def _config(engine):
    """What `PdAdmissionController.from_config` reads of a decode's config."""
    return SimpleNamespace(
        kv_transfer_config={"pd_admission": {"enabled": True}}, pipeline_parallel_size=1,
        decode_context_parallel_size=1, prefill_context_parallel_size=1, sequence_parallel_size=1,
        parallel_config=SimpleNamespace(), pool_entry_bytes={"kv": 1000}, pool_entries_per_req={},
        num_kvcache_blocks=engine.block_manager.kv.num_blocks,
    )  # fmt: skip


def test_a_simulated_decode_admits_a_receive_and_prefill_does_not(pd):  # noqa: F811
    assert pd.d.kv_connector.supports_pd_admission and not pd.p.kv_connector.supports_pd_admission
    made = PdAdmissionController.from_config(_config(pd.d), pd.d.kv_connector, pd.d.block_manager, first_decode_tokens=1)
    assert made is not None and made.block_bytes == 1000
    with pytest.raises(ValueError, match="requires a Mooncake consumer"):
        PdAdmissionController.from_config(_config(pd.p), pd.p.kv_connector, pd.p.block_manager, first_decode_tokens=1)


def test_the_receive_range_is_the_prompt_less_a_lined_up_prefix(pd, seq_factory):  # noqa: F811
    (x,) = prefilled(pd, 1, R)
    params = dict(x.kv_transfer_params_output)
    seq = seq_factory(PROMPT, kv_transfer_params=params)
    blocks, d = len(params["remote_block_ids"]), pd.d.kv_connector
    assert [d.pd_receive_block_offset(seq, blocks, hit) for hit in (0, 1, blocks)] == [0, 1, 0]  # a whole hit: 0
    assert pd.p.kv_connector.pd_receive_block_offset(seq, blocks, 1) is None
    other = seq_factory(PROMPT, kv_transfer_params=params | {"block_size": 64})
    assert d.pd_receive_block_offset(other, blocks, 1) == 0, "pages do not line up"


def test_a_receive_past_the_byte_budget_waits_for_the_one_pending(pd, seq_factory):  # noqa: F811
    """Two prefilled requests reach decode together under a budget of one request's receive: the first is admitted
    and parked for its write, the second deferred, holding no blocks."""
    xs = prefilled(pd, 2, R)
    at(pd.rt_d, SEND)
    ys = [seq_factory(PROMPT, kv_transfer_params=dict(x.kv_transfer_params_output)) for x in xs]
    blocks = len(xs[0].kv_transfer_params_output["remote_block_ids"])
    pd.d.pd_admission = PdAdmissionController(blocks * 1000, 1000, pd.d.kv_connector, pd.d.block_manager)
    for y in ys:
        pd.d.add(y)
    admit(pd.d)
    assert ys[0].status is SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert ys[1].status is SequenceStatus.WAITING and not ys[1].block_table
    assert pd.d.pd_admission.pending_bytes == blocks * 1000 and pd.d.pd_admission.deferred["bytes"] == 1


# -- deploy.sh: each side's kv settings ----------------------------------------------------------------------------

ADMISSION = {"pd_admission": {"enabled": True, "max_pending_kv_fraction": 0.15, "num_reserved_decode_tokens": 512}}
RECIPE = {"protocol": "rdma"}  # the M3.1 recipe's P_KV_EXTRA: no simulated connector takes it


def test_a_simulated_run_keeps_of_each_side_s_kv_settings_only_what_its_connector_honours(tmp_path, planted):  # noqa: F811
    env, flags = planted
    done = subprocess.run(argv(tmp_path, flags), env={**env, "DECODE_KV_EXTRA": "[1]"}, cwd=tmp_path,
                          capture_output=True, text=True, check=False, timeout=60)  # fmt: skip
    assert done.returncode == 2 and "DECODE_KV_EXTRA is no JSON object: [1]" in done.stderr
    env |= {"PREFILL_KV_EXTRA": json.dumps(RECIPE), "DECODE_KV_EXTRA": json.dumps({**ADMISSION, "ib_device": "rdma4"})}
    d = tmp_path / "d"
    script = subprocess.Popen(argv(tmp_path, flags), env=env, cwd=tmp_path, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True)  # fmt: skip
    try:
        _until(d / "server.json", script)
    finally:
        script.send_signal(signal.SIGTERM)
        _, err = script.communicate(timeout=60)
    p, dk = (json.loads(json.loads((d / f"{n}.argv.json").read_text())[-1]) for n in ("prefill", "decode"))
    assert (p["kv_role"], dk["kv_role"], p["kv_connector"], dk["kv_connector"]) == (
        "kv_producer", "kv_consumer", "compass", "compass")
    assert dk["pd_admission"] == ADMISSION["pd_admission"] and "pd_admission" not in p
    assert "ib_device" not in dk and "protocol" not in p
    assert "DECODE_KV_EXTRA leaves ['ib_device'] out" in err and "PREFILL_KV_EXTRA leaves ['protocol'] out" in err


# -- COMPASS_KV_BLOCKS: a pin may only lower the sized pool --------------------------------------------------------


class _Sized:
    def get_num_blocks(self):
        return {"num_kvcache_blocks": 100, "pool_entries": {"kv": 100, "index": 7}, "state_runtime": None}


class _Runner(overrides.NonAllocatingRunner, _Sized):
    def __init__(self):
        self.config = SimpleNamespace(disagg_is_decode=False)
        self.compass_readings = object()


def test_kv_blocks_pins_the_pool_to_the_real_record_s_count_and_only_lowers_it(monkeypatch):
    monkeypatch.setattr(overrides, "SizedKVPool", lambda **kw: SimpleNamespace(table=lambda: "", **kw))
    monkeypatch.setattr(overrides, "publish_planned_transfer", lambda runner: None)
    monkeypatch.delenv(overrides.KV_BLOCKS, raising=False)
    assert _Runner().get_num_blocks()["num_kvcache_blocks"] == 100
    monkeypatch.setenv(overrides.KV_BLOCKS, "80")
    runner = _Runner()
    reply = runner.get_num_blocks()
    assert reply["num_kvcache_blocks"] == 80 and reply["pool_entries"] == {"kv": 80, "index": 7}
    assert runner.kv_pool_sizing.num_kvcache_blocks == 80 and "state_runtime" in reply
    monkeypatch.setenv(overrides.KV_BLOCKS, "120")
    with pytest.raises(overrides.RunnerRefusal, match="may only lower it"):
        _Runner().get_num_blocks()


# -- COMPASS_KV_RECV_POLLS: a receive reported N polls after the first that reached it --------------------------


def _polls(n):
    st = SimpleNamespace(
        _take_write_requests=lambda: None, _jobs=(), _queued=[], _dummies=0, _polled_queued=False, _done_socks={},
        is_producer=False, _shared=False, _fabric_mode=None, _due={"a": 1.0, "b": 2.0}, _recv_polls=n, _held=[],
        _snapshot=[], _rt=None, _sends={}, _notices=[], _failed={}, _failed_snapshot=[],
    )  # fmt: skip
    out = []
    for t in (1.0, 2.0, 3.0, 4.0, 5.0):
        st._rt = SimpleNamespace(read_clock=lambda t=t: t, now=t)
        got = connector.SimulatedKVConnectorScheduler.process_completions(
            st, SimpleNamespace(finished_recving=set(), failed_recving=set())
        )
        out.append(sorted(got.finished_recving))
    return out


def test_recv_polls_reports_a_receive_that_many_polls_late():
    assert connector.RECV_POLLS == "COMPASS_KV_RECV_POLLS"
    assert _polls(1) == [[], ["a"], ["b"], [], []]  # unset: one poll behind, as the engine's aggregation reads it
    assert _polls(3) == [[], [], [], ["a"], ["b"]]


# -- ATOM_PD_MINIMAX_LANDING: a write landed only where ATOM lands it ---------------------------------------------

M3 = SimpleNamespace(architectures=["MiniMaxM3SparseForCausalLM"])


@pytest.mark.parametrize(
    "hf, dcp, lands", [(M3, 1, True), (M3, 2, False), (None, 1, False)], ids=["minimax-m3", "dcp2", "other-model"]
)
def test_a_wider_decode_takes_the_write_landed_only_where_atom_lands_it(  # noqa: F811
    served, tmp_path, monkeypatch, hf, dcp, lands
):
    """With ATOM's landing switch on, a TP4 decode under DP attention, which no head cut serves, takes a TP1
    prefill's write landed, its TP times its block per prefill block, only where ATOM's connector lands it
    (`staging_config.minimax_landing_admitted`: MiniMax-M3 without DCP). On any other model, or under DCP, the two
    sides' blocks are compared as without the switch, and refused."""
    monkeypatch.setenv("ATOM_PD_MINIMAX_LANDING", "1")
    served(machine=DP_MACHINE, **{compass_run.PREFILL_PP: 4})
    for k, block in enumerate(CUT_STAGES):
        publish(tmp_path, f"engine-P-pp{k}", block)
    publish(tmp_path, "engine-D", 1200, tp=4, heads_tp=1)
    config = {"hf_config": hf, "decode_context_parallel_size": dcp}
    if lands:
        assert [m.bytes_per_block for m in _connector("kv_consumer", **config)._transfer] == CUT_WRITES
        return
    with pytest.raises(ValueError, match="engine-D at TP 4 .* 1200 B and engine-P"):
        _connector("kv_consumer", **config)


def test_a_heads_cut_decode_takes_the_write_landed_not_rank_by_rank(served, tmp_path, monkeypatch):  # noqa: F811
    """Where ATOM lands a MiniMax-M3 write, a TP4 decode that cuts its heads four ways takes it landed as well, its TP
    times its block per prefill block: the landing, not a TP1 prefill's rank-by-rank writes (`_rank_writes`), prices
    a decode's block wherever ATOM lands."""
    monkeypatch.setenv("ATOM_PD_MINIMAX_LANDING", "1")
    served(machine=DP_MACHINE, **{compass_run.PREFILL_PP: 4})
    for k, block in enumerate(CUT_STAGES):
        publish(tmp_path, f"engine-P-pp{k}", block)
    publish(tmp_path, "engine-D", 1200, tp=4, heads_tp=4)
    config = {"hf_config": M3, "decode_context_parallel_size": 1}
    assert [m.bytes_per_block for m in _connector("kv_consumer", **config)._transfer] == CUT_WRITES


# -- a landed write, stage by stage --------------------------------------------------------------------------------

#: The bytes a block lands from each stage of M3.1's recipe, as a recorded
#: prefill wrote them: a write to each of four decode ranks, of 442,368 B from
#: the first three stages and 500,736 B from the last, which holds fewer target
#: layers and the draft.
LANDED = [4 * 442_368] * 3 + [4 * 500_736]
#: The same four blocks at one factor, each stage's its block's share of them.
SHARED = [1_716_580] * 3 + [2_161_619]

#: `BUILD` for one rank of a pair that drafts: at its cell's TP, on the prefill
#: stage its root's name ends in. It publishes what a simulated connector
#: prices, then prints the PAGE units ATOM's runner hands a Mooncake connector.
RANK = (
    BUILD.replace(
        'declared["group"] = driverless.group(1, parallel.data_parallel_size)',
        """
import atom.utils.backends  # torch's inductor fails to import in the fake mode
from atom.model_engine import model_runner
stage = parallel.pipeline_parallel_rank = int(root.partition("engine-P-pp")[2] or 0)
driverless.group(config.tensor_parallel_size, 1, config.pipeline_parallel_size, stage)
# This stage stands for every stage: there is no other to agree with.
model_runner.kv_blocks_differ_across_ranks = lambda config: False
model_runner.ModelRunner._agree_pipeline_transfer = lambda self, transfer: None
""",
    )
    + """
runner.compass_block_file = pathlib.Path(out)
publish_planned_transfer(runner)
units = []
def handed(data, config, tensors, **kwargs):
    for page in tensors.pages:
        spec, width = vars(page.unit_spec), page.region.unit_bytes
        units.append([spec, page.head_major_runs, width])
model_runner.set_kv_cache_data = handed
with forward._patches(recorder), fake, torch.inference_mode():
    runner.allocate_kv_cache(runner.pool_plan.paged_entries)
print(json.dumps({"units": units}))
"""
)


@pytest.fixture(scope="module")
def recipe(tmp_path_factory):
    """By engine of M3.1's recipe, the PAGE units of its rank and the file its
    runner published: a TP1 prefill in stages of 16, 16, 16 and 12 layers and a
    TP4 decode, KV and index in NVFP4, both with the DSpark draft of five fp8
    layers, which a prefill holds on its last stage. Each is built in a process
    of its own."""
    root, layers = tmp_path_factory.mktemp("recipe"), 60
    sparse = {"use_sparse_attention": True, "sparse_attention_freq": [1] * layers}
    target = M3_CONFIG | {
        "num_hidden_layers": layers,
        "moe_layer_freq": [0] * layers,
        "sparse_attention_config": M3_CONFIG["sparse_attention_config"] | sparse,
    }
    taps = {"num_hidden_layers": 5, "dspark_target_layer_ids": [3, 17, 31, 45, 59]}
    for name, config in ("target", target), ("draft", DRAFT | taps):
        (root / name).mkdir()
        (root / name / "config.json").write_text(json.dumps(config))
    cell = (
        "--kv_cache_dtype nvfp4 --index-cache-dtype nvfp4 --block-size 128 "
        "--method dspark --num-speculative-tokens 7 --spec-decode-kv-cache-dtype fp8 "
        f"--draft-model {root}/draft"
    ).split()

    def built(names, role, *width):
        side = json.dumps({"kv_connector": "compass", "kv_role": role})
        configs = dict.fromkeys(names, root / "target" / "config.json")
        args = [*cell, "--kv-transfer-config", side, *width]
        return build_each(root, configs, RANK, args)

    with pytest.MonkeyPatch.context() as env:
        env.setenv("VLLM_PP_LAYER_PARTITION", "16,16,16,12")
        stages = [f"engine-P-pp{k}" for k in range(4)]
        prefill = built(stages, "kv_producer", "-tp", "1", "-pp", "4")
    return prefill | built(["engine-D"], "kv_consumer", "-tp", "4")


def _cut(stage: list, decode: list) -> int:
    """The bytes of a block of prefill stage `stage` ATOM's Mooncake connector
    writes the ranks of a TP4 `decode` between them: each unit to its
    counterpart (`pair_units`), a rank's heads of it or all of it
    (`consumer_head_slices`)."""
    ours, theirs = (
        [
            (PageUnitSpec(**spec), heads and (heads[0], tuple(heads[1])), width)
            for spec, heads, width in side
        ]
        for side in (stage, decode)
    )
    layers = [spec.layer for spec, *_ in ours]
    span = min(layers), max(layers) + 1
    pairs = pair_units([u[0] for u in ours], [u[0] for u in theirs], *span)
    moved = 0
    for (_, heads, width), c in zip(ours, pairs):
        _, their_heads, their_width = theirs[c]
        for rank in range(4):
            rows = consumer_head_slices(
                width, their_width, heads, their_heads, rank, 4, ""
            )
            moved += int(rows[:, 2].sum())
    return moved


def _priced(role: str = "kv_consumer", **config) -> list[int]:
    """The bytes a block of each stage is priced at by the engine of `role`,
    from the plans the run's engines published, on MiniMax-M3 without DCP,
    where ATOM's switch lands a write."""
    config |= {"hf_config": M3, "decode_context_parallel_size": 1}
    return [m.bytes_per_block for m in _connector(role, **config)._transfer]


def test_a_stage_lands_what_atom_cuts_of_its_own_layers_and_draft(
    served, tmp_path, monkeypatch, recipe  # noqa: F811
):
    """Each stage of M3.1's recipe is priced, from what its runners publish, at
    what ATOM's own connector code cuts from the units the same runners hand it:
    the bytes a recorded prefill wrote."""
    monkeypatch.setenv("ATOM_PD_MINIMAX_LANDING", "1")
    served(machine=DP_MACHINE, **{compass_run.PREFILL_PP: 4})
    for name, rank in recipe.items():
        shutil.copy(rank["published"], tmp_path / f"now-{name}.kv_block")
    decode = recipe["engine-D"]["units"]
    stages = [recipe[f"engine-P-pp{k}"]["units"] for k in range(4)]
    assert _priced() == [_cut(stage, decode) for stage in stages] == LANDED


#: What the draft adds to a block of the recipe's last stage, and the plan of a
#: rank of its TP4 decode.
DRAFTED = 675_840
DECODE = {"block": 1_827_840, "tp": 4, "draft_bytes": 168_960}


def _publish_prefill(tmp_path, drafted: int = DRAFTED) -> None:
    """Publish the recipe's four stages, `drafted` bytes of the last's the draft's."""
    stages = [(1_327_104, 0)] * 3 + [(995_328 + drafted, drafted)]
    for k, (block, draft) in enumerate(stages):
        publish(tmp_path, f"engine-P-pp{k}", block, draft_bytes=draft)


@pytest.mark.parametrize(
    "landing, decode, priced",
    [
        ("0", DECODE, SHARED),
        (
            "1",
            {"block": 5_652_480, "draft_bytes": DRAFTED},
            [1_327_104] * 3 + [1_671_168],
        ),
    ],
    ids=["rank-by-rank", "equal-tp"],
)
def test_a_draft_moves_no_price_where_atom_lands_no_write(
    served, tmp_path, monkeypatch, landing, decode, priced  # noqa: F811
):
    """Rank by rank, the landing switch off, each stage keeps its block's share
    of what the decode's ranks receive, and at equal TP its whole block, to the
    byte what each was before a plan named the draft's part."""
    monkeypatch.setenv("ATOM_PD_MINIMAX_LANDING", landing)
    served(machine=DP_MACHINE, **{compass_run.PREFILL_PP: 4})
    _publish_prefill(tmp_path)
    publish(tmp_path, "engine-D", **decode)
    assert _priced() == priced


@pytest.mark.parametrize(
    "drafted, decode, refused",
    [
        (DRAFTED, {"block": 1_658_880, "tp": 4}, (DRAFTED, 0)),
        (0, DECODE, (0, 168_960)),
        # The prefill's blocks outweigh what the two ranks hold between them:
        # the draft is still what is named.
        (DRAFTED, {"block": 2_764_800, "tp": 2}, (DRAFTED, 0)),
    ],
    ids=["prefill", "decode", "prefill-tp2"],
)
def test_a_landed_write_refuses_a_draft_on_one_side_alone(
    served, tmp_path, monkeypatch, drafted, decode, refused  # noqa: F811
):
    """ATOM lands a region only where both sides hold it (`pair_units`), so a
    draft the wider decode or the prefill lacks is refused, naming both sides
    and what each plans of one."""
    monkeypatch.setenv("ATOM_PD_MINIMAX_LANDING", "1")
    served(machine=DP_MACHINE, **{compass_run.PREFILL_PP: 4})
    _publish_prefill(tmp_path, drafted)
    publish(tmp_path, "engine-D", **decode)
    line = "engine-P plans {} B of a draft's KV in a block and engine-D {} B"
    with pytest.raises(ValueError, match=line.format(*refused)):
        _priced()


@pytest.mark.parametrize("tp", [4, 2])
def test_two_decodes_take_one_landed_write_or_are_refused(
    served, tmp_path, monkeypatch, tp  # noqa: F811
):
    """One prefill write prices every decode's transfer: a second decode at the
    first's TP takes it, one at TP2, whose ranks between them hold fewer copies
    of each layer's index, is refused."""
    monkeypatch.setenv("ATOM_PD_MINIMAX_LANDING", "1")
    pair = {"decode_instances": 2, "router_in_s": 2.0**-14}
    served(machine=DP_MACHINE, **{compass_run.PREFILL_PP: 4}, **pair)
    _publish_prefill(tmp_path)
    publish(tmp_path, "engine-D0", **DECODE)
    second = {4: DECODE, 2: {"block": 3_102_720, "tp": 2, "draft_bytes": 337_920}}
    publish(tmp_path, "engine-D1", **second[tp])
    # The prefill's last stage, which opens no socket for a decode's requests.
    last = ParallelConfig(pipeline_parallel_rank=3)
    prefill = {"pipeline_parallel_size": 4, "parallel_config": last}
    if tp == 4:
        assert _priced("kv_producer", **prefill) == LANDED
        return
    with pytest.raises(ValueError, match="1474560, 1781760] B .* 1769472, 2002944] B"):
        _priced("kv_producer", **prefill)


@pytest.mark.parametrize("named", [True, False], ids=["draft-named", "older-run"])
def test_serve_fit_replays_a_simulated_run_at_the_bytes_it_priced(tmp_path, named):
    """`serve_fit.py --sim` reads a simulated run's transfers from its prefill's
    log, each stage's bytes those the run priced a block at: with no part named
    the draft's, as before a plan named one, a stage's share of the whole."""
    script = TREE / "scripts" / "compass" / "serve_fit.py"
    spec = importlib.util.spec_from_file_location("serve_fit", script)
    serve_fit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve_fit)
    deploy, client = tmp_path / "deploy", tmp_path / "c1" / "artifacts"
    (deploy / "prefill").mkdir(parents=True)
    client.mkdir(parents=True)
    _publish_prefill(deploy)
    publish(deploy, "engine-D", **DECODE)
    for plan in [] if named else deploy.glob("*.kv_block"):
        held = json.loads(plan.read_text())
        del held["draft_bytes"]
        plan.write_text(json.dumps(held))
    (deploy / "prefill" / "server.log").write_text(
        "compass: KV transfer 7 served on stage 0, 2 blocks, from 1.0 to 1.5 "
        "simulated s\n"
    )
    with gzip.open(client / "profile_export_raw.jsonl.gz", "wt") as export:
        for start in (0, 2_000_000_000):
            sent = {"benchmark_phase": "profiling", "request_start_ns": start}
            print(json.dumps({"metadata": sent}), file=export)
    ((arrived, moved),) = serve_fit.sim_transfers(tmp_path, "c1")
    priced = LANDED if named else SHARED
    assert (arrived, moved) == (1.0, [(k, 2 * b) for k, b in enumerate(priced)])
