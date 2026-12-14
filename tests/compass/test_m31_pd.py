# SPDX-License-Identifier: MIT
"""The M3.1 1P1D decode side: decode admission (`pd_admission`) over the simulated connector, as over Mooncake's
consumer; `deploy.sh`'s per-side kv settings (PREFILL_KV_EXTRA / DECODE_KV_EXTRA); the KV pool pinned to the real
record's count (``COMPASS_KV_BLOCKS``); a finished receive reported N polls late (``COMPASS_KV_RECV_POLLS``); a
write landed (``ATOM_PD_MINIMAX_LANDING``) only where ATOM lands it.

The engines are `test_kv_remote_prefill`'s (real schedulers stepped in `EngineCore`'s order on scripted clocks); the
deployment is `test_deploy_sh`'s planted one."""

import json
import signal
import subprocess
from types import SimpleNamespace

import pytest
from atom.compass.kv import connector
from atom.compass.runner import overrides
from test_deploy_sh import _until, argv, planted  # noqa: F401  a fixture
from test_dp_slice import DP_MACHINE
from test_kv_remote_prefill import (  # noqa: F401  fixtures
    PROMPT,
    SEND,
    R,
    admit,
    at,
    geometry,
    pd,
    prefilled,
)
from test_pd_planned_block import (  # noqa: F401  a fixture
    CUT_STAGES,
    CUT_WRITES,
    _connector,
    publish,
    served,
)

from atom.compass import run as compass_run
from atom.kv_transfer.disaggregation.pd_admission import PdAdmissionController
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
