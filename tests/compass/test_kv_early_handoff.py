# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's P/D early handoff (#3773 + #3976) through the simulated connector,
on two real schedulers.

As in `test_kv_remote_prefill.py`, a prefill and a decode engine, each a real
`Scheduler` with the connector's scheduler half on its own `LPRuntime`, are
stepped in `EngineCore`'s order (schedule, the forward and its return, the KV
poll, postprocess) under a scripted clock, here on a channel table that
declares early handoff: decode's write requests on ``kv_write_req`` and
prefill's publications on ``kv_ready``. Prefill's answer to its frontend goes
on the engine's output relay, which a list stands in for.
"""

from __future__ import annotations

import itertools
import json
import pathlib
from types import SimpleNamespace

import pytest
from conftest import MockConfig, atom_config_double
from test_kv_simulated_connector import BLOCK_SIZE, CONFIG_JSON, PEAKS, model_for
from transformers import PretrainedConfig

from atom.compass.backends import KvGeometry
from atom.compass.clock import LpId, prefill_decode_table
from atom.compass.clock.channels import DONE, ROUTER_REACTIONS, DecodeLead
from atom.compass.kv import TRANSFER_KEY, WRITE_REQ_KEY
from atom.compass.kv import connector as connector_module
from atom.compass.kv.connector import EARLY_ANSWER
from atom.compass.kv.handoff import SIMULATED_ENGINE_ID
from atom.compass.kv.transfer import Link
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams
from atom.utils import clock
from atom.utils.clock import LPRuntime

FIRST_TOKEN_ID = 7
#: Forty tokens, ten pages of four.
PROMPT = list(range(40))
PAGE = 4
L = 2.0**-10
KV = "engine-D->engine-P:kv_write_req"
READY = "engine-P->engine-D:kv_ready"
OUT = "engine-P->frontend-P:output#dp0"
TABLE = prefill_decode_table(
    admission_s=0.54e-3,
    ipc_s=L,
    stream_s=L,
    router_s=L,
    kv_write_req_s=L,
    early_handoff=True,
)
_PAIRS = itertools.count()


@pytest.fixture(scope="module")
def geometry():
    raw = json.loads(CONFIG_JSON.read_text())
    hf = PretrainedConfig.from_dict(raw["text_config"])
    return KvGeometry.from_hf_config(hf, block_size=BLOCK_SIZE)


class Script:
    """The clock authority: each clock request gets the next scripted grant."""

    def __init__(self):
        self.grants = []
        self.sent = []

    def send(self, request):
        self.sent.extend(request[2] if len(request) > 2 else ())

    def recv(self):
        return self.grants.pop(0)


class Relay:
    """The engine's output queue: what it was handed, at the engine's clock."""

    def __init__(self, rt):
        self.rt, self.items = rt, []

    def put(self, item):
        self.items.append((self.rt.now, item))

    def answers(self):
        return [(t, item[1][EARLY_ANSWER]) for t, item in self.items]


def runtime(lp, table=TABLE):
    rt = LPRuntime(LpId(lp), table, Script())
    rt.start_run()
    return rt


def at(rt, t, **released):
    """Move `rt`'s clock to `t`, releasing ``{channel: [(seq, arrival)]}``."""
    rt.conn.grants.append((t, {ch: list(v) for ch, v in released.items() if v}))
    rt.advance_to(t)


def connector(rt, monkeypatch, model, *, kv_role, address, early=True):
    monkeypatch.setattr(clock, "_installed", rt)
    monkeypatch.setattr(connector_module, "early_declared", lambda: early)
    kv = {
        "kv_connector": "compass",
        "kv_role": kv_role,
        TRANSFER_KEY: model,
        WRITE_REQ_KEY: address,
    }
    half = KVConnectorFactory.create_connector(
        atom_config_double(kv_transfer_config=kv, kv_cache_block_size=PAGE),
        role="scheduler",
    )
    monkeypatch.setattr(clock, "_installed", None)
    return half


def scheduler_with(half, **config):
    settings = {"num_kvcache_blocks": 100, "max_num_seqs": 4}
    settings.update(config)
    engine = Scheduler(MockConfig(**settings))
    engine.kv_connector = half
    bind = getattr(half, "bind_block_manager", None)
    if bind is not None:
        bind(engine.block_manager)
    return engine


def make_pd(geometry, monkeypatch, *, early=True, p_config=None, table=TABLE):
    model = model_for(geometry, PEAKS[0])
    address = f"inproc://early-{next(_PAIRS)}"
    rt_p, rt_d = runtime("engine-P", table), runtime("engine-D", table)
    rt_p.relays = {OUT: Relay(rt_p)}
    p = connector(
        rt_p, monkeypatch, model, kv_role="kv_producer", address=address, early=early
    )
    d = connector(
        rt_d, monkeypatch, model, kv_role="kv_consumer", address=address, early=early
    )
    return SimpleNamespace(
        model=model,
        rt_p=rt_p,
        rt_d=rt_d,
        relay=rt_p.relays[OUT],
        p=scheduler_with(p, **(p_config or {"max_num_batched_tokens": 16})),
        d=scheduler_with(d, max_num_batched_tokens=1000),
        kv_seq=itertools.count(),
        ready_seq=itertools.count(),
        told=[0],
    )


@pytest.fixture
def pd(geometry, monkeypatch):
    return make_pd(geometry, monkeypatch)


def free_ports(n: int) -> int:
    """The first of `n` consecutive ports free on this host now."""
    import random
    import socket

    for base in random.sample(range(20000, 30000, n), 200):
        held = []
        try:
            for port in range(base, base + n):
                sock = socket.socket()
                held.append(sock)
                sock.bind(("127.0.0.1", port))
            return base
        except OSError:
            continue
        finally:
            for sock in held:
                sock.close()
    raise RuntimeError(f"no {n} consecutive free ports")


def early_request(tid):
    """A prefill request the router asked to hand off early, as P's API
    server sends it to its engine (`_early_handoff_params`)."""
    return Sequence(
        PROMPT,
        PAGE,
        sampling_params=SamplingParams(max_tokens=1),
        kv_transfer_params={
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "chunked_transfer": True,
            "transfer_id": tid,
            "pd_early_handoff": True,
        },
    )


def relayed(tid, dp_rank=0):
    """What the router relays to decode from an early answer
    (`_early_handoff_answer`, `enrich_decode_kv`)."""
    return {
        "remote_host": f"{SIMULATED_ENGINE_ID}.invalid",
        "remote_handshake_port": 0,
        "remote_pp_size": 1,
        "block_size": PAGE,
        "dcp_size": 1,
        "remote_engine_id": SIMULATED_ENGINE_ID,
        "tp_size": 1,
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "chunked_transfer": True,
        "transfer_id": tid,
        "dp_rank": dp_rank,
        "remote_dp_rank": dp_rank,
        "remote_tp_size": 1,
    }


def p_step(pd, t, *, writes=(), device_end=None):
    """Prefill's step: schedule, the forward ending at `t` (releasing the write
    requests arriving `writes`) and its return, the KV poll, postprocess.
    Returns what prefill told decode's ranks on ``kv_ready`` during it."""
    result = pd.p.schedule()
    at(pd.rt_p, t, **{KV: [(next(pd.kv_seq), a) for a in writes]})
    batch = None if result is None else result[0]
    if batch is not None and batch.req_ids:
        pd.p.kv_connector.device_done(device_end)
    pd.p._update_from_kv_xfer_finished(KVConnectorOutput())
    if batch is not None and batch.req_ids:
        pd.p.postprocess(
            list(result[1].values()),
            ScheduledBatchOutput(
                req_ids=list(batch.req_ids),
                token_ids=[(FIRST_TOKEN_ID,)] * len(batch.req_ids),
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch,
        )
    return told(pd)


def told(pd):
    """What prefill told decode's ranks on ``kv_ready`` since last asked,
    sent with a clock call or still in the log."""
    sent = [e for e in pd.rt_p.conn.sent + pd.rt_p.send_log if e[0] == READY]
    new = [e for e in sent if e[1] >= pd.told[0]]
    pd.told[0] += len(new)
    return new


def d_step(pd, t, notices=()):
    """Decode's KV poll at `t`, releasing the publications arriving `notices`."""
    at(pd.rt_d, t, **{READY: [(next(pd.ready_seq), a) for a in notices]})
    pd.d._update_from_kv_xfer_finished(KVConnectorOutput())


def d_admit(pd, seq_factory, tid, t, notices=()):
    """Decode's request for early transfer `tid`, admitted at `t` (releasing
    the publications arriving `notices`); its write request's arrival at
    prefill."""
    at(pd.rt_d, t, **{READY: [(next(pd.ready_seq), a) for a in notices]})
    y = seq_factory(PROMPT, kv_transfer_params=relayed(tid))
    pd.d.add(y)
    pd.d.schedule()
    pd.d._update_from_kv_xfer_finished(KVConnectorOutput())
    (entry,) = [e for e in pd.rt_d.send_log if e[0] == KV]
    return y, entry[2]


# -- early handoff: prefill's admission and answer ------------------------


def test_an_early_source_is_answered_at_its_first_positive_prefill_step(pd):
    """The source allocates under the page rule, pins its pages and claims its
    send; its frontend is told to answer, on the output relay, at the schedule
    of the step that commits its first prefill tokens, once."""
    x = early_request("early-x")
    pd.p.add(x)
    assert pd.relay.items == [], "answered at its arrival"
    p_step(pd, 1.0)
    assert pd.relay.answers() == [(0.0, "early-x")]
    conn = pd.p.kv_connector
    assert conn._spec_pins == {str(x.id): len(x.block_table)}
    assert conn.should_defer_free(x)
    p_step(pd, 2.0)
    assert pd.relay.answers() == [(0.0, "early-x")], "answered twice"


def test_a_source_refused_or_queued_is_not_answered_and_reserves_nothing(
    geometry, monkeypatch, seq_factory
):
    """#3976: a request the page rule refuses, or one queued behind capacity,
    is not allocated and not answered, so decode learns nothing of it and no
    clock runs; once decode's write request reaches the pinned source, the
    refused one is admitted and answered."""
    pd = make_pd(
        geometry,
        monkeypatch,
        p_config={"max_num_batched_tokens": 64, "max_num_seqs": 2},
    )
    conn = pd.p.kv_connector
    conn._pool_pages = 15  # room for one source of ten pages before decode
    xs = [early_request(f"early-{k}") for k in range(3)]
    for x in xs:
        pd.p.add(x)
    out = p_step(pd, 1.0)
    assert [tid for _, tid in pd.relay.answers()] == ["early-0"]
    assert [x.status for x in xs[1:]] == [SequenceStatus.WAITING] * 2
    assert conn.admission_ready(xs[1]) is False, "the page rule admits it"
    assert [len(x.block_table) for x in xs[1:]] == [0, 0], "allocated unanswered"
    assert len(out) == 2, "a publication of the one answered and its end"
    # Decode reaches the first source: its pin goes, the next is admitted.
    _, a = d_admit(pd, seq_factory, "early-0", 1.5, [arr for _, _, arr in out])
    p_step(pd, 2.0, writes=[a])
    assert conn._spec_pins == {}
    p_step(pd, 3.0)
    assert [tid for _, tid in pd.relay.answers()] == ["early-0", "early-1"]


def test_an_undispatched_allocation_is_undone_by_cancel_preadmission(pd):
    """An allocation the step takes back before it is dispatched leaves no pin,
    claim or answer behind; once dispatched there is nothing to undo."""
    conn = pd.p.kv_connector
    x = early_request("early-x")
    x.block_table = [0, 1, 2]
    conn.update_state_after_alloc(x)
    assert conn._spec_pins == {str(x.id): 3} and conn.should_defer_free(x)
    conn.cancel_preadmission(x)
    assert conn._spec_pins == {} and not conn.should_defer_free(x)
    assert conn._pending_early_answers == {} and conn._by_transfer == {}
    conn.update_state_after_alloc(x)
    conn.build_connector_meta()
    conn.cancel_preadmission(x)
    assert conn._spec_pins == {str(x.id): 3}, "a dispatched allocation undone"


# -- early handoff: the transfer, priced per chunk ------------------------


def chunked_run(pd, seq_factory):
    """Prefill computes PROMPT in three forwards, 16 + 16 + 8 tokens, ending at
    1, 2 and 3; decode, told at once, posts its write request at 0.5, which
    prefill reads at its poll at 2. Returns decode's request, the write
    request's arrival, what prefill told decode, and when decode got ready."""
    x = early_request("early-x")
    pd.p.add(x)
    told = p_step(pd, 1.0)
    y, a = d_admit(pd, seq_factory, "early-x", 0.5)
    told += p_step(pd, 2.0, writes=[a])
    told += p_step(pd, 3.0)
    ready = None
    for t in [k / 64 for k in range(64, 64 * 5)]:
        d_step(pd, t, [arr for _, _, arr in told if arr <= t and arr > t - 1 / 64])
        pd.d.schedule()
        if y.status is SequenceStatus.RUNNING:
            ready = t
            break
    return x, y, a, told, ready


def test_decode_pulls_each_chunk_as_prefill_computes_it(pd, seq_factory):
    """Decode's write request arrives while prefill computes; each forward's
    pages move at its end (the first forward's, published before ``a``, also
    no earlier than ``a``) and the last at the prefill's end ``r``; decode is
    ready the notify latency after the last write, with the handoff."""
    _, y, _, told, ready = chunked_run(pd, seq_factory)
    assert [arrival for _, _, arrival in told] == [1.0 + L, 2.0 + L, 3.0 + L, 3.0 + L]
    m, bare = pd.model, pd.model.pages_only()
    blocks = len(y.block_table)  # the prompt's ten pages, and the first token's
    # Three writes on the pair's link, 4, 4 and 2 pages from 1, 2 and 3, then
    # the rest with the slot, from r = 3.
    link = Link(m)
    link.start(1.0, 4, bare)
    link.start(2.0, 4, bare)
    done = link.start(3.0, 2, bare)
    if blocks > 10 or m.slot_bytes or m.staging_bytes:
        done = max(done, link.start(3.0, blocks - 10))
    due = done + L
    assert ready is not None and due <= ready < due + 2 / 64
    legacy = 3.0 + L + m.duration_s(blocks) + L
    assert due < legacy, "no earlier than the legacy relay"
    assert y.kv_transfer_params["first_token_id"] == FIRST_TOKEN_ID
    assert y.token_ids[y.num_prompt_tokens] == FIRST_TOKEN_ID


def test_prefill_frees_its_source_once_its_own_writes_are_done(pd, seq_factory):
    """Prefill prices its own writes the same way and frees the source at the
    poll after the last is done."""
    x, *_ = chunked_run(pd, seq_factory)
    assert x.id in pd.p.deferred_free_blocks
    p_step(pd, 3.5)
    p_step(pd, 4.0)
    assert pd.p.deferred_free_blocks == {}
    assert pd.p.kv_connector.has_pending_work() is False


def test_two_identical_runs_stamp_alike(geometry, monkeypatch, seq_factory):
    """Determinism: every send both ends stamp, and decode's ready time, are
    the same in two runs of the same events."""

    def run():
        pd = make_pd(geometry, monkeypatch)
        logs = []
        pd.rt_p.conn.send = lambda req: logs.append(("P", req))
        pd.rt_d.conn.send = lambda req: logs.append(("D", req))
        *_, told, ready = chunked_run(pd, seq_factory)
        return repr(logs), told, ready, pd.relay.answers()

    assert run() == run()


def test_an_aborted_source_fails_decode_and_drops_its_claim(pd, seq_factory):
    """A source aborted after its answer tells decode its end without a
    handoff: decode's receive fails at its arrival, and prefill's claim goes."""
    x = early_request("early-x")
    pd.p.add(x)
    told = p_step(pd, 1.0)
    y, a = d_admit(pd, seq_factory, "early-x", 0.5)
    x.status = SequenceStatus.ABORTED
    told += p_step(pd, 2.0, writes=[a])
    (end,) = [e for e in told if e[2] > 1.0 + L]
    assert end[2] == 2.0 + L, "its end, at the step that finished it aborted"
    assert y.status is SequenceStatus.WAITING_FOR_REMOTE_KVS
    d_step(pd, 2.0 + L, [arr for _, _, arr in told])
    assert y.status is not SequenceStatus.WAITING_FOR_REMOTE_KVS, "never failed"
    assert y.leave_reason is not None
    assert pd.d.kv_connector.has_pending_work() is False
    assert pd.p.kv_connector._spec_pins == {}
    assert not pd.p.kv_connector.should_defer_free(x), "the claim kept"


def test_a_legacy_request_is_priced_alike_with_early_handoff_declared(
    geometry, monkeypatch, seq_factory
):
    """Under a run that declares early handoff, a request the router relays
    after its prefill (the legacy relay) is ready when it is without one."""

    def ready(early):
        pd = make_pd(
            geometry, monkeypatch, early=early, p_config={"max_num_batched_tokens": 64}
        )
        x = Sequence(
            PROMPT,
            PAGE,
            sampling_params=SamplingParams(max_tokens=1),
            kv_transfer_params={"do_remote_decode": True},
        )
        pd.p.add(x)
        p_step(pd, 1.0)
        at(pd.rt_d, 2.0)
        y = seq_factory(PROMPT, kv_transfer_params=dict(x.kv_transfer_params_output))
        pd.d.add(y)
        pd.d.schedule()
        pd.d._update_from_kv_xfer_finished(KVConnectorOutput())
        for t in [2.0 + k / 1024 for k in range(1, 400)]:
            d_step(pd, t)
            pd.d.schedule()
            if y.status is SequenceStatus.RUNNING:
                return t
        return None

    assert ready(True) == ready(False) is not None


# -- the channels and the router's reactions ------------------------------


def test_the_table_declares_the_publications_and_line_two_only_when_asked():
    """``kv_ready`` per rank pair beside ``kv_write_req``, and with LP router
    each prefill frontend's ``done``, which provokes nothing; none without."""
    common = {
        "admission_s": 1e-3,
        "ipc_s": L,
        "stream_s": L,
        "router_s": 2e-3,
        "kv_write_req_s": L,
    }
    off = prefill_decode_table(**common, dp=(2, 2), router_in_s=1e-3)
    on = prefill_decode_table(**common, dp=(2, 2), router_in_s=1e-3, early_handoff=True)
    names = lambda t: {c.name for lp in t.registry.ids() for c in t.channels_from(lp)}
    added = names(on) - names(off)
    assert added == {
        *(f"{READY}#dp{p}.dp{d}" for p in range(2) for d in range(2)),
        "frontend-P->router:done",
    }
    assert on.lookahead(f"{READY}#dp1.dp0") == L
    assert ROUTER_REACTIONS[DONE] == ()
    assert on.reacts("frontend-P->router:done", "router->frontend-D:relay") is False
    with pytest.raises(ValueError, match="not simulated together"):
        prefill_decode_table(
            **common,
            router_in_s=1e-3,
            early_handoff=True,
            decode_lead=DecodeLead(step_s=0.0, intake_s=0.0),
        )


def test_the_run_file_builder_follows_the_prefill_side_switch(monkeypatch):
    from atom.compass import run
    from atom.compass.drive import runfile

    monkeypatch.delenv("ATOM_PD_EARLY_HANDOFF", raising=False)
    assert runfile._early_handoff({}, 1) is True, "main's default"
    assert runfile._early_handoff({run.DECODE_LEAD: True}, 1) is False
    assert runfile._early_handoff({}, 2) is False
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "0")
    assert runfile._early_handoff({}, 1) is False
    assert run.pd_early_handoff({}) is False
    with pytest.raises(TypeError):
        run.pd_early_handoff({run.PD_EARLY_HANDOFF: "yes"})


def test_each_rank_owns_its_publications_in_a_dp_group(geometry, monkeypatch):
    """Above DP width one every ``kv_ready`` channel names its prefill rank
    first, as every channel between engine LPs names its sender's: each DP
    group's member owns its own (`run._members`), and each rank's connector
    opens one per rank of the other side."""
    from atom.compass import run as compass_run

    table = prefill_decode_table(
        admission_s=1e-3,
        ipc_s=L,
        stream_s=L,
        router_s=2e-3,
        kv_write_req_s=L,
        dp=(2, 3),
        early_handoff=True,
    )
    members = compass_run._members(table, (2, 3))
    assert f"{READY}#dp1.dp2" in members[LpId("engine-P")]["dp1"]
    assert f"{READY}#dp1.dp2" in members[LpId("engine-D")]["dp2"]
    model = model_for(geometry, PEAKS[0])
    address = f"tcp://127.0.0.1:{free_ports(12)}"  # 6 write requests, 6 kv_ready
    built = {}
    for side, lp, rank, width in (
        ("kv_producer", "engine-P", 1, 2),
        ("kv_consumer", "engine-D", 2, 3),
    ):
        rt = runtime(lp, table)
        monkeypatch.setattr(clock, "_installed", rt)
        monkeypatch.setattr(connector_module, "early_declared", lambda: True)
        built[side] = KVConnectorFactory.create_connector(
            atom_config_double(
                kv_transfer_config={
                    "kv_connector": "compass",
                    "kv_role": side,
                    TRANSFER_KEY: model,
                    WRITE_REQ_KEY: address,
                },
                kv_cache_block_size=PAGE,
                parallel_config=SimpleNamespace(
                    data_parallel_rank=rank, data_parallel_size=width
                ),
            ),
            role="scheduler",
        )
    monkeypatch.setattr(clock, "_installed", None)
    assert sorted(built["kv_producer"]._ready_socks) == [
        ("engine-D", d) for d in range(3)
    ]
    assert sorted(built["kv_consumer"]._ready_socks) == [
        ("engine-P", p) for p in range(2)
    ]


def test_an_allocated_early_source_is_not_preempted_as_mooncake_s_is_not(pd):
    """Mooncake claims a chunked source's send at its allocation, since decode
    may read it after the first forward ("Keep the full prompt allocation
    pinned against preemption from here"); the simulated source does too, so
    the scheduler refuses to preempt it mid-prefill, while a legacy prefill,
    claimed only once it finishes, stays preemptable."""
    from atom.kv_transfer import disaggregation

    # Read, not imported: Mooncake's module brings a device runtime in.
    text = (
        pathlib.Path(disaggregation.__file__).parent
        / "mooncake"
        / "mooncake_connector.py"
    ).read_text()
    start = text.index(
        "    def update_state_after_alloc",
        text.index("class MooncakeConnectorScheduler"),
    )
    source = text[start : text.index("\n    def ", start + 1)]
    assert "pinned against preemption" in source
    assert "self._awaiting_send.add(str(seq.id))" in source
    x = early_request("early-x")
    legacy = Sequence(
        PROMPT,
        PAGE,
        sampling_params=SamplingParams(max_tokens=1),
        kv_transfer_params={"do_remote_decode": True},
    )
    pd.p.add(x)
    pd.p.add(legacy)
    p_step(pd, 1.0)  # each prefills 16 of its 40 tokens
    assert x.is_partial_prefill
    assert pd.p._is_preemptable(x) is False and pd.p.preempt(x) is False
    assert pd.p._is_preemptable(legacy) is True
    with pytest.raises(RuntimeError, match="a connector holds"):
        pd.p.preempt_running()
