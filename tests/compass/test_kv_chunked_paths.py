# SPDX-License-Identifier: MIT
"""The paths a chunked P->D transfer takes in a simulated deployment: the
router sends each request to both frontends at once (atomesh's
`dispatch_atom_chunked_internal`), so traffic stamps it alike on a request
path into each, prefill relays nothing, and prefill tells decode its write is
done on ``kv_write_done``. The prefill's `/kv_transfer_info` tells the router
it may chunk, as a Mooncake producer's does, naming no host. Under early
handoff the paths stay the relay's, and the answers and notices are added."""

import asyncio
import json
from importlib import metadata
from types import SimpleNamespace

import pytest

from atom.entrypoints.openai import api_server
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.runtime import LPRuntime
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv.connector import engine_id
from compass.engines.atom.run import KV_EARLY_HANDOFF, TRAFFIC
from compass.engines.atom.topology import prefill_decode_table

HOPS = {
    "admission_s": 2.0**-11,
    "ipc_s": 2.0**-10,
    "stream_s": 2.0**-10,
    "router_s": 2.0**-12,
}


def _names(table, lp, into=False):
    rows = table.channels_into(lp) if into else table.channels_from(lp)
    return sorted(c.name for c in rows)


def test_a_chunked_table_sends_each_request_to_both_frontends_and_relays_nothing():
    table = prefill_decode_table(
        **HOPS, kv_write_req_s=2.0**-9, dp=(1, 4), chunked=True
    )
    assert _names(table, TRAFFIC) == [
        "traffic->frontend-D:http",
        "traffic->frontend-P:http",
    ]
    assert _names(table, TRAFFIC, into=True) == [
        "frontend-D->traffic:stream",
        "frontend-P->traffic:answer",
    ]
    names = {c.name for lp in table.registry.ids() for c in table.channels_from(lp)}
    assert not [n for n in names if n.endswith(":relay")]
    done = sorted(n for n in names if ":kv_write_done" in n)
    assert done == [f"engine-P->engine-D:kv_write_done#dp0.dp{d}" for d in range(4)]
    a, b = (table.lookahead(c) for c in _names(table, TRAFFIC))
    assert a == b == HOPS["admission_s"] + HOPS["router_s"]
    assert table.lookahead(done[0]) == 2.0**-9


def test_each_stage_of_a_pipelined_chunked_prefill_tells_decode_its_writes():
    """Each stage writes its own layers: decode hears from every one."""
    table = prefill_decode_table(
        **HOPS, kv_write_req_s=2.0**-9, dp=(1, 4), prefill_pp=4, chunked=True
    )
    names = {c.name for lp in table.registry.ids() for c in table.channels_from(lp)}
    done = sorted(n for n in names if ":kv_write_done" in n)
    assert done == [
        f"engine-P-pp{s}->engine-D:kv_write_done#dp0.dp{d}"
        for s in range(4)
        for d in range(4)
    ]


def test_a_table_that_is_not_chunked_is_as_before():
    old = prefill_decode_table(**HOPS, kv_write_req_s=2.0**-9, dp=(1, 4))
    names = {c.name for lp in old.registry.ids() for c in old.channels_from(lp)}
    assert "frontend-P->frontend-D:relay" in names
    assert not [n for n in names if "kv_write_done" in n]
    assert _names(old, TRAFFIC) == ["traffic->frontend-P:http"]


def test_an_early_handoff_table_keeps_the_relay_and_adds_answers_and_notices():
    """Early handoff: prefill relays its answer through the router LP as
    without it, each prefill engine tells its frontend when to answer, a
    channel a DP rank, and each prefill tells decode its write is done."""
    table = prefill_decode_table(
        **HOPS, kv_write_req_s=2.0**-9, prefill=2, dp=(2, 1),
        router_in_s=2.0**-13, early_handoff=True,
    )  # fmt: skip
    names = {c.name for lp in table.registry.ids() for c in table.channels_from(lp)}
    relays = {f"frontend-P{k}->router:relay" for k in range(2)}
    assert relays | {"router->frontend-D:relay"} <= names
    assert _names(table, TRAFFIC) == ["traffic->router:http"]
    answers = sorted(n for n in names if ":early_answer" in n)
    assert answers == [
        f"engine-P{k}->frontend-P{k}:early_answer#dp{r}"
        for k in range(2)
        for r in range(2)
    ]
    assert table.lookahead(answers[0]) == HOPS["ipc_s"]
    done = sorted(n for n in names if ":kv_write_done" in n)
    assert done == [
        f"engine-P{k}->engine-D:kv_write_done#dp{r}.dp0"
        for k in range(2)
        for r in range(2)
    ]


@pytest.mark.parametrize(
    ("widths", "refused"),
    [({"chunked": True}, "enable_chunked_transfer"), ({"prefill_pp": 2}, "pipeline")],
)
def test_an_early_handoff_table_refuses_a_chunked_or_pipelined_prefill(widths, refused):
    with pytest.raises(ValueError, match=refused):
        prefill_decode_table(
            **HOPS, kv_write_req_s=2.0**-9, early_handoff=True, **widths
        )


class _Script:
    def send(self, request):
        pass


def test_traffic_stamps_each_request_alike_on_both_frontends():
    try:
        metadata.version("compass-harness")
        from compass_harness.traffic_lp import TrafficLP
    except metadata.PackageNotFoundError as e:
        pytest.skip(f"{e.name} is not installed")
    except RuntimeError as e:  # compass_harness checks aiperf at import
        pytest.skip(str(e))

    table = prefill_decode_table(**HOPS, kv_write_req_s=2.0**-9, chunked=True)
    rt = LPRuntime(TRAFFIC, table, _Script())
    rt.start_run()
    lp = SimpleNamespace(
        rt=rt, http="traffic->frontend-P:http", also=("traffic->frontend-D:http",)
    )
    stamps = [TrafficLP._stamp(lp) for _ in range(3)]
    assert stamps == [(HOPS["admission_s"] + HOPS["router_s"], k) for k in range(3)]
    sent = {}
    for ch, seq, arrival in rt.send_log:
        sent.setdefault(ch, []).append((arrival, seq))
    assert sent["traffic->frontend-P:http"] == sent["traffic->frontend-D:http"]


def _server(monkeypatch, tmp_path, connector, role, marked):
    """`api_server`'s engine as a `role` server on `connector`, in a run file
    that marks early handoff when `marked`, ATOM_PD_EARLY_HANDOFF on."""
    sub = {"kv_connector": connector, "kv_role": role, "handshake_port": 6401}
    config = SimpleNamespace(
        kv_transfer_config=sub,
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=1, is_multinode_dp=False),
        kv_cache_block_size=128,
        decode_context_parallel_size=1,
        hf_config=SimpleNamespace(model_type="deepseek_v3"),
    )
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"bound_s": 10.0, KV_EARLY_HANDOFF: marked}))
    monkeypatch.setenv(compass_run.ENV, str(run))
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    monkeypatch.setattr(
        api_server,
        "engine",
        SimpleNamespace(config=config, core_mgr=SimpleNamespace(reports_dp_rank=True)),
    )
    monkeypatch.setattr(api_server, "_early_handoff_endpoint_cache", [])
    monkeypatch.setattr("atom.utils.network.get_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(clock, "_installed", SimpleNamespace(me=LpId("frontend-P1")))
    return asyncio.run(api_server.kv_transfer_info())


def test_an_early_compass_producer_answers_naming_its_simulated_engine(
    monkeypatch, tmp_path
):
    """Decode picks the deployment it asks to write by the answer's engine id,
    as a blob's: ``frontend-P1`` answers for ``engine-P1``."""
    info = _server(monkeypatch, tmp_path, "compass", "kv_producer", True)
    assert info["early_handoff"] == {"version": api_server.EARLY_HANDOFF_VERSION}
    answer = api_server._early_handoff_answer("early-x", 3)
    assert answer["remote_engine_id"] == engine_id("engine-P1") != engine_id("engine-P")
    assert answer["remote_host"] == "compass-simulated.invalid"
    assert (answer["tp_size"], answer["transfer_id"], answer["dp_rank"]) == (
        2,
        "early-x",
        3,
    )


@pytest.mark.parametrize("marked", [False, True])
def test_a_mooncake_producer_offers_early_handoff_and_a_compass_one_only_marked(
    monkeypatch, tmp_path, marked
):
    """A run file without ``kv_early_handoff`` runs as before: its simulated
    producer offers no early handoff and its decode accepts no chunked
    receive. Mooncake's own offer and receive do not depend on the run."""
    assert ("early_handoff" in _server(
        monkeypatch, tmp_path, "compass", "kv_producer", marked
    )) is marked  # fmt: skip
    receive = _server(monkeypatch, tmp_path, "compass", "kv_consumer", marked)
    assert receive["chunked_receive"]["accepts"] is marked
    real = _server(monkeypatch, tmp_path, "mooncake", "kv_producer", marked)
    assert real["early_handoff"] == {"version": api_server.EARLY_HANDOFF_VERSION}
    assert api_server._early_handoff_endpoint()["remote_host"] == "127.0.0.1"
    receive = _server(monkeypatch, tmp_path, "mooncake", "kv_consumer", marked)
    assert receive["chunked_receive"]["accepts"] is True


@pytest.mark.parametrize("connector", ["compass", "mooncake"])
def test_a_chunked_producer_advertises_it_the_simulated_one_at_no_host(
    monkeypatch, connector
):
    sub = {
        "kv_connector": connector,
        "kv_role": "kv_producer",
        "enable_chunked_transfer": True,
        "handshake_port": 6401,
    }
    config = SimpleNamespace(
        kv_transfer_config=sub,
        tensor_parallel_size=1,
        pipeline_parallel_size=4,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        kv_cache_block_size=128,
        decode_context_parallel_size=1,
    )
    monkeypatch.setattr(api_server, "engine", SimpleNamespace(config=config))
    monkeypatch.setattr("atom.utils.network.get_ip", lambda: "127.0.0.1")
    info = asyncio.run(api_server.kv_transfer_info())
    host = "compass-simulated.invalid" if connector == "compass" else "127.0.0.1"
    assert info["chunked_transfer"] == {
        "remote_host": host,
        "remote_handshake_port": 6401,
        "remote_pp_size": 4,
        "block_size": 128,
        "dcp_size": 1,
    }
