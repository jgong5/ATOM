# SPDX-License-Identifier: MIT
"""``COMPASS_STORE_PAST_LEASE_GET=1`` (item 29, #3720): a Store load whose copy
starts past the lease of the reply it was armed on asks LP mooncake_store's
master for its keys, as Mooncake's ``batch_get_into`` does with its own
``BatchQuery`` (v0.3.14, 206d6340: the read path, ReadReplicaList, checks no
lease, and grants a fresh one), in place of the shell's PAST_LEASE refusal:
what the master still holds is served and leased again; a key it evicted fails
the load's all-or-nothing get (OBJECT_NOT_FOUND) and ATOM prefills the request
from its HBM hit. Unset, the refusal stands.

The LP is driven through its loop as test_mooncake_store_lp drives it; the
engine tests drive ATOM's `MooncakeStoreOffloadScheduler` through `StoreShell`
on the step loop against LP mooncake_store in a process of its own, as
test_mooncake_store_shell does, on the lanes and under
``COMPASS_STORE_STAGE_STREAM=1``.
"""

from __future__ import annotations

import array

import pytest
from test_mooncake_store_lp import LOOK, MASTER as LP_MASTER, _keys, _loop, _publish, _serve
from test_mooncake_store_lp import HOP as LP_HOP
from test_mooncake_store_lp import PER_KEY as LP_PER_KEY
from test_mooncake_store_lp import TTL as LP_TTL
from test_mooncake_store_lp import _entry as _lp_entry
from test_mooncake_store_shell import (  # noqa: F401  (factory is a fixture)
    CHUNK,
    CHUNK_BYTES,
    CHUNKS,
    MASTER,
    PER_KEY,
    TOKENS,
    Engine,
    _answered,
    _save,
    _seq,
    factory,
)
from test_mooncake_store_shell import _entry as _shell_entry

from atom.compass import run as compass_run
from atom.compass.kv import mooncake_store as shell_mod
from atom.compass.kv import mooncake_store_server as store
from atom.compass.kv import stage_stream
from atom.compass.kv.lmcache_server import reply_channel
from atom.compass.kv.mooncake_store import PAST_LEASE, PAST_LEASE_GETS


@pytest.mark.parametrize("value, on", [("", False), ("0", False), ("1", True)])
def test_the_switch_reads_as_set_unless_empty_or_0(monkeypatch, value, on):
    monkeypatch.setenv(store.PAST_LEASE_GET, value)
    assert store.past_lease_get() is on
    monkeypatch.delenv(store.PAST_LEASE_GET)
    assert not store.past_lease_get()
    assert shell_mod.PAST_LEASE_GETS == compass_run.PAST_LEASE_GETS


# --- the LP ------------------------------------------------------------------------


def test_the_lp_serves_a_get_as_a_renewal_and_leases_what_it_holds_again():
    """A get on the lookup channel goes behind the renewals and gets ahead and
    before the queued queries; its reply holds the keys the master holds at its
    job's end, each one's group leased to that end plus the TTL, a key the
    master does not hold left out. Counted only once one is served."""
    lp, rt = _loop()
    _publish(lp.master, 0, 1.0)
    _publish(lp.master, 1, 1.0)
    four, two = _keys(0)[0] + _keys(1)[0], _keys(1)[0]
    gone = "ns/w0of2/" + "f" * 32
    got = _serve(
        lp,
        rt,
        [
            (2.0, LOOK, ("query", "q1", four)),
            (2.0, LOOK, ("query", "q2", two)),
            (2.0 + LP_HOP / 2, LOOK, ("get", "g1", [*_keys(0)[0], gone])),
        ],
    )
    to_p0 = reply_channel(LOOK)
    assert [(ch, p[0]) for ch, _, p in got] == [(to_p0, "q1"), (to_p0, "g1"), (to_p0, "q2")]
    e1 = 2.0 + 4 * LP_PER_KEY
    g_start = e1 + 2 * LP_HOP
    e_g = g_start + 3 * LP_PER_KEY
    _, arrival, (rid, start, deadline, present) = got[1]
    assert (arrival, start, deadline) == pytest.approx((e_g + LP_HOP, g_start, e_g + LP_TTL))
    assert present == dict.fromkeys(_keys(0)[0], "engine-P0")
    assert lp.master.groups[_keys(0)[1][0]].deadline == pytest.approx(e_g + LP_TTL)
    assert lp.counts == {
        **dict.fromkeys(store.COUNTS, 0),
        "lookups": 2,
        "hit_keys": 6,
        "gets": 1,
        "get_missing_keys": 1,
    }


def test_a_get_past_the_lease_finds_what_eviction_left_and_misses_what_it_took():
    """Six one-byte objects of six, mark 0.90, ratio 0.05: chunk 0, leased by a
    lookup at 2.5 s to 12.5 s, is moved past by the round at 13 s, which takes
    chunk 1 (its lease long run out). A get at 14 s, past chunk 0's lease too,
    finds chunk 0, serves it and leases it again; it misses chunk 1."""
    lp, rt = _loop(_lp_entry(capacity_bytes=6))
    m = lp.master
    _publish(m, 0, 1.0)
    _publish(m, 1, 2.0)
    assert sorted(m.exists(_keys(0)[0], 2.5)) == _keys(0)[0]
    _publish(m, 2, 13.0)
    r = m.evict(m.next_tick(13.0))
    assert r.evicted == [_keys(1)[1][0]] and (_keys(0)[1][0], "moved") in r.skipped
    got = _serve(lp, rt, [(14.0, LOOK, ("get", "g", _keys(0)[0] + _keys(1)[0]))])
    [(_, _, (_, _, deadline, present))] = got
    assert sorted(present) == _keys(0)[0]
    assert m.groups[_keys(0)[1][0]].deadline == pytest.approx(deadline)
    assert lp.counts["gets"] == 1 and lp.counts["get_missing_keys"] == 2


def test_a_run_that_sends_no_get_counts_as_before():
    lp, rt = _loop()
    _publish(lp.master, 0, 1.0)
    _serve(lp, rt, [(2.0, LOOK, ("renew", "r", _keys(0)[0]))])
    assert set(lp.counts) == set(store.COUNTS)


# --- the engine ------------------------------------------------------------------------

#: A lease of 1 ms, shorter than the hop: a lookup's reply has run out before
#: the step loop takes it, so every load it arms starts past its lease.
SHORT_LEASE = [*MASTER, "--default_kv_lease_ttl=1"]
#: COMPASS_STORE_STAGE_STREAM=1's entry field, one rank (test_mooncake_store_stage_stream).
STAGE = {
    "load": [[0.002, 0.0002, 0.001]],
    "save": [[0.0001, 0.0001, 0.0003, 0.00015]],
    "load_window": [4],
    "save_window": [2],
    "share": {"load": 0.0, "save": 0.25},
}


@pytest.fixture(params=["lanes", "stage_stream"])
def pricing(request, monkeypatch):
    """The copies on the lanes, or on their stage's stream."""
    if request.param == "stage_stream":
        monkeypatch.setenv(stage_stream.ENV, "1")
    else:
        monkeypatch.delenv(stage_stream.ENV, raising=False)
    return request.param


def _prompt(req_id: int, base: int):
    """A prompt of `TOKENS` tokens no other prompt here shares a chunk with."""
    seq = _seq(req_id)
    seq.token_ids = array.array("i", range(base, base + TOKENS))
    return seq


def _past_lease_load(tmp_path, monkeypatch, pricing, evict: bool):
    """A Store of 12.5 chunks (mark 0.90, ratio 0.05), a 1 ms lease. Prompt 1
    is saved; request 2 looks it up at about 0.1 s (its reply's lease runs out
    at once); prompt 3 is saved after 0.25 s, a later eviction bucket than that
    lease's end, and, with `evict`, prompt 4 after 0.35 s, whose bytes take the
    Store to 12 of 12.5 chunks: the round evicts one object (ceil(8 x 0.11)),
    prompt 1's chunk 0, moved to its lookup lease's bucket, the oldest. Request
    2's load is then dispatched within 1 s of its lookup (no renewal), past its
    lease."""
    hop = 2.0**-9
    entry = _shell_entry(
        lookup_s=[2 * hop, PER_KEY],
        master=SHORT_LEASE,
        capacity_bytes=CHUNK_BYTES * 25 // 2,
        **({"stage_stream": STAGE} if pricing == "stage_stream" else {}),
    )
    engine = Engine(tmp_path, monkeypatch, **{store.ENTRY: entry})
    shell, rt = engine.shell, engine.rt
    client = shell._inner._lookup_client
    _save(shell, _prompt(1, 0))
    while rt.now < 0.1:
        engine.step()
    b = _prompt(2, 0)
    assert client.submit(b, "2")
    _answered(engine, client, "2")
    assert shell.get_num_new_matched_tokens(b) == (CHUNKS * CHUNK, True)
    while rt.now < 0.25:
        engine.step()
    _save(shell, _prompt(3, 10_000))
    while rt.now < 0.35:
        engine.step()
    if evict:
        _save(shell, _prompt(4, 20_000))
        for _ in range(5):
            engine.step()
    shell.update_state_after_alloc(b)
    [load] = shell.build_connector_meta().requests
    assert load.load_spec.lmcache_cached_tokens == CHUNKS * CHUNK
    assert shell.counts["renewals"] == 0  # the hit is fresh: no renewal
    while not any(str(load.req_id) in done for _, done in engine.reported):
        engine.step()
    engine.step()
    return engine, shell, rt


def test_a_load_past_its_lease_whose_prefix_the_master_holds_is_served(
    tmp_path, monkeypatch, factory, pricing  # noqa: F811
):
    monkeypatch.setenv(store.PAST_LEASE_GET, "1")
    engine, shell, rt = _past_lease_load(tmp_path, monkeypatch, pricing, evict=False)
    stats = shell._inner.get_statistics()
    assert (stats["load_failures"], stats["load_requests"]) == (0, 1)
    assert rt.refusals == []
    assert shell.counts["past_lease_loads"] == 1
    assert shell.counts["past_lease_gets"] == 1 and shell.counts["past_lease_gets_failed"] == 0
    [note] = getattr(rt, PAST_LEASE_GETS)
    assert note["served"] and (note["keys"], note["missing"], note["rank"]) == (CHUNKS, 0, 0)
    assert note["late_s"] > 0 and note["start"] >= note["deadline"]
    # Asked as its worker took it (stage stream), else at its priced end.
    gets = [p for _, ch, p in engine.sent if ch.endswith(":lookup#dp0") and p[0] == "get"]
    assert len(gets) == 1 and len(gets[0][2]) == CHUNKS
    if pricing == "stage_stream":
        assert note["asked_at"] == pytest.approx(note["start"], abs=0.011)
    handed = engine.finish()
    assert handed["refusals"] == []
    assert handed["store"]["gets"] == 1 and handed["store"]["get_missing_keys"] == 0


def test_a_load_past_its_lease_whose_prefix_the_master_evicted_fails_and_prefills(
    tmp_path, monkeypatch, factory, pricing  # noqa: F811
):
    monkeypatch.setenv(store.PAST_LEASE_GET, "1")
    engine, shell, rt = _past_lease_load(tmp_path, monkeypatch, pricing, evict=True)
    stats = shell._inner.get_statistics()
    assert (stats["load_failures"], stats["load_requests"]) == (1, 0)
    assert rt.refusals == []
    assert shell.counts["past_lease_gets"] == 1 and shell.counts["past_lease_gets_failed"] == 1
    [note] = getattr(rt, PAST_LEASE_GETS)
    # The round's goal counts the objects published by then: on the lanes
    # prompt 4's save has not ended (ceil(8 x 0.11) = 1, chunk 0); on the
    # stream it has (ceil(12 x 0.11) = 2, chunks 0 and 1).
    evicted = 1 if pricing == "lanes" else 2
    assert not note["served"] and (note["keys"], note["missing"]) == (CHUNKS, evicted)
    handed = engine.finish()
    assert handed["refusals"] == []
    assert handed["store"]["evicted"] == evicted
    assert handed["store"]["gets"] == 1 and handed["store"]["get_missing_keys"] == evicted


def test_unset_a_load_past_its_lease_is_still_refused_and_asks_nothing(
    tmp_path, monkeypatch, factory, pricing  # noqa: F811
):
    monkeypatch.delenv(store.PAST_LEASE_GET, raising=False)
    engine, shell, rt = _past_lease_load(tmp_path, monkeypatch, pricing, evict=True)
    assert rt.refusals == [PAST_LEASE]
    assert shell.counts["past_lease_loads"] == 1
    assert "past_lease_gets" not in shell.counts
    assert getattr(rt, PAST_LEASE_GETS, None) is None
    assert not any(p[0] == "get" for _, _, p in engine.sent)
    # The stale reply still held every chunk: the load reads it, as before.
    assert shell._inner.get_statistics()["load_requests"] == 1
    handed = engine.finish()
    assert set(handed["store"]) == set(store.COUNTS)


def test_the_engine_hands_in_its_past_lease_gets_only_when_it_has_any(
    tmp_path, monkeypatch
):
    """`_hand_in` adds the runtime's notes as their own section, after the
    diagnostics; a runtime with none hands in as before."""
    import json
    from types import SimpleNamespace

    from atom.utils import clock

    rt = SimpleNamespace()
    monkeypatch.setattr(clock, "_installed", rt)
    run = {"out_dir": str(tmp_path)}
    compass_run._hand_in(run, "engine-P-pp0", ["x"], priced={})
    plain = json.loads((tmp_path / "lp-engine-P-pp0.json").read_text())
    assert plain == {"refusals": ["x"], "priced": {}}
    setattr(rt, PAST_LEASE_GETS, [{"req": "2", "served": True}])
    compass_run._hand_in(run, "engine-P-pp0", ["x"], priced={})
    noted = json.loads((tmp_path / "lp-engine-P-pp0.json").read_text())
    assert noted == {"refusals": ["x"], "priced": {}, PAST_LEASE_GETS: [{"req": "2", "served": True}]}
