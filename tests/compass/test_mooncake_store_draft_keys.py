# SPDX-License-Identifier: MIT
"""``COMPASS_STORE_DRAFT_KEYS=1`` (#3720): the Store keeps the draft objects of
``ATOM_MOONCAKE_STORE_DRAFT_WINDOW`` as ATOM's worker does. A query and a
renewal ask the draft keys ATOM's lookup asks, a draft rank's save puts its
request's draft objects, each in a group of its own at the entry's
``draft_chunk_bytes``. Unset, the shell asks and puts the target ranks' keys
only, and ATOM's draft gate cuts every hit that reaches the read window back to
its first chunk (d0)."""

import array
import itertools
import threading
from types import SimpleNamespace

import pytest
from test_mooncake_store_lp import _entry

from atom.compass.kv import mooncake_store as shell_mod
from atom.compass.kv.mooncake_store import StandInClient, StoreShell
from atom.compass.kv.mooncake_store_server import (
    DRAFT_FIELD,
    Master,
    MooncakeStoreRefusal,
    Pools,
    check_entry,
)
from atom.kv_transfer.offload.kv_store.keys import (
    DIGEST_BYTES,
    chunk_keys,
    draft_chunk_keys,
)
from atom.kv_transfer.offload.kv_store.scheduler import (
    StoreLookupBase,
    prompt_chunk_hashes,
)
from atom.kv_transfer.offload.mooncake_store.scheduler import _StoreLookup
from atom.spec_decode.draft_window_geometry import DraftReadWindow

CHUNK, WORLD, DRAFT_RANK = 8, 4, 3
#: A 24-token read window on 8-token pages: a 100-token prompt has 12 whole
#: chunks, and its draft objects are those of chunks 9 to 11 (d0 = 72 // 8).
WINDOW = DraftReadWindow(window=24, read_page=8)
TOKENS = 100
BYTES = [3, 3, 3, 5]  # a chunk's bytes a rank (the last stage's beside the draft's)
DRAFT_BYTES = 2


def _seq(req_id=1, tokens=TOKENS):
    return SimpleNamespace(
        id=req_id,
        token_ids=array.array("i", range(tokens)),
        num_prompt_tokens=tokens,
        cache_seed=None,
    )


def _backend(window=WINDOW):
    return StoreLookupBase(
        namespace="ns",
        world=WORLD,
        chunk_tokens=CHUNK,
        draft_window=window,
        draft_ranks=range(DRAFT_RANK, WORLD),
    )


def _shell(on=True, window=WINDOW):
    """A head-stage shell's key and put halves, over a real ATOM lookup base."""
    shell = object.__new__(StoreShell)
    backend = _backend(window)
    shell._lookup = SimpleNamespace(backend=backend)
    shell.chunk, shell._world, shell._namespace = CHUNK, WORLD, "ns"
    shell._rt = SimpleNamespace(in_run=True, now=0.0)
    shell._lock, shell._ids, shell._calls = threading.Lock(), itertools.count(), {}
    shell.counts = dict.fromkeys(shell_mod.COUNTS, 0)
    shell.sent = []
    shell._send_lookup = shell.sent.append
    if on:
        shell._draft_keyed = StoreShell._init_draft_keys({DRAFT_FIELD: 2}, backend)
    return shell


def _pp_entry(**changed):
    return _entry(
        **{"world": WORLD, "chunk_bytes": list(BYTES), "capacity_bytes": [10**6] * WORLD, **changed}
    )


# --- the entry and the master -------------------------------------------------------


def test_an_entry_may_state_the_draft_objects_bytes():
    check_entry(_pp_entry(**{DRAFT_FIELD: DRAFT_BYTES}))
    check_entry(_pp_entry())  # optional


@pytest.mark.parametrize("value", [0, -1, 1.5, "2", [2, 2, 2, 2]])
def test_the_draft_objects_bytes_are_one_positive_int(value):
    with pytest.raises(MooncakeStoreRefusal, match=f"{DRAFT_FIELD} is"):
        check_entry(_pp_entry(**{DRAFT_FIELD: value}))


def test_a_draft_object_takes_the_entry_s_bytes_in_its_rank_s_pool_alone_in_its_group():
    pools = Pools(_pp_entry(**{DRAFT_FIELD: DRAFT_BYTES}))
    hashes = prompt_chunk_hashes(_seq(), CHUNK)
    target = chunk_keys("ns", DRAFT_RANK, WORLD, hashes, 9, 12)
    draft = draft_chunk_keys("ns", DRAFT_RANK, WORLD, hashes, 9, 12)
    groups = [f"ns/group/{i}" for i in range(9, 12)]
    new = pools.put(target + draft, groups + draft, "engine-P-pp0", 1.0)
    pools.publish(new, 2.0)
    pool = pools.masters[DRAFT_RANK]
    assert pool.used == 3 * BYTES[DRAFT_RANK] + 3 * DRAFT_BYTES
    assert all(m.used == 0 for m in pools.masters[:DRAFT_RANK])
    assert [pools.size(k) for k in draft] == [DRAFT_BYTES] * 3
    # Each draft object is its own group: a lookup of one leases that one only.
    assert set(pools.exists(draft[:1], 3.0)) == {draft[0]}
    assert pool.groups[draft[0]].deadline == pytest.approx(3.0 + pool.ttl)
    assert pool.groups[draft[1]].deadline == pytest.approx(2.0)


def test_a_draft_object_is_evicted_by_itself_once_its_lease_ran_out():
    entry = _entry(**{DRAFT_FIELD: 1, "capacity_bytes": 4, "chunk_bytes": 1})
    m = Master(entry)
    a, b = "ns/draft/w0of1/" + "a" * 32, "ns/draft/w0of1/" + "b" * 32
    m.publish(m.put([a, b], [a, b], "engine", 0.0), 0.0)
    m.exists([b], 1.0)  # leased to 1 + ttl
    m.publish(m.put(["ns/w0of1/" + "c" * 32, "ns/w0of1/" + "d" * 32], ["g", "g"], "engine", 2.0), 2.0)
    assert m.used == 4 and m.next_tick(2.0) <= 2.0 + 0.01
    m.evict(2.01)
    assert a not in m.objects and b in m.objects  # a alone, b's own lease runs


def test_a_draft_object_without_the_entry_s_bytes_is_refused():
    with pytest.raises(MooncakeStoreRefusal, match=f"states no {DRAFT_FIELD}"):
        Master(_entry()).size("ns/draft/w0of1/" + "a" * 32)


# --- the shell's calls --------------------------------------------------------------


def test_a_query_asks_the_draft_keys_atom_s_lookup_asks():
    shell, seq = _shell(), _seq()
    hashes = prompt_chunk_hashes(seq, CHUNK)
    chunks = len(hashes) // DIGEST_BYTES
    backend = shell._lookup.backend
    shell._call("query", None, (seq, "1"))
    [(kind, _, keys)] = shell.sent
    draft = backend._draft_range(seq, chunks)
    assert (kind, draft) == ("query", range(9, 12))
    assert keys == backend._rank_keys(hashes, 0, chunks) + backend._draft_keys(hashes, draft)
    assert keys[-3:] == draft_chunk_keys("ns", DRAFT_RANK, WORLD, hashes, 9, 12)


def test_unset_a_query_asks_the_target_ranks_keys_only():
    shell, seq = _shell(on=False), _seq()
    shell._call("query", None, (seq, "1"))
    [(_, _, keys)] = shell.sent
    assert keys == shell._keys(seq, 0, None)
    assert not any("/draft/" in k for k in keys)


@pytest.mark.parametrize("start, end", [(0, 96), (40, 96), (80, 96), (0, 64)])
def test_a_renewal_asks_the_keys_atom_s_renewal_asks(start, end):
    shell, seq = _shell(), _seq()
    shell._call("renew", None, (seq, start, end))
    [(kind, _, keys)] = shell.sent
    assert kind == "renew"
    # ATOM's own renewal key math, over the same lookup base.
    assert tuple(keys) == _StoreLookup.renew_key_snapshot(
        shell._lookup.backend, seq, start, end
    )


def test_with_the_draft_keys_answered_the_gate_keeps_the_hit_unset_it_cuts_at_d0():
    seq = _seq()
    hashes = prompt_chunk_hashes(seq, CHUNK)
    chunks = len(hashes) // DIGEST_BYTES  # 12
    for on, kept in ((True, chunks), (False, 9)):
        shell = _shell(on=on)
        shell._call("query", None, (seq, "1"))
        [(_, _, asked)] = shell.sent
        client = StandInClient("m", 1)
        client.answer = dict.fromkeys(asked, "engine")  # every asked key present
        backend = shell._lookup.backend
        draft = backend._draft_range(seq, chunks)
        codes = client.exists(backend._draft_keys(hashes, draft))
        assert backend._draft_cut(draft, chunks, codes) == kept


def test_a_draft_rank_s_save_puts_its_draft_chunks_inside_the_save():
    shell = _shell()
    hashes = prompt_chunk_hashes(_seq(), CHUNK)
    req = SimpleNamespace(chunk_hashes=hashes, draft_chunks=(9, 12))
    assert shell._draft_save_keys(DRAFT_RANK, req, 0, 12) == draft_chunk_keys(
        "ns", DRAFT_RANK, WORLD, hashes, 9, 12
    )
    assert shell._draft_save_keys(DRAFT_RANK, req, 10, 12) == draft_chunk_keys(
        "ns", DRAFT_RANK, WORLD, hashes, 10, 12
    )
    assert shell._draft_save_keys(DRAFT_RANK, req, 0, 9) == []
    assert shell._draft_save_keys(0, req, 0, 12) == []  # not a draft rank
    assert shell._draft_save_keys(DRAFT_RANK, SimpleNamespace(chunk_hashes=hashes), 0, 12) == []
    assert _shell(on=False)._draft_save_keys(DRAFT_RANK, req, 0, 12) == []


def test_the_put_of_a_save_carries_its_draft_objects_each_its_own_group():
    hashes = prompt_chunk_hashes(_seq(), CHUNK)
    req = SimpleNamespace(
        req_id=1,
        chunk_hashes=hashes,
        draft_chunks=(9, 12),
        save_spec=SimpleNamespace(skip_leading_tokens=0),
    )
    for on in (True, False):
        shell = _shell(on=on)
        sent = []
        shell._send, shell._xfer = (lambda ch, payload: sent.append(payload)), "x"
        shell._ranks = [SimpleNamespace(_guard=lambda *a: None, _do_save_req=None)] * WORLD
        copy = SimpleNamespace(
            rank=DRAFT_RANK, req=req, kind="save", chunks=12, handoff=0.0, start=1.0, end=2.0, waited=0.0
        )
        shell._stage_finish(copy)
        [(kind, keys, groups, start, end)] = sent
        target = chunk_keys("ns", DRAFT_RANK, WORLD, hashes, 0, 12)
        draft = draft_chunk_keys("ns", DRAFT_RANK, WORLD, hashes, 9, 12) if on else []
        assert (kind, keys, start, end) == ("put", target + draft, 1.0, 2.0)
        assert groups[12:] == draft and len(groups) == len(keys)


def test_the_switch_is_refused_without_a_draft_window_or_the_entry_s_bytes():
    with pytest.raises(ValueError, match="runs none"):
        StoreShell._init_draft_keys({DRAFT_FIELD: 2}, _backend(window=None))
    with pytest.raises(ValueError, match=f"states no {DRAFT_FIELD}"):
        StoreShell._init_draft_keys({}, _backend())
    assert StoreShell._init_draft_keys({DRAFT_FIELD: 2}, _backend()) == {DRAFT_RANK}
