# SPDX-License-Identifier: MIT
"""Kimi-K3's state tier in `lmcache_offload` on a simulated run, without an
engine: one rank's chunks and state images sharing its `Tier` as ATOM's
`StateByteCodec` keeps them (`StateImages`), the state tier face ATOM's K3
worker drives (`StateLeg`), the state copies' lanes, the entry's state fields,
and the fit of those fields on log lines written here.

The tier tests run LMCache's LRU policy when lmcache is installed, else
`_LRU`, which keeps it as LMCache's CPU backend calls it. The engine tests of
the state tier, which drive ATOM's K3 halves, are in `test_lmcache_offload`.
"""

import collections
import json
from types import SimpleNamespace

import pytest

from compass.engines.atom.kv.lmcache_offload import (
    ENTRY,
    STATE_COPY_TERMS,
    STATE_LANES,
    Lanes,
    StateImages,
    StateLeg,
    Tier,
    check_entry,
    chunk_keys,
)

CHUNK = 8
#: A state store's identity, as `StateStoreOperationId` is one.
Op = collections.namedtuple("Op", "prefix_hash generation")
#: A chunk takes 3 of a tier's slots, an image 5, as their aligned bytes do.
CHUNK_SLOTS, IMAGE_SLOTS = 3, 5


class _LRU:
    """LMCache's `LRUCachePolicy` as its CPU backend calls it: the backend's
    ordered mapping is the order, a hit moves a key to its young end, and a
    candidate is the oldest key that can be evicted."""

    def init_mutable_mapping(self):
        return collections.OrderedDict()

    def update_on_hit(self, key, cache_dict) -> None:
        cache_dict.move_to_end(key)

    def update_on_put(self, key) -> None:
        pass

    def update_on_force_evict(self, key) -> None:
        pass

    def get_evict_candidates(self, cache_dict, num_candidates=1) -> list:
        out = []
        for key, cache in cache_dict.items():
            if cache.can_evict:
                out.append(key)
                if len(out) == num_candidates:
                    break
        return out


def _lru():
    try:
        from lmcache.v1.storage_backend.cache_policy import get_cache_policy
    except ImportError:
        return _LRU()
    return get_cache_policy("LRU")


def _tier(slots):
    return Tier(slots, _lru(), 300.0, 30.0, CHUNK_SLOTS)


def _chunks(n, start=0):
    return chunk_keys(range(start, start + n * CHUNK), CHUNK)


def test_an_image_and_the_chunks_share_the_pool_by_their_slots():
    tier = _tier(12)
    images = StateImages(tier, IMAGE_SLOTS, max_entries=8)
    a = _chunks(4)
    assert tier.store(a[:3], 0.0) == 3
    assert tier.free == 3
    # Five slots, three free: the oldest chunk goes, as LMCache evicts for an
    # allocation, and the image takes five of the six then free.
    assert images.put(7, 1.0)
    assert set(tier.chunks) == {a[1], a[2], images.key(7)}
    assert (tier.free, tier.counts["evicted"]) == (1, 1)
    # A chunk needs three: the next oldest chunk goes, the image stays.
    assert tier.store(a[3:], 2.0) == 1
    assert set(tier.chunks) == {a[2], images.key(7), a[3]}
    # Two chunks more: the first takes a[2]'s slots, the second the image's,
    # the oldest then, evicted whole.
    assert tier.store(_chunks(2, 500), 3.0) == 2
    assert not images.held(7)
    assert tier.free == 1 + 3 + 5 - 2 * 3
    assert (images.counts["stored"], tier.counts["evicted"]) == (1, 4)


def test_the_codec_count_removes_its_oldest_image_and_a_touch_renews_one():
    tier = _tier(100)
    images = StateImages(tier, IMAGE_SLOTS, max_entries=2)
    assert images.put(1, 0.0) and images.put(2, 0.0)
    assert images.put(3, 0.0)
    # At two images by its own count, the codec removes its oldest first.
    assert [images.held(h) for h in (1, 2, 3)] == [False, True, True]
    assert images.counts["capped"] == 1
    assert tier.free == 100 - 2 * IMAGE_SLOTS
    assert images.touch(2)
    assert images.put(4, 0.0)
    assert [images.held(h) for h in (2, 3, 4)] == [True, False, True]
    assert images.held_count() == 2


def test_an_image_the_tier_evicted_counts_until_the_codec_finds_it_gone():
    tier = _tier(IMAGE_SLOTS * 2)
    images = StateImages(tier, IMAGE_SLOTS, max_entries=2)
    assert images.put(1, 0.0) and images.put(2, 0.0)
    # Pressure from chunks takes image 1; the codec still counts it.
    assert tier.store(_chunks(1), 1.0) == 1
    assert not images.held(1) and len(images.keys) == 2
    assert images.touch(1) is False
    assert images.counts["touches_gone"] == 1
    assert list(images.keys) == [images.key(2)]
    # A load of it misses, and one of image 2 refreshes it.
    assert images.get(1) is False and images.get(2) is True
    assert images.counts["load_misses"] == 1


def test_a_stale_image_is_what_the_count_removes_first():
    tier = _tier(IMAGE_SLOTS * 2)
    images = StateImages(tier, IMAGE_SLOTS, max_entries=2)
    assert images.put(1, 0.0) and images.put(2, 0.0)
    assert tier.store(_chunks(1), 1.0) == 1  # evicts image 1, still counted
    assert images.put(3, 2.0)
    # The count removed image 1, already gone, and pressure image 2.
    assert images.counts["capped"] == 1
    assert [images.held(h) for h in (1, 2, 3)] == [False, False, True]


def test_a_store_no_candidate_makes_room_for_is_refused():
    tier = _tier(2 * CHUNK_SLOTS + IMAGE_SLOTS - 1)
    images = StateImages(tier, IMAGE_SLOTS, max_entries=4)
    a = _chunks(2)
    assert tier.store(a, 0.0) == 2
    assert tier.lookup(a, "x", 0.0) == 2  # both pinned
    assert not images.put(9, 1.0)
    assert images.counts["refused"] == 1 and not images.held(9)
    tier.unpin_lookup("x")
    assert images.put(9, 1.0)


def test_a_state_leg_queues_each_copy_and_reports_it_once_run():
    queued = []
    tier = _tier(100)
    leg = StateLeg(
        StateImages(tier, IMAGE_SLOTS, max_entries=4),
        lambda *args: queued.append(args),
    )
    first, again = Op(5, 0), Op(5, 1)
    leg.submit_store(first, (1, 2), ready_event=None)
    leg.submit_load("r", 5, slot=0)
    (_, store, images), (_, load, one) = queued
    assert (store, images, one) == (first, 1, 1)
    # The load ran first: the image was not there yet.
    leg.run("state_load", load, 0.5)
    leg.run("state_save", store, 1.0)
    assert leg.get_finished() == (set(), {"r"})
    assert leg.take_store_reports() == ({first}, set())
    assert leg.take_source_releases() == {first}
    # A store of an image the tier holds copies none.
    leg.submit_store(again, (1, 2), ready_event=None)
    assert queued[-1] == ("state_save", again, 0)
    leg.run("state_save", again, 2.0)
    assert leg.images.counts["duplicates"] == 1
    assert leg.take_store_reports() == ({again}, set())
    leg.submit_load("r", 5, slot=0)
    leg.run("state_load", queued[-1][1], 3.0)
    assert leg.get_finished() == ({"r"}, set())
    assert leg.get_finished() == (set(), set())


def test_a_refused_store_still_releases_its_source():
    tier = _tier(IMAGE_SLOTS - 1)
    leg = StateLeg(StateImages(tier, IMAGE_SLOTS, max_entries=4), lambda *a: None)
    op = Op(3, 0)
    leg.run("state_save", op, 0.0)
    assert leg.take_store_reports() == (set(), {op})
    assert leg.take_source_releases() == {op}


def test_atom_s_k3_worker_holds_a_joint_load_until_its_state_leg_lands():
    """ATOM's own `KimiK3OffloadConnector`, its state tier a `StateLeg`: the
    shell's state leg touches, arms the joint park, and hands the load and
    the store to the tier; the KV leg landing alone reports nothing, and the
    state leg's landing reports the pair and its verdicts."""
    from atom.kv_transfer.disaggregation.types import (
        LoadOperationId,
        StateStoreOperationId,
        StateTouchId,
    )
    from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
        KimiK3OffloadConnector,
    )
    from atom.kv_transfer.offload.metadata import (
        LMCacheOffloadMetadata,
        LMCacheReqMeta,
        LoadSpec,
    )
    from compass.engines.atom.kv.lmcache_offload import OffloadShell

    config = SimpleNamespace(
        kv_transfer_config={"kv_connector": "lmcache_offload", "kv_role": "offload"},
        kv_cache_block_size=4,
        decode_context_parallel_size=1,
        kv_progress_doorbell_addr=None,
    )
    rank = KimiK3OffloadConnector(config)
    queued = []
    leg = StateLeg(StateImages(_tier(100), IMAGE_SLOTS, 4), lambda *a: queued.append(a))
    rank._state_tier = leg
    leg.images.put(7, 0.0)
    meta = LMCacheOffloadMetadata()
    kv = LoadOperationId("j", 0)
    meta.add_request(
        LMCacheReqMeta(
            "j",
            list(range(16)),
            [0, 1, 2, 3],
            load_spec=LoadSpec(0, 16, can_load=True),
            load_operation=kv,
        )
    )
    store = StateStoreOperationId(11, 0)
    meta.state_loads = [("j", 7, 0)]
    meta.state_stores = [(store, (1, 2))]
    meta.state_touches = [StateTouchId(7, 0), StateTouchId(9, 1)]
    OffloadShell._state_leg(rank, meta)
    assert [(kind, n) for kind, _, n in queued] == [
        ("state_load", 1),
        ("state_save", 1),
    ]

    def said(out):
        return {
            (c.channel, c.operation_id, c.succeeded) for c in out.connector_completions
        }

    rank._done_load.add(kv)  # the KV leg lands first
    out = rank.get_finished()
    assert (out.finished_loading, out.failed_loading) == (set(), set())
    assert said(out) == {
        ("k3_state_touch", StateTouchId(7, 0), True),
        ("k3_state_touch", StateTouchId(9, 1), False),
        ("k3_state_touch_refresh", StateTouchId(7, 0), True),
        ("k3_state_touch_refresh", StateTouchId(9, 1), True),
    }
    for kind, what, _ in queued:
        leg.run(kind, what, 1.0)
    out = rank.get_finished()
    assert (out.finished_loading, out.failed_loading) == ({kv}, set())
    assert said(out) == {
        ("k3_state_index", store, True),
        ("k3_state_source", store, True),
        ("k3_state_load_disposition", kv, True),
    }
    rank.close()


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def read_clock(self) -> float:
        return self.t


def test_state_copies_take_lanes_of_their_own():
    rt = _Clock()
    terms = {"lookup_s": (0, 0), "store_s": (0.25, 0.125), "load_s": (0.5, 0.25)}
    more = {
        "state_load": (STATE_LANES, (1.0, 0.0)),
        "state_save": (STATE_LANES, (2.0, 0.0)),
    }
    rank = SimpleNamespace(load_workers=1, save_workers=1)
    lanes = Lanes(rt, [rank], terms, ENTRY, more)
    req = SimpleNamespace(req_id="r")
    assert lanes.queue(0, "state_load", req, 1) == (0.0, 1.0)
    assert lanes.queue(0, "state_load", req, 1) == (1.0, 2.0)  # one lane
    assert lanes.queue(0, "state_save", req, 1) == (0.0, 2.0)
    assert lanes.queue(0, "state_save", req, 0) == (2.0, 2.0)  # copies none
    assert lanes.queue(0, "load", req, 2) == (0.0, 1.0)  # the KV lane is apart
    rt.t = 1.5
    assert [kind for _, kind, _, _ in lanes.due()] == ["state_load", "load"]
    copies = lanes.copies()
    assert list(copies) == ["load", "save", *STATE_COPY_TERMS]
    assert copies["state_load"] == {
        "copies": 2,
        "chunks": 2,
        "seconds": 2.0,
        "waited": 1.0,
    }
    # Without further kinds, a shell's copies are the two they were.
    assert list(Lanes(rt, [rank], terms, ENTRY).copies()) == ["load", "save"]


def _entry(**fields):
    return {
        "chunk_size": CHUNK,
        "tensor_parallel_size": 2,
        "chunk_bytes": 2**20,
        "lookup_s": [0.0, 0.0],
        "store_s": [0.0, 0.0],
        "load_s": [0.0, 0.0],
        **fields,
    }


def test_an_entry_states_every_state_field_or_none():
    check_entry(_entry())
    check_entry(_entry(state_bytes=2**21, state_store_s=0.5, state_load_s=0.05))
    with pytest.raises(ValueError, match="states state_bytes and not state_store_s"):
        check_entry(_entry(state_bytes=2**21))
    with pytest.raises(ValueError, match="state_bytes is 1.5, not a positive int"):
        check_entry(_entry(state_bytes=1.5, state_store_s=0.5, state_load_s=0.05))
    with pytest.raises(ValueError, match="state_bytes is 10+, not a positive int"):
        check_entry(_entry(state_bytes=10**400, state_store_s=0.5, state_load_s=0.05))
    with pytest.raises(ValueError, match=r"state_load_s is \[0.05, 0.0\], not"):
        check_entry(_entry(state_bytes=4, state_store_s=0.5, state_load_s=[0.05, 0.0]))
    with pytest.raises(ValueError, match="has unknown state_lanes"):
        check_entry(_entry(state_lanes=1))
    with pytest.raises(ValueError, match=r"store_s is \[0, 10+\], not"):
        check_entry(_entry(store_s=[0, 10**400]))


def _kimi_log(path, state_prof: bool, state_ranks=(0, 1), image=3 * 2**19):
    """A Kimi-K3 server log at OFFLOAD_PROFILE: two workers of 256-token
    chunks of 1 MiB, those of `state_ranks` with a state tier, copies on ``1
    ms + 2 ms per chunk`` saves and ``0.5 + 1.5`` loads, and with `state_prof`
    state copies of 40 to 60 ms stores and 10 to 30 ms loads."""
    lines = []
    for r in (0, 1):
        lines.append(
            f"[atom] LMCache offload worker rank={r}: bytes_per_block=1048576 "
            "chunk=256 gpu_staging_chunk_bytes=1048576 gpu_staging_buffer_chunks=32"
        )
    for r in state_ranks:
        lines.append(f"[atom] state offload: entry_bytes={image} (1.50 MiB) per req")
        lines.append(
            f"[atom] kimi_k3 offload: state tier up, entry=1.50 MiB rank={r}, "
            "sharing the paged-KV CPU pool, max_state_entries=9, layout=kda"
        )
    for n in range(1, 9):
        lines.append(
            f"[OFFLOAD-SAVE-PROF] rank=0 req=r toks={256 * n} skip=0 chunks={n} "
            f"groups=1 total_bytes=1 total_ms={1.0 + 2.0 * n:.2f}"
        )
        lines.append(
            f"[OFFLOAD-LOAD-PROF] rank=0 req=r hbm=0 lmc={256 * n} retrieved=1 "
            f"status=ok chunks={n} groups=1 total_ms={0.5 + 1.5 * n:.2f}"
        )
    if state_prof:
        for ms in (40, 50, 60):
            lines.append(
                f"[s] [OFFLOAD-STATE-SAVE-PROF] rank=0 hash=1 stored=1 bytes={image} "
                f"fence_ms=1.00 total_ms={ms:.2f}"
            )
            lines.append(
                f"[s] [OFFLOAD-STATE-LOAD-PROF] rank=0 hash=1 hit=1 bytes={image} "
                f"waited_ms=0.00 total_ms={ms - 30:.2f}"
            )
        # A copy that stored nothing is not priced.
        lines.append(
            f"[s] [OFFLOAD-STATE-LOAD-PROF] rank=0 hash=2 hit=0 bytes={image} "
            "waited_ms=0.00 total_ms=999.00"
        )
    lines.append(
        "[atom.kv_transfer.offload.hybrid.kimi_k3.state_tier 01:00:00] state "
        "offload: a state load waited 93ms for its lane (oldest store "
        "outstanding 0.0s). This is TTFT."
    )
    counts = {"lookup_n": 0, "lookup_prompt_tokens": 0, "lookup_us": 0}
    for n in range(1, 7):
        counts = {
            "lookup_n": counts["lookup_n"] + n,
            "lookup_prompt_tokens": counts["lookup_prompt_tokens"] + 256 * n * n,
            "lookup_us": counts["lookup_us"] + 300 * n + 4 * n * n,
        }
        lines.append(f"[atom] [OFFLOAD-PERF] {json.dumps(counts)} | {{}}")
    path.write_text("\n".join(lines) + "\n")
    return path


def test_the_state_fields_are_fitted_on_the_state_copies_the_logs_time(tmp_path):
    from compass.pricing.step.step_linear_fit import fit_offload

    entry, report = fit_offload([_kimi_log(tmp_path / "server.log", True)])

    print(json.dumps(entry["fit"]))
    check_entry(entry)
    assert entry["state_bytes"] == 3 * 2**19
    assert entry["state_store_s"] == pytest.approx(50e-3)
    assert entry["state_load_s"] == pytest.approx(20e-3)
    assert report["state_store_s"]["source"] == "OFFLOAD-STATE-SAVE-PROF"
    assert report["state_load_s"]["samples"] == 3
    assert report["state_load_s"]["lane_waits_ms"]["lines"] == 1


def test_untimed_state_copies_are_priced_on_the_kv_laws_at_the_image(tmp_path):
    from compass.pricing.step.step_linear_fit import fit_offload

    entry, report = fit_offload([_kimi_log(tmp_path / "server.log", False)])

    # An image of 1.5 chunks, on `store_s` and `load_s`.
    assert entry["store_s"] == pytest.approx([1e-3, 2e-3], rel=1e-6)
    assert entry["state_store_s"] == pytest.approx(1e-3 + 2e-3 * 1.5, rel=1e-6)
    assert entry["state_load_s"] == pytest.approx(0.5e-3 + 1.5e-3 * 1.5, rel=1e-6)
    assert report["state_store_s"] == {"source": "store_s", "chunks": 1.5}


def test_logs_that_differ_on_the_state_tier_are_refused(tmp_path):
    from compass.pricing.step.step_linear_fit import fit_offload

    kimi = _kimi_log(tmp_path / "kimi.log", True)
    dense = tmp_path / "dense.log"
    dense.write_text(
        "\n".join(
            line
            for line in kimi.read_text().splitlines()
            if "state tier up" not in line and "entry_bytes" not in line
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="1 keep no state tier; an entry is fitted"):
        fit_offload([kimi, dense])
    half = _kimi_log(tmp_path / "half.log", True, state_ranks=(0,))
    with pytest.raises(ValueError, match="1 of the 2 workers keep a state tier"):
        fit_offload([half])


def test_a_simulated_state_tier_reads_the_lp_clock_with_the_engine_s_bytes_unchanged(
    monkeypatch,
):
    # The engine's state tier reads `time.monotonic` itself; a simulated run
    # rebinds each of those names in its process (`run.state_clock.install`),
    # so the engine's source, and ATOM's digest, are the recorded tree's.
    import importlib

    from compass.core import time_shim
    from compass.core.runfile import ENV
    from compass.engines.atom.run.state_clock import STATE_CLOCK_READS, install

    monkeypatch.setenv(ENV, "run.json")
    install()
    install()  # idempotent
    for module, names in STATE_CLOCK_READS.items():
        held = importlib.import_module(module)
        for name in names:
            hook = {"time": time_shim, "monotonic": time_shim.read_monotonic}[name]
            assert getattr(held, name) is hook
