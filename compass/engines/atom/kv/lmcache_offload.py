# SPDX-License-Identifier: MIT
"""ATOM's `lmcache_offload` connector on a simulated run: its scheduler half as
ATOM runs it, each rank's CPU tier an index of chunks without bytes, and the
tier's lookups and copies priced on the engine's LP clock.

`substitute` makes the connector factory build, for `lmcache_offload`, the
scheduler half `OffloadShell` and the worker half of `compass`, which moves
nothing; a `multi` that lists it builds `MultiShell`
(`compass.engines.atom.kv.lmcache_mp`) as its scheduler half.

`OffloadShell` wraps ATOM's `LMCacheOffloadConnectorScheduler`, with the layout
its config selects, built with `Lookup` in place of LMCache's lookup client:
dense's `DenseOffloadScheduler`, MiniMax-M3's `M3OffloadScheduler` or
Kimi-K3's `KimiK3OffloadScheduler` (`LAYOUTS`); any other layout is refused.
It refuses to start when LMCache's lookup client factory raises, where ATOM's
scheduler half would run with no lookup client and look nothing up. It keeps
one ATOM worker connector of that layout per rank, with no device, whose
LMCache engine is the rank's `Engine` over the rank's `Tier`. Each load and
save that `build_connector_meta` hands a rank waits on the rank's load or save
queue, as wide as the worker's `load_workers` or `save_workers`, and the
worker runs it at its priced end: the entry's ``load_s`` or ``store_s``,
``[fixed, per chunk]`` seconds, over the chunks it copies, and nothing for a
copy of none. `process_completions` reports what the ranks' `get_finished`,
aggregated over the ranks, gave at the previous call, since the engine's
aggregation answers one poll behind.

Under a pipeline the ranks are every stage's (``world`` = stages x TP, ATOM's
`pp_aware_rank_and_world`), each with its own LMCache engine and tier over its
stage's layers, all kept by the head stage's shell, the one that schedules: a
rank's pool is the configured size scaled to its stage's layers
(`stage_pools`, ATOM's `scale_cpu_size_for_pp`), its chunk bytes and copy laws
its own where the entry states them a rank (`PER_RANK`). A load or save
completes once every rank reports it, failing whole on any, as ATOM's TP and
PP aggregators join them. A later stage's shell keeps no rank: its scheduler
half never runs, as ATOM's does not.

Kimi-K3's worker (`KimiK3OffloadConnector`) keeps a state tier beside its
chunks (`STATE_LAYOUTS`): one KDA state image per checkpoint, keyed by ATOM's
prefix hash, in the same CPU pool and under the same cache policy as the
chunks, and at most as many images as ``OFFLOAD_STATE_CPU_SIZE`` holds by the
codec's own count (`StateImages`, ATOM's `StateByteCodec`). Each rank's state
tier is `StateLeg`: the state half of `start_load_kv`, ATOM's own (touches,
the joint park, loads; stores handed the fence `_RAN`), runs on each rank
before its KV leg, as ATOM's worker runs it. A state store or load waits on
the rank's state store or load lane, one each (`STATE_LANES`, ATOM's
`StateOffloadTier` executors), and runs on the rank's images at its priced
end: the entry's ``state_store_s`` or ``state_load_s`` seconds per image, and
nothing for a store of an image the tier already holds, which ATOM's codec
skips. A touch costs nothing, as ATOM's runs inline. The rank's
`get_finished` is ATOM's, so a joint load is reported once both legs landed,
and the state tier's verdicts reach the engine's `StateOffloadIndex` on ATOM's
own channels.

`Lookup` asks each rank that LMCache's ``lookup_server_worker_ids`` names, each
pinning and touching the prefix its tier holds as LMCache's lookup server does,
takes the minimum hit, as LMCache's lookup client does, and charges the step
loop the entry's ``lookup_s`` over the chunks asked for.

A `Tier` holds a rank's chunk keys, chained hashes of whole chunks as LMCache
keys them, in as many slots as the rank's CPU size holds chunks of
``chunk_bytes`` aligned as LMCache's allocator aligns one, under the LMCache
cache policy the deployment names (ATOM's `SLRUCachePolicy` under
``ATOM_SLRU``). A store takes a slot per chunk, evicting a candidate of the
policy while none is free, and stops at the first chunk it cannot place; a
chunk already held gives its slot back, as LMCache's put drops a duplicate.
Beside state images a slot is one aligned unit of LMCache's allocator, and a
chunk and an image each take as many as their aligned bytes, the pool's bytes
alike for both; its fragmentation is not modelled. A
lookup pins what it hits under its id, a later lookup by the same id leaving
the first one's pins, until ATOM's worker unpins the id; LMCache's pin monitor
unpins a chunk pinned longer than ``pin_timeout_sec``, checking every
``pin_check_interval_sec``.

The run file's `ENTRY` holds ``chunk_size``, ``tensor_parallel_size`` (the
replica's workers, stages x TP) and ``chunk_bytes``, as the deployment it was
fitted on logged them, and the priced terms `TERMS` names
(`compass.pricing.step.step_linear_fit.fit_offload`);
an entry fitted with a state tier holds `STATE_FIELDS` too, and an entry and a
deployment that disagree on whether a state tier is kept are refused, as is a
deployment whose engine plans another state image than the entry's, or that
runs a state tier above pipeline width 1. A deployment of another chunk size
or replica width is refused, and so is an LMCache
config with a tier or a lookup this does not model (`UNMODELLED`), by
`tier_config`, which `compass run --check` calls too. Importing
this module loads no third-party package; using it loads lmcache, numpy and
torch.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import functools
import hashlib
import heapq
import itertools
import logging
import math
from types import SimpleNamespace

logger = logging.getLogger(__name__)

#: The run-file key of the connector's entry.
ENTRY = "lmcache_offload"
#: The producer fence a save is handed (`wait_save_fence`): one whose writes
#: have run, as a forward's have by the save's priced end.
_RAN = SimpleNamespace(synchronize=lambda: None)
#: The entry's priced terms, each ``[fixed, per chunk]`` seconds.
TERMS = ("lookup_s", "store_s", "load_s")
#: A tier's counts, each reported from zero.
COUNTS = (
    "stored",
    "evicted",
    "duplicates",
    "store_cut",
    "forced_unpins",
    "lookups",
    "lookup_chunks",
    "hit_chunks",
)
#: The entry's fields the deployment must match.
MATCHED = ("chunk_size", "tensor_parallel_size")
#: The entry's fields a pipeline's ranks may each state apart: a list of one
#: value a rank, ``tensor_parallel_size`` of them in ATOM's rank order
#: (``pp_rank x tp + tp_rank``). Each stage holds other layers, so its chunk
#: takes other bytes and its copies other seconds. One value is every rank's.
PER_RANK = ("chunk_bytes", "store_s", "load_s")
#: Each kind of copy, and the entry's term that prices it.
COPY_TERMS = {"load": "load_s", "save": "store_s"}
#: The layouts simulated: dense's and MiniMax-M3's, whose worker stores chunks
#: alone (`DenseOffloadConnector`'s), and Kimi-K3's, whose worker keeps a state
#: tier beside them (`KimiK3OffloadConnector`'s).
LAYOUTS = ("dense", "m3", "kimi_k3")
#: The layouts of `LAYOUTS` whose worker keeps a state tier.
STATE_LAYOUTS = ("kimi_k3",)
#: The entry's fields for a state tier, held exactly when it was fitted on a
#: deployment that keeps one: a rank's state image bytes, and the seconds a
#: rank's state lane spends storing one image and loading one.
STATE_FIELDS = ("state_bytes", "state_store_s", "state_load_s")
#: Each kind of state copy, and the entry's field that prices it.
STATE_COPY_TERMS = {"state_load": "state_load_s", "state_save": "state_store_s"}
#: The lanes of each kind of state copy on a rank: `StateOffloadTier`'s load
#: executor and its store executor, one worker each, which its staging budget
#: (two lanes) lets run at once.
STATE_LANES = 1
#: A rank's state images' counts, each reported from zero.
STATE_COUNTS = (
    "stored",
    "duplicates",
    "refused",
    "capped",
    "touches",
    "touches_gone",
    "loads",
    "load_misses",
)
#: LMCache config fields that add a tier, a transport or a lookup this does not
#: model; any one set, not None or False, is refused by name.
UNMODELLED = (
    "local_disk",
    "remote_url",
    "enable_p2p",
    "enable_pd",
    "use_layerwise",
    "enable_blending",
    "save_unfull_chunk",
    "external_lookup_client",
    "hit_miss_ratio",
    "enable_scheduler_bypass_lookup",
    "enable_chunk_statistics",
    "extra_config",
)


def substitute() -> None:
    """Build this module's scheduler half for every `lmcache_offload` connector
    from now on, and `compass`'s worker half."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    registry = KVConnectorFactory._registry
    registry["lmcache_offload"] = registry["lmcache_offload"] | {
        "worker_module": "compass.engines.atom.kv.connector",
        "worker_class": "SimulatedKVConnector",
        "scheduler_module": __name__,
        "scheduler_class": OffloadShell.__name__,
    }
    registry["multi"] = registry["multi"] | {
        "scheduler_module": "compass.engines.atom.kv.lmcache_mp",
        "scheduler_class": "MultiShell",
    }


def check_entry(entry) -> None:
    """Refuse an `ENTRY` that is not the fields and terms `OffloadShell` reads:
    each field of `PER_RANK` one value or one a rank, `STATE_FIELDS` all or
    none, ``state_bytes`` a positive int and each state term finite
    non-negative seconds."""
    if not isinstance(entry, dict):
        raise TypeError(f"the run file's {ENTRY} entry is {entry!r}, not a mapping")
    need = {*MATCHED, "chunk_bytes", *TERMS}
    if missing := sorted(need - entry.keys()):
        raise ValueError(f"the run file's {ENTRY} entry lacks {', '.join(missing)}")
    if extra := sorted(entry.keys() - need - {*STATE_FIELDS, "fit"}):
        raise ValueError(f"the run file's {ENTRY} entry has unknown {', '.join(extra)}")
    if held := [f for f in STATE_FIELDS if f in entry]:
        if lacked := [f for f in STATE_FIELDS if f not in entry]:
            raise ValueError(
                f"the run file's {ENTRY} entry states {', '.join(held)} and not "
                f"{', '.join(lacked)}: a state tier is priced by all of them"
            )
        if not (isinstance(entry["state_bytes"], int) and entry["state_bytes"] > 0):
            raise ValueError(
                f"{ENTRY}.state_bytes is {entry['state_bytes']!r}, not a positive int"
            )
        for name in STATE_COPY_TERMS.values():
            term = entry[name]
            if not (
                isinstance(term, (int, float))
                and not isinstance(term, bool)
                and math.isfinite(term)
                and term >= 0
            ):
                raise ValueError(
                    f"{ENTRY}.{name} is {term!r}, not seconds per image, finite "
                    "and non-negative"
                )

    def positive(value) -> bool:
        return isinstance(value, int) and value > 0

    def law(term) -> bool:
        return (
            isinstance(term, list)
            and len(term) == 2
            and all(
                isinstance(v, (int, float)) and math.isfinite(v) and v >= 0
                for v in term
            )
        )

    for name in MATCHED:
        if not positive(entry[name]):
            raise ValueError(f"{ENTRY}.{name} is {entry[name]!r}, not a positive int")
    world = entry["tensor_parallel_size"]
    seconds = "[fixed, per chunk] seconds, finite and non-negative"
    kinds = {"chunk_bytes": (positive, "a positive int")}
    kinds |= dict.fromkeys(TERMS, (law, seconds))
    for name, (each, what) in kinds.items():
        value = entry[name]
        ranked = (
            name in PER_RANK
            and isinstance(value, list)
            and len(value) == world
            and all(map(each, value))
        )
        if not (each(value) or ranked):
            raise ValueError(
                f"{ENTRY}.{name} is {value!r}, not {what}"
                + (f", or one such a rank of {world}" if name in PER_RANK else "")
            )


def chunk_bytes(entry, k: int) -> int:
    """Rank `k`'s chunk bytes in `entry`: its one value, or the rank's own
    where it states one a rank."""
    value = entry["chunk_bytes"]
    return value[k] if isinstance(value, list) else value


def offload_view(config):
    """`config` as ATOM builds its `lmcache_offload` connector: under a
    ``multi``, a copy holding that sub-connector's transfer config, as
    `MultiConnector` builds each sub; else `config` itself."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    def name(kv):
        return KVConnectorFactory.canonical_name(kv.get("kv_connector", "moriio"))

    kv = getattr(config, "kv_transfer_config", None) or {}
    if not kv or name(kv) != "multi":
        return config
    for sub in kv.get("connectors") or ():
        if name(sub) == "lmcache_offload":
            view = copy.copy(config)
            view.kv_transfer_config = sub
            return view
    raise ValueError("this multi connector lists no lmcache_offload sub-connector")


def layout_of(config) -> str:
    """The offload layout ATOM's connector selects for `config`, read as its
    workers and scheduler half read it (`select_offload_layout`)."""
    from atom.kv_transfer.offload import config as offcfg

    return offcfg.select_offload_layout(offload_view(config))


def tier_config(entry, config):
    """The LMCache config each rank's worker builds for ATOM's `config`, its
    CPU size before ATOM splits it over the stages (`stage_pools`), and the
    ranks of its replica. Refused unless `entry` is an `ENTRY` this reads
    (`check_entry`) and this simulates the deployment at its fit: a layout in
    `LAYOUTS`, with a state tier exactly where the entry prices one, at
    pipeline width 1 and with an ``OFFLOAD_STATE_CPU_SIZE`` that holds an image
    of the entry's, a CPU tier, no field of `UNMODELLED` set, and the chunk
    size and replica width (stages x TP) the entry was fitted at. Under a
    ``multi``, the ``lmcache_offload`` sub-connector's config is read
    (`offload_view`)."""
    from atom.kv_transfer.offload import config as offcfg

    check_entry(entry)
    config = offload_view(config)
    if (layout := offcfg.select_offload_layout(config)) not in LAYOUTS:
        raise ValueError(
            f"lmcache_offload's {layout!r} layout is not simulated: its codec "
            "keeps a request-state object this does not model (DeepSeek-V4's "
            "SLOT sidecar, a GDN page-image state tier); only "
            f"{', '.join(LAYOUTS)} are"
        )
    stated = STATE_FIELDS[0] in entry
    if (layout in STATE_LAYOUTS) != stated:
        raise ValueError(
            f"lmcache_offload's {layout!r} layout keeps "
            f"{'a' if layout in STATE_LAYOUTS else 'no'} state tier beside its "
            f"chunks, and the run file's {ENTRY} entry "
            f"{'prices one' if stated else 'states no ' + ', '.join(STATE_FIELDS)}"
        )
    if stated:
        from atom.model_engine.state_offload import state_tier_cpu_bytes

        if (stages := getattr(config, "pipeline_parallel_size", 1)) > 1:
            raise ValueError(
                f"lmcache_offload's {layout!r} layout is simulated at pipeline "
                f"width 1; this deployment runs pipeline_parallel_size {stages}, "
                "whose stages each keep their own state image"
            )
        if state_tier_cpu_bytes() < entry["state_bytes"]:
            raise ValueError(
                f"OFFLOAD_STATE_CPU_SIZE gives the state tier "
                f"{state_tier_cpu_bytes()} B, less than one "
                f"{entry['state_bytes']} B image, where ATOM's codec refuses "
                "to start"
            )
    # As each rank's worker builds its engine's config.
    cfg = offcfg.build_lmcache_config(config.kv_transfer_config)
    if not cfg.local_cpu:
        raise ValueError("lmcache_offload is simulated with its CPU tier on")
    if unmodelled := [f for f in UNMODELLED if getattr(cfg, f) not in (None, False)]:
        raise ValueError(
            f"lmcache_offload is simulated with a CPU tier alone; this "
            f"deployment sets LMCache's {', '.join(unmodelled)}"
        )
    world = offcfg.lmcache_replica_world_size(config)
    for name, value in zip(MATCHED, (cfg.chunk_size, world)):
        if entry[name] != value:
            raise ValueError(
                f"the run file's {ENTRY} was fitted at {name} {entry[name]}, "
                f"and this deployment runs {value}"
            )
    return cfg, world


def stage_pools(cfg, config) -> list[int]:
    """Each pipeline stage's CPU pool in bytes, from `cfg` as `tier_config`
    gives it: the configured size scaled to the stage's layers, as ATOM's
    `scale_cpu_size_for_pp` scales it in that stage's workers."""
    from atom.kv_transfer.offload import config as offcfg

    pools = []
    for stage in range(getattr(config, "pipeline_parallel_size", 1)):
        view, scaled = copy.copy(config), copy.copy(cfg)
        view.parallel_config = copy.copy(config.parallel_config)
        view.parallel_config.pipeline_parallel_rank = stage
        offcfg.scale_cpu_size_for_pp(scaled, view)
        pools.append(int(scaled.max_local_cpu_size * 1024**3))
    return pools


def chunk_keys(tokens, chunk: int) -> list[bytes]:
    """The key of each whole chunk of `tokens`: a hash of its tokens chained on
    the key of the chunk before, as LMCache's token database keys a prefix."""
    import numpy as np

    data = np.asarray(tokens, dtype=np.int64).tobytes()
    step, key, keys = 8 * chunk, b"", []
    for end in range(step, len(data) + 1, step):
        key = hashlib.blake2b(key + data[end - step : end], digest_size=16).digest()
        keys.append(key)
    return keys


class _Chunk:
    """A held chunk or state image: its pins, when it was last pinned, and the
    tier's slots it takes."""

    __slots__ = ("pinned_at", "pins", "slots")

    def __init__(self, slots: int = 1) -> None:
        self.pins, self.pinned_at, self.slots = 0, 0.0, slots

    @property
    def can_evict(self) -> bool:
        return self.pins == 0


class Tier:
    """One rank's CPU tier: its chunk keys in `slots` slots under `policy`,
    each chunk taking `chunk_slots` of them."""

    def __init__(
        self,
        slots: int,
        policy,
        pin_timeout_s: float,
        check_s: float,
        chunk_slots: int = 1,
    ):
        self.policy, self.free, self.chunk_slots = policy, slots, chunk_slots
        self.chunks = policy.init_mutable_mapping()
        self.lookups: dict[str, list[bytes]] = {}
        self.pinned: dict[bytes, _Chunk] = {}
        self.pin_timeout_s, self.check_s, self.next_check = pin_timeout_s, check_s, 0.0
        self.counts = collections.Counter(dict.fromkeys(COUNTS, 0))

    def lookup(self, keys: list[bytes], lookup_id: str, now: float) -> int:
        """Pin the held prefix of `keys` under `lookup_id`, touch it last chunk
        first, and say how many chunks it holds."""
        self._expire(now)
        hit = []
        for key in keys:
            if (chunk := self.chunks.get(key)) is None:
                break
            chunk.pins, chunk.pinned_at = chunk.pins + 1, now
            self.pinned[key] = chunk
            hit.append(key)
        if hit:
            self.lookups[lookup_id] = hit
        for key in reversed(hit):
            self.policy.update_on_hit(key, self.chunks)
        self.counts.update(lookups=1, lookup_chunks=len(keys), hit_chunks=len(hit))
        return len(hit)

    def unpin_lookup(self, lookup_id: str) -> None:
        for key in self.lookups.pop(lookup_id, ()):
            if (chunk := self.chunks.get(key)) is not None and chunk.pins:
                chunk.pins -= 1
                if not chunk.pins:
                    del self.pinned[key]

    def held(self, keys: list[bytes]) -> int:
        """How many of `keys`, from the first, the tier holds."""
        return next((i for i, k in enumerate(keys) if k not in self.chunks), len(keys))

    def store(self, keys: list[bytes], now: float) -> int:
        """Take a chunk's slots per key, evicting while too few are free, then
        put the keys placed; how many were placed."""
        self._expire(now)
        placed, need = 0, self.chunk_slots
        for _ in keys:
            if not self.room(need):
                self.counts["store_cut"] += 1
                break
            self.free, placed = self.free - need, placed + 1
        for key in keys[:placed]:
            if key in self.chunks:
                self.free += need
                self.counts["duplicates"] += 1
            else:
                self.chunks[key] = _Chunk(need)
                self.policy.update_on_put(key)
                self.counts["stored"] += 1
        return placed

    def room(self, slots: int) -> bool:
        """Evict a candidate of the policy at a time until `slots` slots are
        free, as LMCache's CPU backend evicts for an allocation; False once the
        policy names none."""
        while self.free < slots:
            victims = self.policy.get_evict_candidates(self.chunks, 1)
            if not victims:
                return False
            for key in victims:
                self.free += self.chunks[key].slots
                del self.chunks[key]
            self.counts["evicted"] += len(victims)
        return True

    def remove(self, key) -> None:
        """Drop `key` at once, as LMCache's CPU backend removes one by force,
        telling the policy (`update_on_force_evict`) where it listens."""
        if (held := self.chunks.get(key)) is None:
            return
        self.free += held.slots
        del self.chunks[key]
        if callable(forget := getattr(self.policy, "update_on_force_evict", None)):
            forget(key)

    def _expire(self, now: float) -> None:
        """LMCache's pin monitor: unpin each chunk pinned past the timeout."""
        if now < self.next_check:
            return
        self.next_check = (math.floor(now / self.check_s) + 1) * self.check_s
        for key, chunk in list(self.pinned.items()):
            if now - chunk.pinned_at > self.pin_timeout_s:
                chunk.pins = 0
                del self.pinned[key]
                self.counts["forced_unpins"] += 1


class StateImages:
    """One rank's state images in its `tier`, as ATOM's `StateByteCodec` keeps
    them: each under a key of its own, ATOM's prefix hash apart from every
    chunk key, taking `slots` of the tier's slots, and at most `max_entries`
    of them by the codec's own count.

    The codec's count is its order of images (`keys`, its ``_cache_keys``):
    one the tier evicted stays counted until a touch, a store or a load finds
    it gone, as the codec learns of LMCache's evictions no other way. A store
    (`put`) of an image the tier holds refreshes it and copies nothing; else,
    under the count, it first removes the codec's oldest images, then takes
    its slots, evicting candidates of the tier's policy, chunks or images,
    while too few are free, and is refused when the policy names none
    (`_allocate` with no busy loop). A touch refreshes a held image in the
    policy and in the codec's order. A load (`get`) of a held image refreshes
    it as a touch does; of another it misses."""

    def __init__(self, tier: Tier, slots: int, max_entries: int) -> None:
        self.tier, self.slots, self.max_entries = tier, slots, max_entries
        self.keys: collections.OrderedDict = collections.OrderedDict()
        self.counts = collections.Counter(dict.fromkeys(STATE_COUNTS, 0))

    @staticmethod
    def key(h: int) -> bytes:
        """The tier key of the image under prefix hash `h`."""
        return b"state" + int(h).to_bytes(8, "little", signed=False)

    def held(self, h: int) -> bool:
        """Whether the tier holds the image under `h`."""
        return self.key(h) in self.tier.chunks

    def held_count(self) -> int:
        """How many images the tier holds."""
        return sum(k in self.tier.chunks for k in self.keys)

    def _refresh(self, key: bytes) -> bool:
        """`StateByteCodec._touch_key`: refresh a held image, or drop one gone
        from the codec's count; whether it is held."""
        tier = self.tier
        if key in tier.chunks:
            tier.policy.update_on_hit(key, tier.chunks)
            if key in self.keys:
                self.keys.move_to_end(key)
            return True
        self.keys.pop(key, None)
        return False

    def touch(self, h: int) -> bool:
        """Refresh the image under `h`; whether it is held."""
        self.counts["touches"] += 1
        if self._refresh(self.key(h)):
            return True
        self.counts["touches_gone"] += 1
        return False

    def put(self, h: int, now: float) -> bool:
        """Store the image under `h`; whether the tier holds it after."""
        key, tier = self.key(h), self.tier
        if self._refresh(key):
            self.counts["duplicates"] += 1
            return True
        tier._expire(now)
        while len(self.keys) >= self.max_entries:
            old, _ = self.keys.popitem(last=False)
            tier.remove(old)
            self.counts["capped"] += 1
        if not tier.room(self.slots):
            self.counts["refused"] += 1
            return False
        tier.free -= self.slots
        tier.chunks[key] = _Chunk(self.slots)
        tier.policy.update_on_put(key)
        self.keys[key] = None
        self.counts["stored"] += 1
        return True

    def get(self, h: int) -> bool:
        """Load the image under `h`; whether the tier held it."""
        self.counts["loads"] += 1
        if self._refresh(self.key(h)):
            return True
        self.counts["load_misses"] += 1
        return False


class StateLeg:
    """A rank's state tier as ATOM's `KimiK3OffloadConnector` drives it, the
    face of ATOM's `StateOffloadTier`: each store and load is handed to
    `queue` with the images it copies, one or none, and run on the rank's
    `images` at its priced end (`run`); its reports are drained as the tier's
    are, a store's source released whether or not it stored, as ATOM's
    `SaveLifecycle` releases it. A load is unreported, as the tier's
    `loads_unreported` says, from its submission until `get_finished` drains
    it. ATOM's LMCache connector passes no `deadline`
    (`_state_transfer_deadline`), so a copy has none to miss."""

    def __init__(self, images: StateImages, queue) -> None:
        self.images, self._queue = images, queue
        # `KimiK3OffloadConnector._touch_states` touches through `codec`.
        self.codec = SimpleNamespace(touch=self._touch)
        self._done: set = set()
        self._failed: set = set()
        self._indexed: set = set()
        self._index_failed: set = set()
        self._released: set = set()
        self._loads_unreported: set = set()

    def _touch(self, h: int):
        """`StateByteCodec.touch`: refreshed or gone; a CPU tier alone holds
        nothing a touch could find present and leave unrefreshed."""
        from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import TouchResult

        return TouchResult.REFRESHED if self.images.touch(h) else TouchResult.GONE

    def submit_store(self, op, unit_ids, ready_event, deadline=None) -> None:
        """Queue the store of `op`'s image; an image already held copies none."""
        del unit_ids, ready_event, deadline
        self._queue("state_save", op, 0 if self.images.held(op.prefix_hash) else 1)

    def submit_load(self, req_id, h: int, slot, deadline=None) -> None:
        """Queue the load of the image under `h` for `req_id`."""
        del slot, deadline
        self._loads_unreported.add(req_id)
        self._queue("state_load", SimpleNamespace(req_id=req_id, prefix_hash=h), 1)

    def loads_unreported(self) -> set:
        """The requests whose state load is still to report."""
        return set(self._loads_unreported)

    def run(self, kind: str, what, now: float) -> None:
        """Run the state copy `what` of `kind` at its priced end `now`."""
        if kind == "state_save":
            stored = self.images.put(what.prefix_hash, now)
            self._released.add(what)
            (self._indexed if stored else self._index_failed).add(what)
        else:
            hit = self.images.get(what.prefix_hash)
            (self._done if hit else self._failed).add(what.req_id)

    def take_store_reports(self) -> tuple[set, set]:
        indexed, failed = self._indexed, self._index_failed
        self._indexed, self._index_failed = set(), set()
        return indexed, failed

    def take_source_releases(self) -> set:
        released, self._released = self._released, set()
        return released

    def get_finished(self) -> tuple[set, set]:
        done, failed = self._done, self._failed
        self._done, self._failed = set(), set()
        self._loads_unreported -= done | failed
        return done, failed

    def drain(self) -> None:
        """Nothing runs off the step loop."""

    def shutdown(self) -> None:
        """No executor to join."""


class _Copies:
    """The engine's GPU connector, which copies nothing: it tells ATOM's worker
    each chunk a store placed has been read, as source-safe."""

    def __init__(self, source_safe) -> None:
        self.source_safe, self.operation = source_safe, None

    @contextlib.contextmanager
    def track_save_source(self, operation):
        self.operation, previous = operation, self.operation
        try:
            yield
        finally:
            self.operation = previous


class Engine:
    """LMCache's engine as ATOM's worker connector calls it, over one rank's
    tier, at the clock `now` reads."""

    def __init__(self, tier: Tier, chunk: int, now, source_safe) -> None:
        self.tier, self.chunk, self.now = tier, chunk, now
        self.gpu_connector = _Copies(source_safe)

    def _from(self, tokens, mask) -> tuple[int, list[bytes]]:
        """The first token `mask` keeps, and the keys of the whole chunks from it."""
        start = 0 if mask is None else len(mask) - int(mask.sum())
        return start, chunk_keys(tokens, self.chunk)[start // self.chunk :]

    def lookup_unpin(self, lookup_id: str) -> None:
        self.tier.unpin_lookup(lookup_id)

    def store(self, tokens, mask=None, **kwargs) -> None:
        from atom.kv_transfer.disaggregation.types import (
            SaveOperationId,
            SaveSourceGroupId,
        )

        start, keys = self._from(tokens, mask)
        placed = self.tier.store(keys, self.now())
        copies = self.gpu_connector
        if copies.source_safe and isinstance(copies.operation, SaveOperationId):
            for s in range(start, start + placed * self.chunk, self.chunk):
                copies.source_safe(
                    SaveSourceGroupId(copies.operation, ((s, s + self.chunk),))
                )

    def retrieve(self, tokens, mask=None, **kwargs):
        import torch

        start, keys = self._from(tokens, mask)
        got = torch.zeros(len(tokens), dtype=torch.bool)
        got[start : start + self.tier.held(keys) * self.chunk] = True
        return got


class Lanes:
    """Each writer rank's copy lanes: its load lanes as wide as its worker's
    ``load_workers`` and its save lanes as wide as its ``save_workers``.

    A copy queued on a rank starts when the clock and one of the rank's lanes
    of its kind are both there, and ends ``fixed + per_chunk x chunks`` later,
    the entry's ``load_s`` or ``store_s``; a copy of no chunk takes nothing.
    `due` hands back, in end order, each copy whose end the clock has reached,
    for the caller to run as the rank's worker runs it. Each rank's copies are
    counted, and rank 0's logged. `more` maps each further kind of copy to its
    lanes' width and its ``(fixed, per chunk)`` seconds, alike on every rank.
    `OffloadShell` and the Mooncake Store's shell
    (`compass.engines.atom.kv.mooncake_store`) price their copies here."""

    def __init__(self, rt, ranks, terms: dict, name: str, more=None) -> None:
        self._rt, self._name = rt, name
        more = more or {}
        # A term is ``[fixed, per chunk]``, or one such a rank (a pipelined
        # prefill's ranks copy other layers' chunks).
        self._terms = [
            {
                kind: tuple(t[k] if isinstance(t[0], (list, tuple)) else t)
                for kind, term in COPY_TERMS.items()
                for t in (terms[term],)
            }
            | {kind: tuple(term) for kind, (_, term) in more.items()}
            for k in range(len(ranks))
        ]
        self._free = [
            {"load": [0.0] * r.load_workers, "save": [0.0] * r.save_workers}
            | {kind: [0.0] * width for kind, (width, _) in more.items()}
            for r in ranks
        ]
        self._due: list = []  # (end, order, rank, kind, request, extra)
        self._order = itertools.count()
        self._copied = [
            {
                kind: collections.Counter(copies=0, chunks=0, seconds=0.0, waited=0.0)
                for kind in (*COPY_TERMS, *more)
            }
            for _ in ranks
        ]

    def __bool__(self) -> bool:
        return bool(self._due)

    def queue(self, k: int, kind: str, req, chunks: int, extra=None):
        """Queue rank `k`'s `kind` copy of `req`, `chunks` chunks, now; its
        priced start and end. `extra` comes back with it from `due`."""
        now, lanes = self._rt.read_clock(), self._free[k][kind]
        fixed, per_chunk = self._terms[k][kind]
        start = max(now, heapq.heappop(lanes))
        end = start + (fixed + per_chunk * chunks if chunks else 0.0)
        heapq.heappush(lanes, end)
        heapq.heappush(self._due, (end, next(self._order), k, kind, req, extra))
        copied = self._copied[k][kind]
        copied.update(copies=1, chunks=chunks)
        copied["seconds"] += end - start
        copied["waited"] += start - now
        if k == 0:
            logger.info(
                "compass: %s %s of %s, %d chunks: queued at %r, from %r to %r",
                self._name,
                kind,
                getattr(req, "req_id", req),
                chunks,
                now,
                start,
                end,
            )
        return start, end

    def due(self):
        """``(rank, kind, request, extra)`` of each copy whose priced end the
        clock has reached, in end order, each taken off as it is handed back."""
        while self._due and self._due[0][0] <= self._rt.read_clock():
            yield heapq.heappop(self._due)[2:]

    def next_end(self, kind: str) -> float:
        """The earliest priced end of a queued `kind` copy not yet handed
        back, ``inf`` with none."""
        return min((d[0] for d in self._due if d[3] == kind), default=math.inf)

    def copies(self, k: int = 0) -> dict:
        """Rank `k`'s copies of each kind: how many, their chunks, their priced
        seconds and the seconds they waited for a lane."""
        return {kind: dict(c) for kind, c in self._copied[k].items()}


class Lookup:
    """LMCache's lookup client over the tiers of `ranks`."""

    def __init__(self, shell: OffloadShell, ranks) -> None:
        self.shell, self.ranks = shell, list(ranks)

    def lookup(self, token_ids, lookup_id, request_configs=None) -> int:
        shell = self.shell
        keys = chunk_keys(token_ids, shell.chunk)
        if not keys:
            return 0
        rt = shell._rt
        shell._run_due()
        hits = [
            shell._tiers[r].lookup(keys, str(lookup_id), rt.now) for r in self.ranks
        ]
        fixed, per_chunk = shell._terms["lookup_s"]
        if rt.in_run:
            rt.advance_to(rt.now + fixed + per_chunk * len(keys))
        return min(hits) * shell.chunk

    def clear_lookup_status(self, lookup_id) -> None:
        """The client keeps no status a later call reads."""


class OffloadShell:
    """ATOM's `lmcache_offload` scheduler half, its ranks' tiers and copies
    simulated on the step loop, every pipeline stage's ranks on the head's
    shell, and under a layout of `STATE_LAYOUTS` each rank's state tier
    (`StateLeg`) beside its chunks."""

    # ATOM's `lmcache_offload` scheduler loads in `schedule()` (its base's
    # `supports_early_load`); `KVConnectorFactory.loads_early` reads this off
    # the class.
    supports_early_load = False

    def __init__(self, config) -> None:
        from lmcache.v1.lookup_client.factory import LookupClientFactory
        from lmcache.v1.memory_management import AddressManager
        from lmcache.v1.storage_backend.cache_policy import get_cache_policy

        from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator
        from atom.kv_transfer.offload.connector import (
            LMCacheOffloadConnectorScheduler,
            _build_worker,
        )
        from compass.core import runtime as clock
        from compass.engines.atom.run import spec

        self._rt = clock.installed()
        if self._rt is None:
            raise RuntimeError("no LP runtime is installed to price the tier on")
        entry = spec()[ENTRY]
        cfg, world = tier_config(entry, config)
        self.chunk = cfg.chunk_size
        self._entry = entry
        align = AddressManager.ALIGN_BYTES
        state = layout_of(config) in STATE_LAYOUTS
        self._terms = {name: tuple(entry[name]) for name in TERMS}
        # The head stage's shell, the one that schedules, keeps every stage's
        # ranks; a later stage's keeps none.
        head = not getattr(config.parallel_config, "pipeline_parallel_rank", 0)
        pools = stage_pools(cfg, config) if head else []
        self._tiers = []
        for k in range(world if head else 0):
            pool, size = pools[k * len(pools) // world], chunk_bytes(entry, k)
            # Beside state images, chunks and images share the pool by their
            # aligned bytes.
            unit = align if state else -(-size // align) * align
            self._tiers.append(
                Tier(
                    pool // unit,
                    get_cache_policy(cfg.cache_policy),
                    cfg.pin_timeout_sec,
                    cfg.pin_check_interval_sec,
                    -(-size // align) if state else 1,
                )
            )
        factory = vars(LookupClientFactory)["create_lookup_client"]
        raised = []

        def lookup(cfg, meta, *args):
            try:
                ids = cfg.get_lookup_server_worker_ids(meta.use_mla, meta.world_size)
                return Lookup(self, ids or range(meta.world_size))
            except Exception as e:
                raised.append(e)
                raise

        # The scheduler half builds its lookup client once, here.
        LookupClientFactory.create_lookup_client = staticmethod(lookup)
        try:
            self._inner = LMCacheOffloadConnectorScheduler(config)
        finally:
            LookupClientFactory.create_lookup_client = factory
        built = self._inner._impl._lookup_client
        # ATOM binds a client of LMCache's behind its adapter (`as_lookup_client`).
        if not isinstance(getattr(built, "client", built), Lookup):
            why = f"raised {raised[0]!r}" if raised else "did not build it"
            raise RuntimeError(  # noqa: TRY004 - a refusal, not a type error
                "lmcache_offload's scheduler half has no simulated lookup client "
                "and would look nothing up: LMCache's "
                f"LookupClientFactory.create_lookup_client {why}"
            ) from next(iter(raised), None)
        self._ranks, self._states, more = [], [], None
        if state:
            # The engine's state tier ages on the LP clock (`run.state_clock`).
            from atom.model_engine.state_offload import state_tier_cpu_bytes
            from compass.engines.atom.run import state_clock

            state_clock.install()

            image_slots = -(-entry["state_bytes"] // align)
            # `state_tier_cpu_entries` at PP 1, which `tier_config` holds.
            max_entries = state_tier_cpu_bytes() // entry["state_bytes"]
            more = {
                kind: (STATE_LANES, (entry[term], 0.0))
                for kind, term in STATE_COPY_TERMS.items()
            }
        for k, tier in enumerate(self._tiers):
            rank = _build_worker(config)
            safe = rank._source_group_safe if rank._early_release else None
            rank._engine = Engine(tier, self.chunk, self._rt.read_clock, safe)
            rank.chunk_size, rank._rank = self.chunk, k
            if state:
                images = StateImages(tier, image_slots, max_entries)
                rank._state_tier = StateLeg(images, functools.partial(self._queue, k))
                self._states.append(rank._state_tier)
            self._ranks.append(rank)
        self._lanes = Lanes(self._rt, self._ranks, self._terms, ENTRY, more)
        self._tp = KVOutputAggregator(world_size=world)
        self._held = None  # what the ranks reported at the previous call

    def __getattr__(self, name: str):
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def _chunks(self, kind: str, req) -> int:
        """The chunks ATOM's worker copies for `req`'s load or save."""
        if kind == "load":
            hbm = req.load_spec.hbm_cached_tokens
            lmc = req.load_spec.lmcache_cached_tokens
            return (
                (lmc - hbm) // self.chunk if lmc > hbm and not hbm % self.chunk else 0
            )
        whole = len(req.token_ids) // self.chunk
        return max(0, whole - req.save_spec.skip_leading_tokens // self.chunk)

    def _queue(self, k: int, kind: str, req, chunks: int | None = None) -> None:
        """Queue rank `k`'s `kind` copy of `req`: of the chunks ATOM's worker
        copies for a load or save, or of `chunks`, a state copy's images."""
        if chunks is None:
            chunks = self._chunks(kind, req)
        self._lanes.queue(k, kind, req, chunks)

    def _run_due(self) -> None:
        """Run each copy whose priced end the clock has reached, as its rank's
        worker runs it, in end order."""
        for k, kind, req, _ in self._lanes.due():
            rank = self._ranks[k]
            if kind == "load":
                rank._guard(kind, rank._do_load_req, req)
            elif kind == "save":  # at its priced end its KV's forward has run
                rank._guard(kind, rank._do_save_req, req, producer_event=_RAN)
            else:
                self._states[k].run(kind, req, self._rt.read_clock())

    def bind_block_manager(self, block_manager) -> None:
        """Refuse a state tier whose image is not the one the engine plans,
        then let ATOM's scheduler half bind `block_manager`.

        The engine's `StateOffloadIndex` holds as many images as
        `state_tier_cpu_entries` gives its PAGE-backed checkpoint spec, and the
        ranks' `StateImages` as many as the entry's ``state_bytes`` does, so the
        two must be one image; an engine that plans no such spec gives ATOM's
        worker no layout id, and its worker builds no state tier."""
        if self._states:
            coordinator = getattr(block_manager, "paged_state_checkpoints", None)
            spec = getattr(getattr(coordinator, "store", None), "spec", None)
            if spec is None:
                raise ValueError(
                    "lmcache_offload's kimi_k3 layout is simulated with the "
                    "engine's PAGE-backed state checkpoints, and this engine "
                    "plans none: ATOM's worker would build no state tier"
                )
            if spec.image_bytes != self._entry["state_bytes"]:
                raise ValueError(
                    f"the run file's {ENTRY} was fitted at state_bytes "
                    f"{self._entry['state_bytes']}, and this deployment's state "
                    f"image is {spec.image_bytes} B"
                )
        self._inner.bind_block_manager(block_manager)

    @staticmethod
    def _state_leg(rank, meta) -> None:
        """The state half of the rank's `start_load_kv`, which ATOM's K3 worker
        runs before its KV leg: its touches, its joint park and its loads by
        ATOM's own methods, and each store handed to its tier with the fence
        `_RAN`, as each save is."""
        rank._touch_states(meta)
        rank._arm_joint_loads(meta)
        rank._start_state_loads(meta)
        for op, unit_ids in getattr(meta, "state_stores", None) or ():
            rank._state_tier.submit_store(op, tuple(int(u) for u in unit_ids), _RAN)

    def build_connector_meta(self):
        """ATOM's metadata, each rank's share of it queued as its worker takes
        it: with a state tier its state leg first (`_state_leg`), then a lookup
        of the step that is no load unpinned, each load and save on its
        queue."""
        meta = self._inner.build_connector_meta()
        self._run_due()
        for k, rank in enumerate(self._ranks):
            if self._states:
                self._state_leg(rank, meta)
            loads = [r for r in meta.requests if r.load_spec is not None]
            loading = {str(r.req_id) for r in loads if rank._do_load}
            for lookup_id in meta.lookup_requests_in_step:
                if str(lookup_id) not in loading:
                    rank._lookup_unpin(lookup_id)
            for req in meta.requests:
                if req.load_spec is not None and rank._do_load:
                    self._queue(k, "load", req)
                if req.save_spec is not None and rank._do_save:
                    self._queue(k, "save", req)
        return meta

    def process_completions(self, output):
        """Run the copies due; report what the ranks gave at the previous
        call, then let ATOM's scheduler half read it."""
        self._run_due()
        outs = [rank.get_finished() for rank in self._ranks]
        # With no rank reporting, no pending key reaches every rank: aggregating
        # would rescan them all for nothing.
        held = self._tp.aggregate(outs) if any(not o.is_empty() for o in outs) else None
        held, self._held = self._held, held
        for field in dataclasses.fields(held) if held is not None else ():
            value = getattr(held, field.name)
            if isinstance(value, set):
                getattr(output, field.name).update(value)
        return self._inner.process_completions(output)

    def has_pending_work(self) -> bool:
        held = self._held is not None and not self._held.is_empty()
        return bool(self._lanes) or held or self._inner.has_pending_work()

    def offload_statistics(self) -> dict:
        """ATOM's counters, rank 0's priced copies, and the tiers' counts
        summed over the ranks, with what rank 0's tier holds; under ``ranks``,
        by rank, its tier's counts with what it holds and its priced copies;
        with a state tier, under ``state``, the ranks' images' counts summed,
        with the images rank 0's tier holds. A shell keeping no rank, a later
        pipeline stage's, states nothing."""
        if not self._tiers:
            return {}
        images = {k: leg.images.held_count() for k, leg in enumerate(self._states)}
        ranks = {}
        for k, tier in enumerate(self._tiers):
            held = len(tier.chunks) - images.get(k, 0)
            ranks[str(k)] = {
                "tier": dict(tier.counts) | {"held_chunks": held},
                "copies": self._lanes.copies(k),
            }
        tiers = collections.Counter()
        for tier in self._tiers:
            tiers.update(tier.counts)  # `+` would drop the zeros
        out = {
            "connector": self._inner.get_statistics(),
            "copies": self._lanes.copies(),
            "tier": dict(tiers) | {"held_chunks": ranks["0"]["tier"]["held_chunks"]},
            "ranks": ranks,
        }
        if not self._states:
            return out
        counts = collections.Counter()
        for leg in self._states:
            counts.update(leg.images.counts)
        return out | {"state": dict(counts) | {"held_images": images[0]}}
