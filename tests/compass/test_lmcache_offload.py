# SPDX-License-Identifier: MIT
"""ATOM's `lmcache_offload` connector on a simulated run.

The engine tests build the connector's scheduler half the way an engine
process does, inside `compass_run.engine`, against an authority served here,
and drive ATOM's own MiniMax-M3 offload scheduler through it on the step loop:
a save, then a lookup on every rank and the load it arms, each reported one
step after the step that runs it, at times derived by hand from the entry's
terms. The Kimi-K3 engine tests drive ATOM's K3 halves the same way, each
rank with its state tier: a state store indexed at its priced end, touches
that say which ranks still hold an image, a joint load reported once both its
legs have landed, and the refusals of an entry, a deployment and an engine
that disagree on the state tier. The tier tests drive one rank's tier under
ATOM's SLRU policy, and the fit test fits an entry on log lines written here;
`test_lmcache_offload_state` tests the state tier without an engine.
"""

import argparse
import json
import math
from types import SimpleNamespace

import platforms
import pytest
import test_parity_record as parity_test
from conftest import atom_config_double
from test_dp_step_max import runner
from test_memory_readings import DOCUMENT
from test_run_refusal_summary import STAGE1
from test_runner_control_refusals import Worker
from transformers import PretrainedConfig

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.types import (
    KVConnectorOutput,
    LoadOperationId,
    StateStoreOperationId,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
    STATE_LOAD_DISPOSITION_CHANNEL,
    KimiK3OffloadConnector,
    KimiK3OffloadScheduler,
)
from atom.kv_transfer.offload.hybrid.m3.connector import (
    M3OffloadConnector,
    M3OffloadScheduler,
)
from atom.kv_transfer.offload.metadata import (
    LMCacheOffloadMetadata,
    LMCacheReqMeta,
    LoadSpec,
)
from atom.model_engine.engine_stats import EngineStats
from atom.utils import forward_context
from atom.utils.distributed import utils as dist_utils
from compass.core import runtime as clock
from compass.core.clock import ClockAuthority
from compass.core.clock_transport import connect, serve
from compass.core.runtime import LPRuntime
from compass.cost.records import read
from compass.engines.atom import parity
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import runfile
from compass.engines.atom.kv.connector import SimulatedKVConnector
from compass.engines.atom.kv.lmcache_offload import (
    ENTRY,
    STATE_COUNTS,
    Lookup,
    OffloadShell,
    StateImages,
    StateLeg,
    Tier,
    chunk_keys,
    tier_config,
)
from compass.engines.atom.runner.overrides import NonAllocatingRunner, RunnerRefusal
from compass.pricing import StepStubBackend
from compass.pricing.step.step_linear_fit import fit_offload

CHUNK, BLOCK, TP = 8, 4, 2
STEP = 0.01  # the step loop's clock calls, one per step
LOOKUP_S, STORE_S, LOAD_S = [2.0**-10, 2.0**-12], [2.0**-8, 2.0**-9], [2.0**-8, 2.0**-7]
CHUNK_BYTES = 2**27
SLOTS = 6  # a 0.75 GiB tier of 128 MiB chunks
OFFLOAD = {"kv_connector": "lmcache_offload", "kv_role": "offload"}
LMCACHE = {
    "LMCACHE_CHUNK_SIZE": str(CHUNK),
    "LMCACHE_LOCAL_CPU": "True",
    "LMCACHE_MAX_LOCAL_CPU_SIZE": "0.75",
    "LMCACHE_CACHE_POLICY": "ATOM_SLRU",
    "OFFLOAD_MIN_LOAD_TOKENS": str(CHUNK),
}
#: MiniMax-M3 as ATOM's offload layout and LMCache's key namespace read it.
M3 = {
    "architectures": ["MiniMaxM3SparseForCausalLM"],
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "hidden_size": 256,
    "head_dim": 32,
}


def _entry(**fields):
    return {
        "chunk_size": CHUNK,
        "tensor_parallel_size": TP,
        "chunk_bytes": CHUNK_BYTES,
        "lookup_s": LOOKUP_S,
        "store_s": STORE_S,
        "load_s": LOAD_S,
        **fields,
    }


def _config(kv=OFFLOAD, **overrides):
    return atom_config_double(
        kv_transfer_config=kv,
        hf_config=PretrainedConfig.from_dict(M3),
        tensor_parallel_size=TP,
        kv_cache_block_size=BLOCK,
        kv_cache_dtype="fp8",
        **overrides,
    )


def _seq(name, tokens):
    return SimpleNamespace(
        id=name,
        token_ids=list(tokens),
        num_prompt_tokens=len(tokens),
        num_tokens=len(tokens),
        num_cached_tokens=0,
        block_table=list(range(-(-len(tokens) // BLOCK))),
    )


def _at_step(t: float) -> float:
    """The first step at or after `t`."""
    return math.ceil(t / STEP - 1e-9) * STEP


class Engine:
    """An engine process's connector on the step loop, against an authority
    served here; every other LP idles."""

    def __init__(self, tmp_path, monkeypatch, entry=None, config=None) -> None:
        for name, value in LMCACHE.items():
            monkeypatch.setenv(name, value)
        registry = KVConnectorFactory._registry
        for name in ("lmcache_offload", "multi"):
            monkeypatch.setitem(registry, name, registry[name])
        monkeypatch.setattr(clock, "_installed", None)
        monkeypatch.setattr(dist_utils, "LP_OF_RANK", None)
        run = {
            "clock_endpoint": "tcp://127.0.0.1:0",
            "bound_s": 60.0,
            "admission_s": 0.54e-3,
            "ipc_s": 2.0**-10,
            "stream_s": 2.0**-12,
            "machine": DOCUMENT,
            "out_dir": str(tmp_path),
            ENTRY: entry or _entry(),
        }
        table = compass_run.channel_table(run)
        self.served = serve(
            ClockAuthority(table, bound_s=run["bound_s"]), run["clock_endpoint"]
        )
        run["clock_endpoint"] = self.served.endpoint
        (tmp_path / "run.json").write_text(json.dumps(run))
        monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
        self.idle = [
            connect(lp, self.served.endpoint)
            for lp in table.registry.ids()
            if lp.name != "engine"
        ]
        for conn in self.idle:
            conn.send(("NER", math.inf, [], math.inf))
        self.config = config or _config()
        # As `Config` resolves it, from the environment set above.
        self.config.offload_min_load_tokens = (
            KVConnectorFactory.resolve_min_load_tokens(self.config)
        )
        with compass_run.engine(self.config):
            self.shell = KVConnectorFactory.create_connector(self.config, "scheduler")
        self.rt = clock.installed()
        self.reported = []  # (step, what ATOM's scheduler half reported)

    def step(self) -> None:
        self.rt.advance_to(self.rt.now + STEP)
        out = self.shell.process_completions(KVConnectorOutput())
        done = [*out.finished_saving, *out.finished_loading, *out.failed_loading]
        if done:
            self.reported.append((self.rt.now, sorted(map(str, done))))

    def finish(self) -> None:
        try:
            while self.rt.next_event(math.inf) != math.inf:
                pass
        finally:
            self.served.close()


def test_the_factory_builds_atom_s_scheduler_half_over_a_tier_per_rank(
    tmp_path, monkeypatch
):
    engine = Engine(tmp_path, monkeypatch)
    shell = engine.shell
    assert isinstance(shell, OffloadShell)
    impl = shell._inner._impl
    assert type(impl) is M3OffloadScheduler
    assert impl.chunk_size == CHUNK
    # LMCache's default lookup scope is every worker of the replica; ATOM
    # binds the client behind its adapter (`as_lookup_client`).
    assert isinstance(impl._lookup_client.client, Lookup)
    assert list(impl._lookup_client.ranks) == [0, 1]
    assert [type(r) for r in shell._ranks] == [M3OffloadConnector] * TP
    assert [t.free for t in shell._tiers] == [SLOTS] * TP
    assert {type(t.policy).__name__ for t in shell._tiers} == {"SLRUCachePolicy"}
    engine.finish()


def test_a_saved_prefix_is_looked_up_on_every_rank_and_loaded_at_its_priced_end(
    tmp_path, monkeypatch
):
    engine = Engine(tmp_path, monkeypatch)
    shell, rt = engine.shell, engine.rt
    prefix = list(range(1, 4 * CHUNK + 1))  # four whole chunks

    a = _seq("a", prefix)
    shell.update_state_after_alloc(a)
    a.num_cached_tokens = len(prefix)  # its prefill has run
    [save] = shell.build_connector_meta().requests
    assert save.save_spec.skip_leading_tokens == 0
    stored = STORE_S[0] + 4 * STORE_S[1]
    while rt.now < stored + 3 * STEP:
        engine.step()
    assert [len(t.chunks) for t in shell._tiers] == [4, 4]

    # The suffix is a fifth whole chunk, asked for and not held.
    b = _seq("b", prefix + list(range(100, 100 + CHUNK)))
    asked = rt.now
    assert shell.get_num_new_matched_tokens(b) == (4 * CHUNK, True)
    assert rt.now == pytest.approx(asked + LOOKUP_S[0] + 5 * LOOKUP_S[1])
    assert [len(t.pinned) for t in shell._tiers] == [4, 4]
    shell.update_state_after_alloc(b)
    sent = rt.now
    [load] = shell.build_connector_meta().requests
    assert (load.load_spec.hbm_cached_tokens, load.load_spec.lmcache_cached_tokens) == (
        0,
        4 * CHUNK,
    )
    loaded = sent + LOAD_S[0] + 4 * LOAD_S[1]
    while rt.now < loaded + 3 * STEP:
        engine.step()

    print("\nreported", engine.reported)
    # Each copy runs at the first step at or after its end, and is reported at
    # the step after that one, as the engine's aggregation answers.
    assert engine.reported == [
        (pytest.approx(_at_step(stored) + STEP), ["a"]),
        (pytest.approx(sent + _at_step(loaded - sent) + STEP), ["b"]),
    ]
    stats = shell.get_statistics()
    assert stats["saved_tokens"] == stats["loaded_tokens"] == 4 * CHUNK
    assert (stats["save_requests"], stats["load_requests"]) == (1, 1)
    # The load released the lookup's pins on every rank.
    assert [len(t.pinned) for t in shell._tiers] == [0, 0]
    said = shell.offload_statistics()
    # Nothing was evicted, and the counts say so.
    assert said["tier"] == {
        "stored": 8,
        "evicted": 0,
        "duplicates": 0,
        "store_cut": 0,
        "forced_unpins": 0,
        "lookups": 2,
        "lookup_chunks": 10,
        "hit_chunks": 8,
        "held_chunks": 4,
    }
    assert said["copies"]["load"] == {
        "copies": 1,
        "chunks": 4,
        "seconds": pytest.approx(loaded - sent),
        "waited": 0.0,
    }
    assert LoadOperationId("b", 0) not in shell._inner._impl._load_inflight_tokens
    engine.finish()


def test_a_shell_that_has_done_nothing_reports_every_count_as_zero(
    tmp_path, monkeypatch
):
    engine = Engine(tmp_path, monkeypatch)
    said = engine.shell.offload_statistics()
    assert said["tier"] == {
        "stored": 0,
        "evicted": 0,
        "duplicates": 0,
        "store_cut": 0,
        "forced_unpins": 0,
        "lookups": 0,
        "lookup_chunks": 0,
        "hit_chunks": 0,
        "held_chunks": 0,
    }
    nothing = {"copies": 0, "chunks": 0, "seconds": 0.0, "waited": 0.0}
    assert said["copies"] == {"load": nothing, "save": nothing}
    engine.finish()


def test_a_lookup_client_factory_that_raises_refuses_the_start(tmp_path, monkeypatch):
    """ATOM's scheduler half catches the factory's error and runs with no
    lookup client, which would look nothing up; the simulated start refuses."""
    from lmcache.v1.config import LMCacheEngineConfig

    def newer(self, *args):
        raise TypeError("get_lookup_server_worker_ids() takes 2 arguments")

    monkeypatch.setattr(LMCacheEngineConfig, "get_lookup_server_worker_ids", newer)
    with pytest.raises(
        RuntimeError, match="LookupClientFactory.create_lookup_client raised TypeError"
    ) as refused:
        Engine(tmp_path, monkeypatch)
    assert isinstance(refused.value.__cause__, TypeError)


def test_a_deployment_and_its_run_file_agree_on_the_tier(tmp_path, monkeypatch):
    run = {ENTRY: _entry()}
    with pytest.raises(ValueError, match="offloads no KV through lmcache_offload"):
        compass_run._offload_tier(_config({}), run)
    with pytest.raises(ValueError, match=f"has no {ENTRY} entry"):
        compass_run._offload_tier(_config(), {})
    dp2 = _config()
    dp2.parallel_config.data_parallel_size = 2
    with pytest.raises(ValueError, match="this deployment runs data_parallel_size 2"):
        compass_run._offload_tier(dp2, run)
    with pytest.raises(ValueError, match="lmcache_offload.load_s is"):
        compass_run._offload_tier(_config(), {ENTRY: _entry(load_s=[1.0])})


def test_an_entry_fitted_at_another_chunk_size_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="fitted at chunk_size 16, and this"):
        Engine(tmp_path, monkeypatch, _entry(chunk_size=16))


def test_the_compass_runner_builds_the_worker_half_that_moves_nothing(monkeypatch):
    registry = KVConnectorFactory._registry
    for name in ("lmcache_offload", "multi"):
        monkeypatch.setitem(registry, name, registry[name])
    built = []
    monkeypatch.setattr(
        forward_context,
        "set_kv_cache_data",
        lambda _, config, **k: built.append(
            KVConnectorFactory.create_connector(config, "worker")
        ),
    )
    runner_ = object.__new__(NonAllocatingRunner)
    runner_.config = _config()
    assert runner_.allocate_kv_cache(100) is True
    assert [type(w) for w in built] == [SimulatedKVConnector]
    runner_.config = _config({"kv_connector": "mooncake"})
    with pytest.raises(RunnerRefusal, match="'lmcache_offload' and 'mooncake_store'"):
        runner_.allocate_kv_cache(100)


def test_compass_run_writes_the_entry_its_flag_names(tmp_path):
    (tmp_path / "stub.json").write_text(json.dumps({"decode_step": 0.01}))
    (tmp_path / "entry.json").write_text(json.dumps(_entry()))
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)
    args = parser.parse_args(
        ["--step-stub", str(tmp_path / "stub.json")]
        + platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)
        + ["--store", str(tmp_path / "store")]
        + ["--lmcache-offload", str(tmp_path / "entry.json")]
    )
    assert runfile.build(args, ["--model", str(tmp_path)])[ENTRY] == _entry()


@pytest.mark.usefixtures("unpriced")
def test_a_window_resuming_past_an_offload_load_keeps_its_prompt_key(
    tmp_path, monkeypatch
):
    """The tier filled [64, 128) between request 0's first and third windows:
    the record digests on past it, leaving the loaded tokens out, as a
    cached prefix's are; a load that ends elsewhere still refuses."""
    batches = parity_test._drive(tmp_path / "source", monkeypatch, {0: [0]})[0][0]
    [req_id] = batches[0].req_ids
    monkeypatch.setenv(parity.ENV, str(tmp_path / "record"))
    meta = LMCacheOffloadMetadata()
    meta.add_request(
        LMCacheReqMeta(
            req_id,
            parity_test._prompt(0)[:128],
            [0],
            load_spec=LoadSpec(64, 128, can_load=True),
            load_operation=LoadOperationId(req_id, 0),
        )
    )
    loaded = parity_test._Runner(parity_test._config())
    loaded.forward(batches[0])
    parity.record_kv(loaded, meta)
    for batch in batches[2:]:
        loaded.forward(batch)
    loaded._parity_record.write()
    tokens = parity_test._prompt(0)
    [line] = [s for s in read(tmp_path / "record")[0] if s.get("kv")]
    assert line["kv"] == [
        [parity_test._key(tokens[:64] + tokens[128:]), "load", 64, 128]
    ]
    elsewhere = parity_test._Runner(parity_test._config())
    elsewhere.forward(batches[0])
    meta.requests[0].load_spec = LoadSpec(64, 112, can_load=True)
    parity.record_kv(elsewhere, meta)
    with pytest.raises(ValueError, match="starts at token 128, not at 64"):
        elsewhere.forward(batches[2])


def _slru(slots):
    from lmcache.v1.storage_backend.cache_policy import get_cache_policy

    from atom.kv_transfer.offload.cache_policy import register_slru_policy

    register_slru_policy()
    return Tier(slots, get_cache_policy("ATOM_SLRU"), 300.0, 30.0)


def test_a_full_tier_evicts_what_slru_leaves_unprotected_and_no_pinned_chunk():
    tier = _slru(4)
    a, b, c, d = (chunk_keys(range(k, k + 3 * CHUNK), CHUNK) for k in (0, 50, 90, 140))
    assert tier.store(a[:2], 0.0) == 2
    # A hit promotes both chunks; protection holds half the tier's, so the
    # first one touched last, a[0], stays protected and a[1] goes back.
    assert tier.lookup(a[:2], "x", 1.0) == 2
    tier.unpin_lookup("x")
    assert tier.store(b[:2], 2.0) == 2
    assert tier.store(c[:2], 3.0) == 2
    # Probation goes first: a[1], then b[0]. LRU would have taken a[0] too.
    assert set(tier.chunks) == {a[0], b[1], *c[:2]}
    assert tier.lookup(c[:2], "y", 4.0) == 2
    # Two slots free up, then only pinned chunks are left: the store is cut.
    assert tier.store(d, 5.0) == 2
    assert set(tier.chunks) == {*c[:2], *d[:2]}
    assert tier.counts["evicted"] == 4
    assert tier.counts["store_cut"] == 1
    # The pin monitor, at its first check past the timeout, unpins them.
    assert tier.lookup([], "z", 300.0) == 0
    assert len(tier.pinned) == 2
    assert tier.lookup([], "z", 330.0) == 0
    assert (len(tier.pinned), tier.counts["forced_unpins"]) == (0, 2)


def test_a_chunk_stored_twice_takes_one_slot():
    tier = _slru(4)
    keys = chunk_keys(range(2 * CHUNK + 3), CHUNK)
    assert len(keys) == 2  # the tail is no whole chunk
    assert tier.store(keys, 0.0) == tier.store(keys, 1.0) == 2
    assert (tier.free, tier.counts["duplicates"]) == (2, 2)


def test_the_entry_is_fitted_on_the_copies_and_the_lookups_the_logs_state(tmp_path):
    lines = [
        f"[atom] LMCache M3 PAGE offload worker rank={r}: page_regions=301 "
        f"bytes_per_block=5056512 chunk=256 gpu_staging_chunk_bytes=10113024 "
        "gpu_staging_buffer_chunks=4"
        for r in (0, 1)
    ]
    for n in range(1, 9):
        lines.append(
            f"[OFFLOAD-SAVE-PROF] rank=0 req=r toks={256 * n} skip=0 chunks={n} "
            f"groups=1 total_bytes=1 total_ms={1.0 + 2.0 * n:.2f}"
        )
        lines.append(
            f"[OFFLOAD-LOAD-PROF] rank=0 req=r hbm=0 lmc={256 * n} retrieved=1 "
            f"status=ok chunks={n} groups=1 total_ms={0.5 + 1.5 * n:.2f}"
        )
    counts = {"lookup_n": 0, "lookup_prompt_tokens": 0, "lookup_us": 0}
    for n in range(1, 7):
        counts = {
            "lookup_n": counts["lookup_n"] + n,
            "lookup_prompt_tokens": counts["lookup_prompt_tokens"] + 256 * n * n,
            "lookup_us": counts["lookup_us"] + 300 * n + 4 * n * n,
        }
        lines.append(f"[atom] [OFFLOAD-PERF] {json.dumps(counts)} | {{}}")
    (tmp_path / "server.log").write_text("\n".join(lines) + "\n")

    entry, _ = fit_offload([tmp_path / "server.log"])

    print(json.dumps(entry))
    assert (entry["chunk_size"], entry["tensor_parallel_size"]) == (256, 2)
    assert entry["chunk_bytes"] == 10113024
    assert entry["store_s"] == pytest.approx([1e-3, 2e-3], rel=1e-6)
    assert entry["load_s"] == pytest.approx([0.5e-3, 1.5e-3], rel=1e-6)
    assert entry["lookup_s"] == pytest.approx([300e-6, 4e-6], rel=1e-6)
    assert entry["fit"]["logs"] == [str(tmp_path / "server.log")]
    other = tmp_path / "other.log"
    other.write_text(lines[0].replace("chunk=256", "chunk=128") + "\n")
    with pytest.raises(ValueError, match="an entry is fitted on one"):
        fit_offload([tmp_path / "server.log", other])


def test_a_client_run_counts_its_own_hits_and_copies(monkeypatch, tmp_path):
    """Client run 1's offload is the engine's at its end less that at client
    run 0's, a level as it stands, with the hit rates of what it counted."""
    run = {
        "admission_s": 0.54e-3,
        "ipc_s": 0.001,
        "stream_s": 0.002,
        "bound_s": 10.0,
        "clock_endpoint": "inproc:unused",
        "out_dir": str(tmp_path),
    }
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
    a = compass_run._RecordingAuthority(run)
    stats = EngineStats(enable_prefix_caching=True)
    said = {"loaded_tokens": 0, "loads_pending": 0}
    kv = SimpleNamespace(
        offload_statistics=lambda: {"connector": dict(said), "tier": {"evicted": 0}}
    )
    core = SimpleNamespace(
        runner_mgr=Worker(runner(StepStubBackend(STAGE1))),
        scheduler=SimpleNamespace(kv_connector=kv, engine_stats=stats),
    )
    monkeypatch.setattr(
        clock,
        "_installed",
        LPRuntime(compass_run.ENGINE, compass_run.channel_table(run), None),
    )
    stats.update_cache(100, 1000, 100, 100, 1000)
    said.update(loaded_tokens=400, loads_pending=3)
    compass_run._engine_hand_in(run, core, {}, client_run=0)
    stats.update_cache(300, 2000, 300, 300, 2000)
    said.update(loaded_tokens=1400, loads_pending=1)
    compass_run._engine_hand_in(run, core, {}, client_run=1)

    def counted(k):
        return compass_run._read_hand_ins(
            run, tmp_path / compass_run.CLIENT_DIR.format(k), False
        )

    out = compass_run._summary(run, a, a, 0.0, counted(1), counted(0))["offload"]
    [(lp, offload)] = out.items()
    assert lp == "engine"
    assert offload["connector"] == {"loaded_tokens": 1000, "loads_pending": 1}
    assert offload["cache"]["full_tokens"] == 2000
    assert offload["gpu_hit_rate"] == pytest.approx(300 / 2000)
    assert offload["cpu_hit_rate"] == pytest.approx(1000 / 2000)


#: Kimi-K3's state tier at test scale: a 256 MiB image, a store and a load
#: priced at a whole number of steps' fractions, and a 0.5 GiB state budget,
#: which holds two images.
IMAGE, STATE_STORE_S, STATE_LOAD_S = 2**28, 2.0**-5, 2.0**-4
STATE_GIB, STATE_ENTRIES = "0.5", 2


class _KimiLinear(PretrainedConfig):
    """A text config of the `kimi_linear` family, which ATOM's offload
    selector maps to the `kimi_k3` layout."""

    model_type = "kimi_linear"


#: As ATOM's offload layout and LMCache's key namespace read Kimi-K3.
KIMI = {
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 1,
    "hidden_size": 256,
    "kv_lora_rank": 64,
    "qk_rope_head_dim": 16,
}


def _kimi_entry(**fields):
    return _entry(
        state_bytes=IMAGE,
        state_store_s=STATE_STORE_S,
        state_load_s=STATE_LOAD_S,
        **fields,
    )


def _kimi_config(kv=OFFLOAD):
    return atom_config_double(
        kv_transfer_config=kv,
        hf_config=_KimiLinear(**KIMI),
        tensor_parallel_size=TP,
        kv_cache_block_size=BLOCK,
        kv_cache_dtype="fp8",
    )


def _kimi(tmp_path, monkeypatch, entry=None):
    monkeypatch.setenv("OFFLOAD_STATE_CPU_SIZE", STATE_GIB)
    return Engine(tmp_path, monkeypatch, entry or _kimi_entry(), _kimi_config())


def test_the_factory_builds_atom_s_k3_halves_with_a_state_tier_per_rank(
    tmp_path, monkeypatch
):
    from lmcache.v1.memory_management import AddressManager

    engine = _kimi(tmp_path, monkeypatch)
    shell = engine.shell
    assert type(shell._inner._impl) is KimiK3OffloadScheduler
    assert shell.has_state_tier
    assert [type(r) for r in shell._ranks] == [KimiK3OffloadConnector] * TP
    assert [type(r._state_tier) for r in shell._ranks] == [StateLeg] * TP
    # Chunks and images share the 0.75 GiB pool in the allocator's units.
    align = AddressManager.ALIGN_BYTES
    assert [t.free for t in shell._tiers] == [int(0.75 * 2**30) // align] * TP
    assert {t.chunk_slots for t in shell._tiers} == {-(-CHUNK_BYTES // align)}
    assert {leg.images.max_entries for leg in shell._states} == {STATE_ENTRIES}
    said = shell.offload_statistics()
    assert said["state"] == dict.fromkeys(STATE_COUNTS, 0) | {"held_images": 0}
    nothing = {"copies": 0, "chunks": 0, "seconds": 0.0, "waited": 0.0}
    assert said["copies"] == dict.fromkeys(
        ("load", "save", "state_load", "state_save"), nothing
    )
    engine.finish()


def test_a_state_store_is_indexed_on_every_rank_at_its_priced_end(
    tmp_path, monkeypatch
):
    engine = _kimi(tmp_path, monkeypatch)
    shell, rt = engine.shell, engine.rt
    op = StateStoreOperationId(0xBEEF, 0)
    assert shell.enqueue_state_stores([(op, (3, 4))])
    sent = rt.now
    assert shell.build_connector_meta().state_stores == [(op, (3, 4))]
    stored = sent + STATE_STORE_S
    seen = []
    while rt.now < stored + 3 * STEP:
        engine.step()
        reports = (*shell.take_state_reports(), shell.take_state_source_releases())
        if any(reports):
            seen.append((rt.now, *reports))
    # Run at the first step at or after its end, reported at the next one.
    at = pytest.approx(sent + _at_step(STATE_STORE_S) + STEP)
    assert seen == [(at, {op}, set(), {op})]
    assert all(leg.images.held(0xBEEF) for leg in shell._states)
    said = shell.offload_statistics()
    assert (said["state"]["stored"], said["state"]["held_images"]) == (TP, 1)
    assert said["copies"]["state_save"] == {
        "copies": 1,
        "chunks": 1,
        "seconds": STATE_STORE_S,
        "waited": 0.0,
    }
    # The same image again is a copy of none, reported a step later.
    again = StateStoreOperationId(0xBEEF, 1)
    shell.enqueue_state_stores([(again, (3, 4))])
    shell.build_connector_meta()
    engine.step()
    engine.step()
    assert shell.take_state_reports() == ({again}, set())
    assert shell.offload_statistics()["state"]["duplicates"] == TP
    engine.finish()


def test_a_touch_says_whether_every_rank_still_holds_the_image(tmp_path, monkeypatch):
    engine = _kimi(tmp_path, monkeypatch)
    shell = engine.shell
    for leg in shell._states:
        leg.images.put(1, 0.0)
        leg.images.put(2, 0.0)
    shell._tiers[1].remove(StateImages.key(2))  # rank 1 lost image 2
    assert shell.enqueue_state_touches([1, 2])
    shell.build_connector_meta()
    verdicts = {}
    for _ in range(3):
        engine.step()
        verdicts |= shell.take_state_touch_verdicts()
    # One rank's miss is the verdict: a load needs every rank's shard.
    assert verdicts == {1: True, 2: False}
    said = shell.offload_statistics()
    assert (said["state"]["touches"], said["state"]["touches_gone"]) == (2 * TP, 1)
    assert said["connector"]["state_touches_unrefreshed"] == 0
    engine.finish()


def _joint(engine, monkeypatch, h, req_id="j"):
    """Hand every rank, at once, ATOM's metadata for a joint load of
    `req_id`: the KV leg of four whole chunks every tier holds, and the state
    leg of the image under `h`. ATOM's scheduler half is left out of this
    one step; what the ranks report is recorded as the shell aggregates it."""
    from atom.kv_transfer.offload.metadata import (
        LMCacheOffloadMetadata,
        LMCacheReqMeta,
        LoadSpec,
    )

    shell = engine.shell
    tokens = list(range(1, 4 * CHUNK + 1))
    for tier in shell._tiers:
        tier.store(chunk_keys(tokens, CHUNK), 0.0)
    meta = LMCacheOffloadMetadata()
    kv = LoadOperationId(req_id, 0)
    meta.add_request(
        LMCacheReqMeta(
            req_id,
            tokens,
            list(range(len(tokens) // BLOCK)),
            load_spec=LoadSpec(0, len(tokens), can_load=True),
            load_operation=kv,
        )
    )
    meta.state_loads = [(req_id, h, 0)]
    monkeypatch.setattr(shell._inner, "build_connector_meta", lambda: meta)
    monkeypatch.setattr(shell._inner, "process_completions", lambda out: out)
    shell.build_connector_meta()
    return kv


def test_a_joint_load_is_reported_once_both_its_legs_have_landed(tmp_path, monkeypatch):
    engine = _kimi(tmp_path, monkeypatch)
    shell, rt = engine.shell, engine.rt
    for leg in shell._states:
        leg.images.put(7, 0.0)
    sent = rt.now
    kv = _joint(engine, monkeypatch, 7)
    kv_end = sent + LOAD_S[0] + 4 * LOAD_S[1]
    assert kv_end < sent + STATE_LOAD_S  # the state leg lands last
    seen, dispositions = [], set()
    while rt.now < sent + STATE_LOAD_S + 3 * STEP:
        rt.advance_to(rt.now + STEP)
        out = shell.process_completions(KVConnectorOutput())
        if out.finished_loading or out.failed_loading:
            seen.append((rt.now, out.finished_loading, out.failed_loading))
            dispositions = {
                (c.operation_id, c.succeeded)
                for c in out.connector_completions
                if c.channel == STATE_LOAD_DISPOSITION_CHANNEL
            }
    at = pytest.approx(sent + _at_step(STATE_LOAD_S) + STEP)
    assert seen == [(at, {kv}, set())]
    assert dispositions == {(kv, True)}
    said = shell.offload_statistics()
    assert said["state"]["loads"] == TP and said["state"]["load_misses"] == 0
    engine.finish()


def test_a_joint_load_whose_image_is_gone_fails_whole(tmp_path, monkeypatch):
    engine = _kimi(tmp_path, monkeypatch)
    shell, rt = engine.shell, engine.rt
    for leg in shell._states[1:]:  # rank 0 never held it
        leg.images.put(7, 0.0)
    sent = rt.now
    kv = _joint(engine, monkeypatch, 7)
    seen = []
    while rt.now < sent + STATE_LOAD_S + 3 * STEP:
        rt.advance_to(rt.now + STEP)
        out = shell.process_completions(KVConnectorOutput())
        if out.finished_loading or out.failed_loading:
            seen.append((rt.now, out.finished_loading, out.failed_loading))
    # Half a load would leave state claiming a prefix: the pair recomputes.
    at = pytest.approx(sent + _at_step(STATE_LOAD_S) + STEP)
    assert seen == [(at, set(), {kv})]
    assert shell.offload_statistics()["state"]["load_misses"] == 1
    engine.finish()


def test_an_entry_and_a_deployment_disagreeing_on_the_state_tier_are_refused(
    monkeypatch,
):
    monkeypatch.setenv("OFFLOAD_STATE_CPU_SIZE", STATE_GIB)
    for name, value in LMCACHE.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="'kimi_k3' layout keeps a state tier .*no"):
        tier_config(_entry(), _kimi_config())
    with pytest.raises(ValueError, match="'m3' layout keeps no state tier .*one"):
        tier_config(_kimi_entry(), _config())
    monkeypatch.setenv("OFFLOAD_STATE_CPU_SIZE", "0.125")  # half an image
    with pytest.raises(ValueError, match="less than one 268435456 B image"):
        tier_config(_kimi_entry(), _kimi_config())
    # Under a multi, the lmcache_offload sub-connector's config is read.
    monkeypatch.setenv("OFFLOAD_STATE_CPU_SIZE", STATE_GIB)
    multi = {
        "kv_connector": "multi",
        "connectors": [{"kv_connector": "mooncake", "kv_role": "kv_producer"}, OFFLOAD],
    }
    cfg, world = tier_config(_kimi_entry(), _kimi_config(multi))
    assert (cfg.chunk_size, world) == (CHUNK, TP)


def test_an_engine_planning_another_state_image_is_refused(tmp_path, monkeypatch):
    engine = _kimi(tmp_path, monkeypatch)

    def planning(image_bytes):
        spec = SimpleNamespace(image_bytes=image_bytes)
        coordinator = SimpleNamespace(store=SimpleNamespace(spec=spec))
        return SimpleNamespace(paged_state_checkpoints=coordinator)

    with pytest.raises(ValueError, match="fitted at state_bytes 268435456, and"):
        engine.shell.bind_block_manager(planning(IMAGE + 4096))
    with pytest.raises(ValueError, match="plans none"):
        engine.shell.bind_block_manager(SimpleNamespace(paged_state_checkpoints=None))
    engine.shell.bind_block_manager(planning(IMAGE))
    engine.finish()
