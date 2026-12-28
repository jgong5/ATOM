# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's `lmcache_offload` connector under a pipeline: ROCm/ATOM CI's GLM-5.2
CPP4 and CPP8 cells offload each stage's KV to a CPU tier of its own.

The engine tests build the head stage's shell over ATOM's MiniMax-M3 scheduler
half, as `test_lmcache_offload` builds a PP1 one, at PP4 x TP2: it keeps every
stage's rank, each tier at its stage's share of the pool and its own chunk
bytes, each rank's copies at its own laws, and a save reported once every rank
ran it; a prefix a stage's tier evicted hits nothing, and a later stage's shell
keeps no rank. The cells' decode side offloads nothing, and takes the run
file's entry. The fit test fits a PP4 log's per-rank fields."""

import json
import math

import pytest
from conftest import atom_config_double
from test_dp_slice import DP_MACHINE
from test_lmcache_offload import (
    BLOCK,
    CHUNK,
    KIMI,
    LMCACHE,
    M3,
    OFFLOAD,
    STATE_GIB,
    STEP,
    TP,
    Engine,
    _at_step,
    _entry,
    _kimi_entry,
    _KimiLinear,
    _seq,
)
from transformers import PretrainedConfig

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.offload.hybrid.m3.connector import M3OffloadScheduler
from atom.utils.distributed import utils as dist_utils
from compass.core import runtime as clock
from compass.core.clock import ClockAuthority
from compass.core.clock_transport import connect, serve
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv.lmcache_offload import ENTRY, check_entry, tier_config
from compass.pricing.step.step_linear_fit import fit_offload

PP = 4
WORLD = PP * TP
#: Each stage's layers (``VLLM_PP_LAYER_PARTITION``): ATOM gives stage s
#: ``0.75 GiB x 4 x LAYERS[s] / 7`` of the pool, which holds ``floor(48 x
#: LAYERS[s] / 7)`` chunks of 64 MiB and ``floor(96 x LAYERS[s] / 7)`` of 32.
LAYERS = (3, 2, 1, 1)
MIB = 2**20
#: Two stages' chunks at 64 MiB, two at 32 MiB, in rank order.
CHUNKS = [64 * MIB] * 4 + [32 * MIB] * 4
#: Each stage's save law, slower down the pipeline.
STORE = [[2.0**-8, 2.0**-9]] * 2 + [[2.0**-7, 2.0**-8]] * 2
STORE += [[2.0**-6, 2.0**-7]] * 2 + [[2.0**-5, 2.0**-6]] * 2


def _pp_entry(**fields):
    return _entry(**({"tensor_parallel_size": WORLD, "chunk_bytes": CHUNKS} | fields))


def _pp_config(hf_config=None, **overrides):
    return atom_config_double(
        kv_transfer_config=OFFLOAD,
        hf_config=hf_config
        or PretrainedConfig.from_dict(M3 | {"num_hidden_layers": sum(LAYERS)}),
        tensor_parallel_size=TP,
        pipeline_parallel_size=PP,
        kv_cache_block_size=BLOCK,
        kv_cache_dtype="fp8",
        **overrides,
    )


class Stage(Engine):
    """`Engine` as stage `stage` of a PP4 x TP2 deployment builds its
    connector: the run file states the width, the stage is the engine LP
    ``engine-pp<stage>``, and every other LP idles."""

    def __init__(self, tmp_path, monkeypatch, entry, stage=0) -> None:
        for name, value in LMCACHE.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", ",".join(map(str, LAYERS)))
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
            "machine": DP_MACHINE,  # with the PP carriers a stage's channels read
            "out_dir": str(tmp_path),
            "pipeline_parallel_size": PP,
            ENTRY: entry,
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
            if lp.name != f"engine-pp{stage}"
        ]
        for conn in self.idle:
            conn.send(("NER", math.inf, [], math.inf))
        self.config = _pp_config()
        self.config.parallel_config.pipeline_parallel_rank = stage
        self.config.offload_min_load_tokens = (
            KVConnectorFactory.resolve_min_load_tokens(self.config)
        )
        with compass_run.engine(self.config):
            self.shell = KVConnectorFactory.create_connector(self.config, "scheduler")
        self.rt = clock.installed()
        self.reported = []


@pytest.mark.parametrize(
    "chunks, slots",
    [
        (64 * MIB, [20, 20, 13, 13, 6, 6, 6, 6]),  # one chunk: each stage's pool
        (CHUNKS, [20, 20, 13, 13, 13, 13, 13, 13]),  # and each rank's chunk
    ],
)
def test_the_head_keeps_every_stage_s_ranks_each_at_its_pool_and_chunk(
    tmp_path, monkeypatch, chunks, slots
):
    engine = Stage(tmp_path, monkeypatch, _pp_entry(chunk_bytes=chunks))
    shell = engine.shell
    # LMCache's default lookup scope: every stage's workers.
    assert list(shell._inner._impl._lookup_client.ranks) == list(range(WORLD))
    assert [t.free for t in shell._tiers] == slots
    engine.finish()


def _save(engine, name, tokens):
    """Save `tokens` as request `name`'s prefill that ran, and step until the
    save is reported, every rank having run it."""
    seq = _seq(name, tokens)
    engine.shell.update_state_after_alloc(seq)
    seq.num_cached_tokens = len(tokens)
    [save] = engine.shell.build_connector_meta().requests
    assert save.save_spec.skip_leading_tokens == 0
    while not any(name in done for _, done in engine.reported):
        engine.step()


def test_each_rank_saves_at_its_own_law_and_the_save_ends_with_the_last(
    tmp_path, monkeypatch
):
    engine = Stage(tmp_path, monkeypatch, _pp_entry(store_s=STORE))
    _save(engine, "a", range(1, 4 * CHUNK + 1))
    ends = [fixed + 4 * per_chunk for fixed, per_chunk in STORE]
    # Reported the step after the one that ran the last rank's copy.
    assert engine.reported == [(pytest.approx(_at_step(max(ends)) + STEP), ["a"])]
    said = engine.shell.offload_statistics()["ranks"]
    seconds = [said[str(k)]["copies"]["save"]["seconds"] for k in range(WORLD)]
    assert seconds == pytest.approx(ends)
    assert {said[str(k)]["tier"]["held_chunks"] for k in range(WORLD)} == {4}
    engine.finish()


def test_a_prefix_one_stage_s_tier_evicted_hits_nothing(tmp_path, monkeypatch):
    """Two six-chunk prefixes into tiers of 20, 13 and 6 slots: the last two
    stages' evict the first for the second, so a lookup of the first takes
    the minimum over the ranks, none."""
    engine = Stage(tmp_path, monkeypatch, _pp_entry(chunk_bytes=64 * MIB))
    shell, prefix = engine.shell, list(range(1, 6 * CHUNK + 1))
    _save(engine, "a", prefix)
    _save(engine, "c", range(1000, 1000 + 6 * CHUNK))

    b = _seq("b", prefix + list(range(100, 100 + CHUNK)))
    assert shell.get_num_new_matched_tokens(b) == (0, False)
    said = shell.offload_statistics()
    counts = [
        tuple(said["ranks"][str(k)]["tier"][f] for f in ("evicted", "hit_chunks"))
        for k in range(WORLD)
    ]
    assert counts == [(0, 6)] * 4 + [(6, 0)] * 4
    assert said["tier"]["evicted"] == 24  # the ranks' counts summed
    engine.finish()


def test_a_later_stage_s_shell_keeps_no_rank_and_states_nothing(tmp_path, monkeypatch):
    engine = Stage(tmp_path, monkeypatch, _pp_entry(), stage=1)
    shell = engine.shell
    assert type(shell._inner._impl) is M3OffloadScheduler
    assert (shell._tiers, shell._ranks) == ([], [])
    assert shell.offload_statistics() == {}
    assert not shell.has_pending_work()
    engine.finish()


def test_a_pipeline_holds_an_entry_of_its_world_alone(monkeypatch):
    """What `compass run --check` holds an entry to (`refuse_offload_tier`,
    `tier_config`): a PP4 x TP2 deployment takes an entry of eight ranks,
    refuses one fitted on one stage, and refuses Kimi-K3's state tier."""
    for name, value in LMCACHE.items():
        monkeypatch.setenv(name, value)
    config = _pp_config()
    compass_run.refuse_offload_tier(config, {ENTRY: _pp_entry()})
    cfg, world = tier_config(_pp_entry(), config)
    assert (cfg.chunk_size, world) == (CHUNK, WORLD)
    with pytest.raises(ValueError, match=f"tensor_parallel_size {TP}, and this "):
        tier_config(_entry(), config)
    monkeypatch.setenv("OFFLOAD_STATE_CPU_SIZE", STATE_GIB)
    kimi = _pp_config(_KimiLinear(**KIMI))
    with pytest.raises(ValueError, match="'kimi_k3' layout is simulated at pipeline"):
        tier_config(_kimi_entry(tensor_parallel_size=WORLD), kimi)


def test_a_decode_side_that_offloads_nothing_takes_the_run_file_s_entry():
    """A prefill-decode run's file serves both sides, and the cells offload
    on their prefill side alone; a prefill side that offloads nothing still
    refuses it."""
    run = {ENTRY: _pp_entry()}

    def side(role):
        kv = {"kv_connector": "compass", "kv_role": role}
        return atom_config_double(kv_transfer_config=kv)

    compass_run.refuse_offload_tier(side("kv_consumer"), run)
    with pytest.raises(ValueError, match="offloads no KV through lmcache_offload"):
        compass_run.refuse_offload_tier(side("kv_producer"), run)


@pytest.mark.parametrize(
    "field, value",
    [
        ("chunk_bytes", CHUNKS[1:]),  # not one a rank
        ("chunk_bytes", [*CHUNKS[1:], 0]),
        pytest.param("chunk_bytes", [*CHUNKS[1:], 10**400], id="past-a-float"),
        ("store_s", STORE[1:]),
        ("lookup_s", STORE),  # the scheduler's lookup, not a rank's
    ],
)
def test_an_entry_s_per_rank_field_is_one_valid_value_a_rank(field, value):
    with pytest.raises(ValueError, match=f"{ENTRY}.{field} is"):
        check_entry(_pp_entry(**{field: value}))


def _pp4_log(ranks, sizes):
    """A PP4 x TP1 prefill's log at OFFLOAD_PROFILE: each rank of `ranks`
    starts at its chunk bytes of `sizes` and copies 1 to 8 chunks, rank r's
    save in ``(1 + r) + (2 + r) x chunks`` ms and its load in ``0.5 + (1.5 +
    r) x chunks``; the head's scheduler looks up as in `test_lmcache_offload`."""
    lines = [
        f"[atom] LMCache offload worker rank={r}: bytes_per_block=1 chunk=256 "
        f"gpu_staging_chunk_bytes={sizes[r]} gpu_staging_buffer_chunks=4"
        for r in ranks
    ]
    for r in ranks:
        for n in range(1, 9):
            lines.append(
                f"[OFFLOAD-SAVE-PROF] rank={r} req=q toks={256 * n} skip=0 "
                f"chunks={n} groups=1 total_ms={(1.0 + r) + (2.0 + r) * n:.2f}"
            )
            lines.append(
                f"[OFFLOAD-LOAD-PROF] rank={r} req=q hbm=0 lmc={256 * n} "
                f"retrieved=1 status=ok chunks={n} groups=1 "
                f"total_ms={0.5 + (1.5 + r) * n:.2f}"
            )
    counts = {"lookup_n": 0, "lookup_prompt_tokens": 0, "lookup_us": 0}
    for n in range(1, 7):
        counts = {
            "lookup_n": counts["lookup_n"] + n,
            "lookup_prompt_tokens": counts["lookup_prompt_tokens"] + 256 * n * n,
            "lookup_us": counts["lookup_us"] + 300 * n + 4 * n * n,
        }
        lines.append(f"[atom] [OFFLOAD-PERF] {json.dumps(counts)} | {{}}")
    return "\n".join(lines) + "\n"


def test_a_pp4_log_gives_each_rank_its_chunk_bytes_and_copy_laws(tmp_path):
    sizes = [20 * MIB, 20 * MIB, 20 * MIB, 19 * MIB]  # GLM's 20, 20, 20, 18 + MTP
    log = tmp_path / "server.log"
    log.write_text(_pp4_log(range(4), sizes))

    entry, report = fit_offload([log])

    check_entry(entry)
    assert (entry["chunk_size"], entry["tensor_parallel_size"]) == (256, 4)
    assert entry["chunk_bytes"] == sizes
    for r in range(4):
        assert entry["store_s"][r] == pytest.approx([(1 + r) * 1e-3, (2 + r) * 1e-3])
        assert entry["load_s"][r] == pytest.approx([0.5e-3, (1.5 + r) * 1e-3])
    assert len(report["store_s"]["ranks"]) == len(report["load_s"]["ranks"]) == 4
    assert entry["lookup_s"] == pytest.approx([300e-6, 4e-6], rel=1e-6)
    # Ranks that differ fit an entry only as every rank from 0.
    log.write_text(_pp4_log((0, 1, 3), sizes))
    with pytest.raises(ValueError, match="on ranks 0 to N-1 where they differ"):
        fit_offload([log])
