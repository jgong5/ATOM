# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The memory readings' key of an SGLang server, a rank's readings off the run
file's entry at that key, and the free device memory SGLang reads before and
after its model load, off the rank's device readings. It imports no SGLang
module."""

import json

import msgspec

from compass.cost.artifacts import Key, Kind, keyed_platform, machine_platform
from compass.cost.artifacts.naming import RankCoords, Topology, member_name
from compass.cost.memory.carried import match
from compass.cost.memory.readings import DeviceReadings, MemoryReadings
from compass.cost.records import _file_digest
from compass.cost.spec.machine import MachineSpec

#: The run file's carried memory readings, as ATOM's run reads them.
READINGS = "memory_readings"
#: SGLang's arguments the key leaves out: another value reads the same free
#: memory. Any other argument off its default is in the key, by its name.
IDLE = frozenset(
    {
        # The key's other fields state them: config.json's digest and the widths.
        "model_path",
        "tp_size",
        "dp_size",
        # SGLang's arithmetic over the readings takes them.
        "mem_fraction_static",
        "max_total_tokens",
        "max_running_requests",
        # The scheduler's limits, on a pool already sized.
        "chunked_prefill_size",
        "max_prefill_tokens",
        # The rotary table's rows, which the model's own buffers count.
        "context_length",
        # The text and HTTP side, which holds no device memory.
        "tokenizer_path",
        "enable_tokenizer_batch_encode",
        "disable_tokenizer_batch_decode",
        "host",
        "port",
        "api_key",  # a secret, which an entry must not hold
        "admin_api_key",
        # After the pool is sized, or in the DP controller.
        "skip_server_warmup",
        "load_balance_method",
        # A server of a pair opens its KV transfer after the pool is sized.
        "disaggregation_mode",
        "disaggregation_bootstrap_port",
    }
)


def key(server_args, platform: dict) -> Key:
    """The key of the memory readings of `server_args`, SGLang's resolved
    arguments, on `platform`. The settings are the operator's, off SGLang's
    defaults: what SGLang resolves follows them, the model and the platform."""
    engine = {"engine": "sglang"}
    for field in msgspec.structs.fields(type(server_args)):
        default = field.default
        if field.default_factory is not msgspec.NODEFAULT:
            default = field.default_factory()
        given = server_args._raw_input[field.name]
        if field.name not in IDLE and given != default:
            engine[field.name] = given
    return Key.of(
        Kind.MEMORY_READINGS,
        model=_file_digest(server_args.model_path, "config.json"),
        **Topology(dp=server_args.dp_size, tp=server_args.tp_size).widths,
        enable_expert_parallel=False,
        enable_dp_attention=False,
        decode_context_parallel_size=1,
        engine_config=json.dumps(engine, sort_keys=True, default=str),
        **keyed_platform(Kind.MEMORY_READINGS, platform),
    )


def member(server_args, dp_rank: int, tp_rank: int) -> str:
    """The name of that rank's member of an entry."""
    widths = Topology(dp=server_args.dp_size, tp=server_args.tp_size)
    return member_name("readings", RankCoords(widths, dp=dp_rank, tp=tp_rank), "json")


def rank_readings(
    run: dict, server_args, *, dp_rank: int, tp_rank: int
) -> MemoryReadings:
    """The rank's member of the entry of the run file `run` at `server_args`'s
    key; refused, naming the fields that differ, where no entry is."""
    entry = match(
        run.get(READINGS) or [],
        key(server_args, machine_platform(MachineSpec.from_mapping(run["machine"]))),
        "the SGLang runner sizes its KV pool from readings measured on this deployment",
        "measure them with python -m compass.engines.sglang.measure at this "
        "deployment, and carry them in the run file's memory_readings",
    )
    name = member(server_args, dp_rank, tp_rank)
    return MemoryReadings.from_member(entry["members"].get(name), f"{READINGS} {name}")


def free_bytes(readings: DeviceReadings) -> tuple[int, int]:
    """The free bytes before the load, the readings' total less ``non_torch``,
    and after it, less what the device holds once loaded too."""
    before = readings.total.total - readings.non_torch.total
    return before, before - readings.loaded
