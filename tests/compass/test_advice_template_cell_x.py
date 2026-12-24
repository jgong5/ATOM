# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Cell X's xPyD template, expanded through `compass advice`, each side's
arguments read back by ATOM's own parser as cell X's 1P1D record ran them, and
each point's start pricing its KV on the record's link."""

import json
import shlex
from pathlib import Path

import pytest

from atom.model_engine.arg_utils import EngineArgs
from atom.utils.arg_parser import FlexibleArgumentParser
from compass.engines.atom.advice.check import ranks, serving
from compass.engines.atom.drive.measure_memory import FRONTEND
from compass.tools import cli

ROOT = Path(__file__).resolve().parents[2]
SPACE = ROOT / "scripts/compass/spaces/deepseek-v4.1-cell-x-mi355x-pit2.json"
X = "/share_nfs/xingjche/x8p16d"
#: The c = 307 record's Store entry, and the link its KV writes were fitted to.
ENTRY = f"{X}/fits/x1p1d_c307_r1/mooncake_store_entry.json"
LINK = f"{X}/fits/x1p1d_c307_r1/link.json"
#: Each shape: its instances a side and its ranks, TP times DP over them all.
SHAPES = {
    "4p4d": ({"prefill": 4, "decode": 4}, 24),
    "5p4d": ({"prefill": 5, "decode": 4}, 26),
    "4p3d": ({"prefill": 4, "decode": 3}, 20),
}
#: The environment both sides of the c = 307 record run under, as
#: `runs/x1p1d_c307_r1/real/{prefill,decode}.sh` give it.
SHARED_ENV = """
AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1 ATOM_FRONTEND_PREFIX_HASH=1
ATOM_DP_SESSION_AFFINITY=0 ATOM_USE_CUSTOM_ALL_GATHER=0 ATOM_DSPARK_DISABLE_COMPILE=1
ATOM_DISABLE_MMAP=true PYTHONUNBUFFERED=1 NCCL_DEBUG=WARN MC_LOG_LEVEL=INFO
ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 MC_NUM_QP_PER_EP=1 HSA_ENABLE_IPC_MODE_LEGACY=1
MOONCAKE_DISABLE_HIP_DMABUF=1 MC_GID_INDEX=1 MC_IB_TC=104 ATOM_MOONCAKE_MATCHED_RAILS=auto
NCCL_IB_DISABLE=0 NCCL_IB_GID_INDEX=1 NCCL_IB_TC=104 NCCL_SOCKET_IFNAME=eno0
GLOO_SOCKET_IFNAME=eno0 ATOM_ENABLE_METRICS_DEVICE_TIMER=1 MC_DISABLE_HIP=1
"""
#: Each side's ATOM arguments, the words after `--` in its script, and its
#: variables.
RECORD = {
    "prefill": (
        f"""
        --model {X}/models/dsv41 --trust-remote-code -tp 2 --enable-dp-attention
        --enable-expert-parallel --moe-backend standard --all2all-backend high-throughput
        --dp-load-balance share_cache --kv_cache_dtype fp8 --index-cache-dtype fp8
        --gpu-memory-utilization 0.85 --max-num-seqs 64 --max-num-batched-tokens 32768
        --attn-prefill-chunk-size 65536 --enable_prefix_caching --block-size 16
        --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL
        --cudagraph-capture-sizes '[1,2,4,8,16,24,32,40,48,64]' --method dspark
        --num-speculative-tokens 5 --tool-call-parser dsml_v41
        --dspark-config '{{"confidence_schedule":false}}'
        --spec-decode-acceptance-length 3.51 --disable-uvicorn-access-log
        --kv-transfer-config '{{"protocol": "rdma", "kv_role": "kv_producer", "kv_connector": "mooncake", "handshake_port": 31263}}'
        """,
        SHARED_ENV + """
        ATOM_KV_OFFLOAD=mooncake_store ATOM_KV_OFFLOAD_EXTRA_CONFIG='{"mooncake_store.master":"10.19.0.134:27151","mooncake_store.metadata":"http://10.19.0.134:27180/metadata","mooncake_store.protocol":"rdma","mooncake_store.local_hostname":"10.19.0.134","mooncake_store.rdma_devices":"rdma4,rdma5","mooncake_store.owner_rdma_devices":"rdma6","mooncake_store.load_pool_mib":1024,"mooncake_store.save_pool_mib":1024}'
        OFFLOAD_MIN_LOAD_TOKENS=512 OFFLOAD_LOAD_WORKERS=4 OFFLOAD_COPY_WORKERS=4
        MC_TCP_BIND_ADDRESS=10.19.0.134 MC_MAX_MR_SIZE=1073741824 ATOM_HOST_IP=10.19.0.134
        OFFLOAD_PROFILE=1
        """,
    ),
    "decode": (
        f"""
        --model {X}/models/dsv41 --trust-remote-code -tp 4 --enable-dp-attention
        --moe-backend standard --all2all-backend high-throughput
        --dp-load-balance least_requests --kv_cache_dtype fp8 --index-cache-dtype fp8
        --gpu-memory-utilization 0.75 --max-num-seqs 128 --max-num-batched-tokens 1024
        --attn-prefill-chunk-size 16384 --enable_prefix_caching --block-size 16
        --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL
        --cudagraph-capture-sizes '[1,2,4,8,16,24,32,48,64,96,128]' --method dspark
        --num-speculative-tokens 5 --tool-call-parser dsml_v41
        --dspark-config '{{"confidence_schedule":false}}'
        --spec-decode-acceptance-length 3.51 --disable-uvicorn-access-log
        --kv-transfer-config '{{"protocol": "rdma", "kv_role": "kv_consumer", "kv_connector": "mooncake", "handshake_port": 31265}}'
        """,
        SHARED_ENV,
    ),
}


@pytest.fixture(scope="module")
def expansion(tmp_path_factory):
    out = tmp_path_factory.mktemp("advice")
    cli.main(["advice", str(SPACE), str(out)])
    return json.loads((out / "candidates.json").read_text())


def parsed(args: list[str]) -> dict:
    """`args` as ATOM's server parser reads them, refusing any it does not."""
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    for flag, kind in FRONTEND.items():
        parser.add_argument(flag, **kind)
    return vars(parser.parse_args(args))


def test_the_template_expands_into_its_three_shapes_at_512_clients(expansion):
    candidates = expansion["candidates"]
    assert [c["name"] for c in candidates] == list(SHAPES)
    assert [c["deployment"] for c in candidates] == list(SHAPES)
    assert [(p["candidate"], p["concurrency"]) for p in expansion["points"]] == [
        (shape, 512) for shape in SHAPES
    ]
    assert [(p["counts"], ranks(p)) for p in expansion["points"]] == list(
        SHAPES.values()
    )
    assert {c["mooncake_store"] for c in candidates} == {ENTRY}
    assert expansion["calibration_config"] is None


def test_atom_reads_each_side_as_the_c307_record_ran_it(expansion):
    departures = {c["name"]: c["departures"] for c in expansion["candidates"]}
    for point in expansion["points"]:
        left_out = set()
        for side, instance in point["instances"].items():
            words, variables = RECORD[side]
            ran = parsed(shlex.split(words))
            given = parsed(instance["args"])
            env = dict(v.split("=", 1) for v in shlex.split(variables))

            # Every argument is read as the record's, but the departing one.
            assert {n for n in ran if given[n] != ran[n]} == {"kv_transfer_config"}
            assert instance["env"].items() <= env.items()
            left_out |= env.keys() - instance["env"].keys()

        # Each argument or variable of the record left out, and no other, departs.
        expected = {"--kv-transfer-config", *left_out}
        assert departures[point["candidate"]].keys() == expected


def test_each_point_starts_with_its_kv_on_the_record_s_link(expansion, tmp_path):
    laws = {"law": {s: {"run": [f"{s}-steps", f"{s}-host"]} for s in RECORD}}
    named = {c["name"]: c for c in expansion["candidates"]}
    for point in expansion["points"]:
        candidate = named[point["candidate"]]
        command, _ = serving(
            expansion["machine"], candidate, point, laws, "/store", tmp_path
        )
        words = [str(w) for w in command]
        flags = words[: words.index("--prefill")]

        # Mooncake moves the KV over the NICs, priced on the record's own link.
        assert "--kv-over-network" in flags
        assert flags[flags.index("--network") + 1] == LINK
        assert flags[flags.index("--mooncake-store") + 1] == ENTRY
        sides = [words.count(f"--{side}") for side in RECORD]
        assert sides == list(point["counts"].values())
