# SPDX-License-Identifier: MIT
"""The budget spaces of `scripts/compass/spaces`, DeepSeek-V4.1-Flash's and
MiniMax-M3.1-Flash's: each holds its recipe once, so its other budgets are
the file with ``budget`` changed; at each, every layout its grid ran at that
GPU count is generated with the speculative words, its words those the grid
ran it with, as ATOM's parser reads them.

The grid's words are written here from the scripts the grids sourced,
`/share_nfs/xingjche/dsv41roof/envR.sh` with the `c512opt/envL.sh` it
sources, and `/share_nfs/xingjche/roof4/bin/env_m31.sh`: each side's ATOM
arguments after ``--model`` and the variables its instance ran under, less
Compass's own and the harness's.
"""

import json
from pathlib import Path

import pytest
from test_client_sh import TREE

from atom.model_engine.arg_utils import EngineArgs
from atom.utils.arg_parser import FlexibleArgumentParser
from compass.tools.advice import space

SPACES = Path(TREE) / "scripts" / "compass" / "spaces"


def _words(text: str) -> list[str]:
    """A shell line's words, as the grid's scripts split them."""
    return text.split()


#: Each budget A1 lists at: GPUs and nodes.
BUDGETS = ((8, 1), (10, 2), (12, 2), (16, 2), (24, 3))

DSV41 = "/share_nfs/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-chat"
P_CG = "[1,2,4,8,16,24,32,48,64,96,128]"
D_CG = (
    "[" + ",".join(map(str, range(1, 65))) + ",68,72,76,80,84,85,88,92,96,100,104,108,"
    "112,116,120,124,128]"
)
T_CG = "[1,2,4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,44,48,64]"
DSPARK = '{"confidence_schedule":false}'
#: envL.sh's args: common, extra, and each role's tail.
COMMON = _words(
    "--trust-remote-code --kv_cache_dtype fp8 --block-size 16 --gpu-memory-utilization "
    "0.9 --max-num-batched-tokens 16384 --method dspark --num-speculative-tokens 5 "
    "--state-checkpoint-interval-tokens 8192 --spec-decode-acceptance-length 3.51 "
    "-tp {tp} --max-num-seqs 128"
)
EXTRA = _words(
    "--cudagraph-mode FULL --level 3 --disable-uvicorn-access-log --index-cache-dtype "
    "fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 --dspark-config "
    f"{DSPARK} --enable-dp-attention --enable-expert-parallel --moe-backend mega "
    "--all2all-backend high-throughput"
)
EPLB = '{{"load_window_size":128,"rebalance_interval":4096,"num_redundant_experts":{}}}'


def _common(tp: int) -> list[str]:
    return [word.format(tp=tp) for word in COMMON]


def _p(tp: int) -> list[str]:
    tail = "--dp-load-balance share_cache --long-prefill-token-threshold 8192 --enable-eplb"
    eplb = EPLB.format(64 if tp == 4 else 32)
    return (
        _common(tp)
        + ["--cudagraph-capture-sizes", P_CG]
        + EXTRA
        + _words(tail)
        + [
            "--eplb-config",
            eplb,
        ]
    )


def _d(tp: int) -> list[str]:
    tail = _words("--dp-load-balance least_requests --api-server-count 1")
    return (
        _common(tp)
        + ["--max-num-batched-tokens", "1024", "--cudagraph-capture-sizes", D_CG]
        + EXTRA
        + tail
    )


#: envR.sh's argsR T 8.
D_TP8 = _words(
    "--trust-remote-code --kv_cache_dtype fp8 --block-size 16 --gpu-memory-utilization "
    "0.65 --max-num-batched-tokens 1024 --method dspark --num-speculative-tokens 5 "
    "--state-checkpoint-interval-tokens 8192 --spec-decode-acceptance-length 3.51 -tp 8 "
    f"--max-num-seqs 64 --cudagraph-capture-sizes {T_CG} --cudagraph-mode FULL --level 3 "
    "--disable-uvicorn-access-log --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 "
    f"--tool-call-parser dsml_v41 --dspark-config {DSPARK} --moe-backend standard "
    "--all2all-backend none --api-server-count 1"
)
#: envL.sh's COMMON, the keyed-prefill.env both sides export, P_ONLY and the
#: P DEP4 record's Store variables, D_ONLY and envR.sh's D_ONLY_T.
V41_ENV = (
    "AITER_LOG_LEVEL=WARNING MC_GID_INDEX=1 MC_DISABLE_HIP=1 MOONCAKE_DISABLE_HIP_DMABUF=1 "
    "ATOM_MOONCAKE_MATCHED_RAILS=auto HSA_ENABLE_IPC_MODE_LEGACY=1 NCCL_IB_DISABLE=0 "
    "ATOM_DISABLE_MMAP=true ATOM_MONO_ENABLE=1 ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 "
    "ATOM_DSPARK_DISABLE_COMPILE=1 ATOM_USE_CUSTOM_ALL_GATHER=0 ATOM_FRONTEND_PREFIX_HASH=1 "
    "ATOM_DP_SESSION_AFFINITY=0 MORI_SHMEM_HEAP_SIZE=17179869184 PYTHONUNBUFFERED=1 "
    "NCCL_DEBUG=WARN ATOM_PROMPT_IDS_B64=1 ATOM_ENABLE_PREFILL_DELAYER=0 "
    "MC_TRANSFER_TIMEOUT=300 MC_RDMA_NOTIFY_ENABLED=0 ATOM_ENABLE_METRICS_DEVICE_TIMER=1"
)
P_ONLY = (
    "OFFLOAD_LOAD_WORKERS=1 ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 ATOM_PD_EARLY_HANDOFF=0 "
    "ATOM_DP_IDLE_WHEN_BLOCKED=1 MC_NUM_QP_PER_EP=1 MC_MAX_MR_SIZE=1073741824 "
    "ATOM_EPLB_MAX_REBALANCES=1 ATOM_MEGA_MOE_QUANT=a4w4 AITER_MEGA_EP2_REDUNDANT=1"
)
STORE_P4 = {
    "ATOM_KV_OFFLOAD": "mooncake_store",
    "ATOM_KV_OFFLOAD_EXTRA_CONFIG": (
        '{"mooncake_store.local_hostname":"10.19.0.152","mooncake_store.protocol":"rdma",'
        '"mooncake_store.master":"10.19.0.152:20151","mooncake_store.metadata":'
        '"http://10.19.0.152:20180/metadata","mooncake_store.owner_rdma_devices":"rdma7"}'
    ),
}


def _env(*words: str) -> dict:
    return dict(w.split("=", 1) for one in words for w in one.split())


#: DeepSeek-V4.1-Flash's grid layouts: each side's name, its words, its GPUs.
V41 = {
    ("prefill", "DEP2"): (
        _p(2),
        _env(V41_ENV, P_ONLY, "AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1") | STORE_P4,
        2,
    ),
    ("prefill", "DEP4"): (
        _p(4),
        _env(V41_ENV, P_ONLY, "AITER_MEGA_EP4_A4W4_T8985=1") | STORE_P4,
        4,
    ),
    ("decode", "DEP4"): (
        _d(4),
        _env(
            V41_ENV,
            "ATOM_MEGA_MOE_QUANT=a4w4 ATOM_MEGA_CAPTURE_LARGE=1 MC_NUM_QP_PER_EP=1",
        ),
        4,
    ),
    ("decode", "DEP8"): (
        _d(8),
        _env(
            V41_ENV,
            "ATOM_MEGA_MOE_QUANT=a4w4 ATOM_MEGA_CAPTURE_LARGE=1 MC_NUM_QP_PER_EP=1",
        ),
        8,
    ),
    ("decode", "TP8"): (
        D_TP8,
        _env(
            V41_ENV,
            "ATOM_DISABLE_MORI_EP=1 ATOM_MONO_POLL_SLEEP_UNITS=16 MC_NUM_QP_PER_EP=1",
        ),
        8,
    ),
}

M31 = "/share_nfs/models/amd/MiniMax-M3.1-Flash-Quark-MXFP4"
M31_COMMON = _words(
    f"--trust-remote-code --kv-cache-dtype nvfp4 --index-cache-dtype nvfp4 --block-size 128 "
    f"--max-model-len 1048576 --gpu-memory-utilization 0.9 --method dspark --draft-model "
    f"{M31}/dspark --num-speculative-tokens 7 --spec-decode-acceptance-length 4.04 "
    "--timeout-keep-alive 900"
)
#: env_m31.sh's exports, ATOM's and deploy.sh's; the decode unsets D_UNSET's.
M31_ENV = _env(
    "AITER_LOG_LEVEL=WARNING PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 MC_NUM_QP_PER_EP=1 "
    "MC_DISABLE_HIP=1 ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4=0 NCCL_IB_DISABLE=1 "
    "RCCL_IB_DISABLE=1 NCCL_NET_PLUGIN=none GLOO_SOCKET_IFNAME=lo MORI_SOCKET_IFNAME=lo "
    "NCCL_SOCKET_IFNAME=lo"
) | {
    "PREFILL_KV_EXTRA": (
        '{"handshake_port":6301,"protocol":"rdma","enable_chunked_transfer":true,'
        '"chunked_admission_timeout_s":1500}'
    ),
    "DECODE_KV_EXTRA": (
        '{"handshake_port":6301,"protocol":"rdma","ib_device":"rdma4,rdma5,rdma6,rdma7",'
        '"pd_admission":{"enabled":true,"max_pending_kv_fraction":0.15,'
        '"num_reserved_decode_tokens":512}}'
    ),
}
M31_P_ENV = (
    M31_ENV
    | _env(
        "VLLM_PP_LAYER_PARTITION=16,16,16,12 ATOM_KV_OFFLOAD=mooncake_store "
        "OFFLOAD_LOAD_WORKERS=1 OFFLOAD_MIN_LOAD_TOKENS=0 OFFLOAD_PROFILE=1 "
        "MC_MAX_MR_SIZE=1073741824"
    )
    | {
        "ATOM_KV_OFFLOAD_EXTRA_CONFIG": (
            '{"mooncake_store.master":"10.19.0.127:26051","mooncake_store.metadata":'
            '"http://10.19.0.127:26080/metadata","mooncake_store.owner_rdma_devices":'
            '"rdma4,rdma5,rdma6,rdma7","mooncake_store.local_hostname":"10.19.0.127",'
            '"mooncake_store.protocol":"rdma"}'
        )
    }
)
D_T = M31_COMMON + _words(
    "--tensor-parallel-size 4 --max-num-seqs 256 --max-num-batched-tokens 16384 "
    "--cudagraph-capture-sizes [1,2,4,8,16,32,64,128,256]"
)
#: MiniMax-M3.1-Flash's grid layouts: P_ARGS, D_T_ARGS with and without
#: indexer CP, D_E_ARGS.
V31 = {
    ("prefill", "TP1.PP4"): (
        M31_COMMON
        + _words(
            "--tensor-parallel-size 1 --pipeline-parallel-size 4 --enforce-eager "
            "--max-num-seqs 128 --max-num-batched-tokens 8192"
        ),
        M31_P_ENV,
        4,
    ),
    ("decode", "TP4"): (D_T, M31_ENV, 4),
    ("decode", "TP4.ICP"): (D_T, M31_ENV | {"ATOM_M3_INDEXER_CP": "1"}, 4),
    ("decode", "DEP4"): (
        M31_COMMON
        + _words(
            "--tensor-parallel-size 4 --enable-dp-attention --enable-expert-parallel "
            "--dp-load-balance least_requests --max-num-seqs 64 --max-num-batched-tokens "
            "4096 --cudagraph-capture-sizes [1,2,4,8,16,32,64]"
        ),
        M31_ENV | {"MORI_SHMEM_HEAP_SIZE": "8G"},
        4,
    ),
}
CASES = {
    "deepseek-v4.1-flash-budget-mi355x-pit2.json": (DSV41, V41),
    "minimax-m31-budget-mi355x-pit2.json": (M31, V31),
}


def _read(words: list[str]) -> tuple:
    """ATOM's arguments `words` as its parser reads them, with the flags it
    leaves to the server, each by its flag's identity."""
    parser = FlexibleArgumentParser(add_help=False)
    EngineArgs.add_cli_args(parser)
    known, rest = parser.parse_known_args(words)
    left, k = {}, 0
    while k < len(rest):
        flag = rest[k][2:].replace("_", "-")
        given = k + 1 < len(rest) and not rest[k + 1].startswith("--")
        left[flag] = rest[k + 1] if given else True
        k += 2 if given else 1
    return vars(known), left


def _at(path: Path, tmp_path, gpus: int, nodes: int) -> dict:
    """The expansion of the space at `path` with its budget `gpus` on `nodes`."""
    given = json.loads(path.read_text()) | {"budget": {"gpus": gpus, "nodes": nodes}}
    at = tmp_path / f"{gpus}-{path.name}"
    at.write_text(json.dumps(given))
    return space.expand(at)


@pytest.mark.parametrize("gpus, nodes", BUDGETS)
@pytest.mark.parametrize("name", CASES)
def test_every_grid_layout_at_each_budget_is_generated_with_the_grid_s_words(
    tmp_path, name, gpus, nodes
):
    model, grid = CASES[name]

    expansion = _at(SPACES / name, tmp_path, gpus, nodes)

    most = min(8, gpus - 1)
    assert expansion["speculative"] is True
    for (side, layout), (words, env, wide) in grid.items():
        named = {(o["name"], o["mtp"]): o for o in expansion["layouts"][side]}
        if wide > most:
            assert (layout, True) not in named
            continue
        one = named[(layout, True)]
        assert one["gpus"] == wide
        instance = one["instance"]
        assert instance["args"][:2] == ["--model", model]
        assert _read(instance["args"][2:]) == _read(words), (side, layout)
        assert instance["env"] == env, (side, layout)


@pytest.mark.parametrize("name", CASES)
def test_each_budget_space_is_its_recipe_at_12_gpus_on_2_nodes_on_the_roofline(name):
    expansion = space.expand(SPACES / name)

    assert expansion["budget"] == {"gpus": 12, "nodes": 2, "count_per_node": 8}
    assert expansion["backend"] == "step_roofline"
    assert expansion["slo"] == {"max_ttft_p90_s": 5}
    assert expansion["candidates"] == [] and expansion["points"] == []
    assert expansion["workload"]["select"] == "agentx"
    concurrency = expansion["workload"]["concurrency"]
    assert concurrency == (
        [1, 16, 64, 128, 256, 512, 1024] if "deepseek" in name else [1, 16, 64, 128]
    )


#: A2's reference spaces, MiniMax-M3.1-Flash's: each one's budget, GPUs and
#: nodes, and each grid deployment it lists at that GPU count
#: (`/share_nfs/xingjche/roof4/summary`), its prefill and decode layouts and
#: its counts.
REFERENCES = {
    "minimax-m31-reference-8gpu-mi355x-pit2.json": (
        (8, 1),
        {
            "TP1.PP4_TP4.ICP_mtp_1p1d": ("TP1.PP4", "TP4.ICP", "1p1d"),
            "TP1.PP4_DEP4_mtp_1p1d": ("TP1.PP4", "DEP4", "1p1d"),
        },
    ),
    "minimax-m31-reference-12gpu-mi355x-pit2.json": (
        (12, 2),
        {
            "TP1.PP4_TP4.ICP_mtp_1p2d": ("TP1.PP4", "TP4.ICP", "1p2d"),
            "TP1.PP4_DEP4_mtp_1p2d": ("TP1.PP4", "DEP4", "1p2d"),
            "TP1.PP4_TP4.ICP_mtp_2p1d": ("TP1.PP4", "TP4.ICP", "2p1d"),
        },
    ),
}


@pytest.mark.parametrize("name", REFERENCES)
def test_a_reference_space_lists_its_grid_deployments_in_the_budget_space_s_words(
    tmp_path, name
):
    (gpus, nodes), grid = REFERENCES[name]
    budget = _at(SPACES / "minimax-m31-budget-mi355x-pit2.json", tmp_path, gpus, nodes)

    reference = space.expand(SPACES / name)

    named = {
        side: {(o["name"], o["mtp"]): o["instance"] for o in budget["layouts"][side]}
        for side in space.PD_SIDES
    }
    listed = {c["name"]: c for c in reference["candidates"]}
    assert list(listed) == list(grid)
    for value, (prefill, decode, shape) in grid.items():
        candidate = listed[value]
        assert candidate["instances"] == {
            "prefill": named["prefill"][prefill, True],
            "decode": named["decode"][decode, True],
        }, value
        assert {k: candidate[k] for k in budget["pd"]} == budget["pd"] | {
            "deployment": shape
        }
    held = ("model", "machine", "store", "workload", "backend")
    assert {f: reference[f] for f in held} == {f: budget[f] for f in held}
    assert reference["slo"] == {"max_ttft_p90_s": 5}
