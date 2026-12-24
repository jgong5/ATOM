# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Cell P's configuration (#4312): DeepSeek-V4.1-Flash served 1P1D on one node,
a prefill on two GPUs into a decode on four, the prefill on the Mooncake Store.
Its registration on #4309 deploys cell X's two sides (#4311): the prefill at
``-tp 2 --enable-dp-attention`` with EP, two DP ranks, the decode at ``-tp 4
--enable-dp-attention``, four, both with DSpark, behind the C1228 recipe's
router, which is the router LP (``--dp-aware``).

`pd_sim.sh` serves it on each side's registered flags and switches, eager, and
the Store as the cell deploys it: the prefill's pools, workers and load floor,
and the Store entry's chunk, slots and fitted laws, its master on this host. A
constant stub with a draft (`test_spec_scenario`'s) prices each forward. The
traffic sends one prompt of a few Store chunks, then, once it has finished, the
same prompt twice at once. The recipe's cache threshold of 1.0 gives no prefill
rank a prefix's affinity, so the router places the two by load, one on each
prefill rank, and the rank that did not serve the first loads from the Store
the chunks it saved. Two runs under two `PYTHONHASHSEED` are held to every
scenario check, each request's KV moving once over its own decode and prefill
rank pair, and a prefill rank loading from the Store.

The runs need `ATOM_COMPASS_DSPARK_MODEL` and atomesh on PATH, built from this
tree, as `test_mooncake_store_scenario`'s do; they need no driver.
"""

import json
import os
import shutil
import signal
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

import pytest
from capabilities import capability
from test_dp_slice import DP_MACHINE
from test_lmcache_mp_scenario import Workload
from test_pd_dp import RouterLpRequests
from test_pd_sim_router_args import RECIPE
from test_pd_slice import PD, publish_pd_entries
from test_pd_xpyd import DP2_OFFSETS
from test_spec_scenario import STUB
from test_vertical_slice import TREE, WALL_S, _run_file, publish_entry_on_arch

from compass.engines.atom import run as compass_run
from compass.engines.atom.detect.scenario import check_run
from compass.engines.atom.kv import mooncake_store_server as store
from compass.engines.atom.parity.traffic import bodies
from tests.compass.held_ports import held_ports

DSV41 = os.environ.get("ATOM_COMPASS_DSPARK_MODEL")
NEEDS_A_CELL_RUN = pytest.mark.skipif(
    not (DSV41 and shutil.which("atomesh")),
    reason="a run needs ATOM_COMPASS_DSPARK_MODEL and atomesh on PATH",
)
#: The flags both sides share in the registration, less what `pd_sim.sh` adds.
BOTH = "--trust-remote-code --enable-dp-attention --moe-backend standard"
BOTH += " --all2all-backend high-throughput --kv_cache_dtype fp8"
BOTH += " --index-cache-dtype fp8 --enable_prefix_caching --block-size 16"
BOTH += " --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL"
BOTH += " --method dspark --num-speculative-tokens 5 --tool-call-parser dsml_v41"
BOTH += ' --dspark-config {"confidence_schedule":false}'
BOTH += " --spec-decode-acceptance-length 3.51 --disable-uvicorn-access-log"
PREFILL_ARGS = f"{BOTH} -tp 2 --enable-expert-parallel --dp-load-balance share_cache"
PREFILL_ARGS += " --gpu-memory-utilization 0.85 --max-num-seqs 64"
PREFILL_ARGS += " --max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536"
PREFILL_ARGS += " --cudagraph-capture-sizes [1,2,4,8,16,24,32,40,48,64]"
DECODE_ARGS = f"{BOTH} -tp 4 --dp-load-balance least_requests"
DECODE_ARGS += " --gpu-memory-utilization 0.75 --max-num-seqs 128"
DECODE_ARGS += " --max-num-batched-tokens 1024 --attn-prefill-chunk-size 16384"
DECODE_ARGS += " --cudagraph-capture-sizes [1,2,4,8,16,24,32,48,64,96,128]"
#: The registration's engine switches; the Mooncake and NCCL ones set a real
#: fabric, which no simulated server opens. MoRI stays on, as the recipe runs.
SWITCHES = {
    "ATOM_MONO_ENABLE": "1",
    "ATOM_FRONTEND_PREFIX_HASH": "1",
    "ATOM_DSPARK_DISABLE_COMPILE": "1",
    "ATOM_DP_SESSION_AFFINITY": "0",
    "ATOM_USE_CUSTOM_ALL_GATHER": "0",
    "ATOM_DSV41_MOE_FP8_ACTIVATIONS": "0",
    "ATOM_DISABLE_MMAP": "true",
}
#: The cell's Store entry (sha256 edcc09b9655a on #4309): chunk, pools of
#: 1024 MiB in slots, four workers a side, its fitted laws and master flags,
#: the master and its metadata server on this host.
CHUNK = 256
ENTRY = {
    "protocol": "rdma",
    "chunk_tokens": CHUNK,
    "chunk_bytes": 422400,
    "world": 1,
    "save_slots": 2520,
    "load_slots": 2520,
    "save_workers": 4,
    "load_workers": 4,
    "lookup_s": [0.00037154573629427667, 2.2528892989848617e-06],
    "store_s": [0.040095057778337474, 0.0007418897058670057],
    "load_s": [0.02037198519074835, 0.0003222775627926298],
    "master": [
        "--rpc_port=27151",
        "--rpc_thread_num=32",
        "--enable_http_metadata_server=true",
        "--http_metadata_server_host=127.0.0.1",
        "--http_metadata_server_port=27180",
        "--metrics_port=27190",
        "--default_kv_lease_ttl=10000",
        "--eviction_high_watermark_ratio=0.90",
        "--eviction_ratio=0.05",
        "--allocation_strategy=random",
        "--memory_allocator=offset",
        "--client_ttl=10",
    ],
    "capacity_bytes": 422515310592,
}
STORE_EXTRA = {
    "mooncake_store.master": "127.0.0.1:27151",
    "mooncake_store.metadata": "http://127.0.0.1:27180/metadata",
    "mooncake_store.protocol": "rdma",
    "mooncake_store.local_hostname": "127.0.0.1",
    "mooncake_store.chunk_tokens": CHUNK,
    "mooncake_store.save_pool_mib": 1024,
    "mooncake_store.load_pool_mib": 1024,
}
#: The prefill's own variables (PREFILL_ENV), as the cell sets them.
PREFILL_ENV = {
    "ATOM_KV_OFFLOAD": "mooncake_store",
    "ATOM_KV_OFFLOAD_EXTRA_CONFIG": json.dumps(STORE_EXTRA, separators=(",", ":")),
    "OFFLOAD_COPY_WORKERS": "4",
    "OFFLOAD_LOAD_WORKERS": "4",
    "OFFLOAD_MIN_LOAD_TOKENS": "512",
}
#: Words in the prompt: three or four whole Store chunks, above the cell's
#: load floor.
PROMPT_WORDS = 1000
#: The prompt's sends: once at 0, then twice at `Workload`'s burst, after it
#: has finished. Both prefill ranks idle then, the router takes either for the
#: first of the two and the other, now less loaded, for the second.
SENDS = 3


class RouterLpWorkload(Workload):
    """`Workload` through the router LP."""

    http, stream = RouterLpRequests.http, RouterLpRequests.stream


def _publish(store_dir, machine, argv, env) -> None:
    """`publish_entry_on_arch`, the prefill side under its own variables, as
    `pd_sim.sh` starts it: its key names the Store."""
    side = PREFILL_ENV if '"kv_producer"' in argv[-1] else {}
    publish_entry_on_arch(store_dir, machine, argv, env | side)


def run_cell(out: Path, seed: str) -> dict:
    """One run of the cell under `pd_sim.sh`, its step table, summary, Store
    LP's hand-in, requests sent by max_tokens and stream events taken."""
    out.mkdir()
    with held_ports(1, lambda q: range(q[0] + 1, q[0] + 72)) as [base]:
        ports = {name: base + k for name, k in DP2_OFFSETS.items()}
        run_file = _run_file(
            out,
            clock_endpoint=f"tcp://127.0.0.1:{ports['CLOCK_PORT']}",
            step_stub=STUB,
            machine=DP_MACHINE,
            prefill_data_parallel_size=2,
            decode_data_parallel_size=4,
            **PD,
            **{store.ENTRY: ENTRY},
        )
        env = dict(
            {k: v for k, v in os.environ.items() if k != "ATOM_DISABLE_MORI_EP"},
            **SWITCHES,
            PYTHONHASHSEED=seed,
            PYTHONPATH=str(TREE),
            AITER_LOG_LEVEL="WARNING",
            ATOM_COMPASS_PARITY_RECORD=str(out / "parity"),
            MODEL=DSV41,
            PREFILL_ARGS=PREFILL_ARGS,
            DECODE_ARGS=DECODE_ARGS,
            PREFILL_ENV=" ".join(f"{k}={v}" for k, v in PREFILL_ENV.items()),
            ROUTER_ARGS=f"{RECIPE} --dp-aware --model-path {DSV41}",
            **{name: str(port) for name, port in ports.items()},
        )
        publish_pd_entries(out / "store", DP_MACHINE, env, _publish)
        requests = bodies(DSV41, 1, PROMPT_WORDS) * SENDS
        log = out / "pd_sim.log"
        with open(log, "w") as f:
            sim = subprocess.Popen(
                ["bash", str(TREE / "scripts/compass/pd_sim.sh"), str(run_file)],
                cwd=TREE,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        watchdog = threading.Timer(WALL_S * 2, os.killpg, (sim.pid, signal.SIGKILL))
        watchdog.start()
        try:
            deadline = time.monotonic() + WALL_S * 2
            while "pd_sim: ready" not in log.read_text():
                assert sim.poll() is None, f"pd_sim.sh exited:\n{log.read_text()}"
                assert time.monotonic() < deadline, "no router in time"
                time.sleep(0.5)
            run = json.loads(run_file.read_text())
            traffic = RouterLpWorkload(requests, run, ports["ROUTER_PORT"], sim)
            traffic.run()
            code = sim.wait(timeout=120)
        finally:
            watchdog.cancel()
            if sim.poll() is None:
                os.killpg(sim.pid, signal.SIGKILL)
    assert code == 0, f"pd_sim.sh exited {code}:\n{log.read_text()[-4000:]}"
    hand_in = out / compass_run.LP_FILE.format(store.ENTRY)
    return {
        "out": out,
        "table": (out / compass_run.STEP_TABLE_FILE).read_text(),
        "summary": json.loads((out / compass_run.SUMMARY_FILE).read_text()),
        "store": json.loads(hand_in.read_text())["store"],
        "sent": [r["max_tokens"] for r in requests],
        "events": traffic.events,
    }


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    if not DSV41:
        pytest.skip("a run needs ATOM_COMPASS_DSPARK_MODEL")
    root = tmp_path_factory.mktemp("cell_p")
    return [run_cell(root / f"seed{s}", s) for s in ("1", "2")]


@NEEDS_A_CELL_RUN
@capability("pd_widths")
@capability("ep_dp")
@capability("dspark")
@capability("mooncake_store")
@capability("router_cache_aware")
def test_cell_p_meets_every_scenario_check(runs):
    run = runs[0]
    print(f"\n{run['table']}")
    parity = run["out"] / "parity"
    failed = check_run(
        [r["out"] for r in runs],
        run["sent"],
        [line for _, line in run["events"]],
        {"engine-P": parity / "prefill", "engine-D": parity / "decode"},
    )
    assert not failed, "\n".join(failed)


@NEEDS_A_CELL_RUN
def test_each_request_moves_its_kv_once_and_a_prefill_rank_loads_from_the_store(
    runs,
):
    """Each request's KV moves once, on the channel of its decode rank and the
    prefill rank that served it, both prefill ranks among them; the rank that
    did not serve the prompt first loads from the Store the chunks the other
    saved, at least the cell's load floor."""
    for run in runs:
        rows = [r.split() for r in run["table"].splitlines()[1:]]
        pairs = Counter(
            r[4].rpartition("#")[2]
            for r in rows
            if r[3] == "release" and ":kv_write_req#" in r[4]
        )
        offload = {
            lp: said["connector"] for lp, said in run["summary"]["offload"].items()
        }
        print(f"\n{run['out'].name}: {dict(pairs)} {run['store']}")
        print(json.dumps(offload))
        assert sum(pairs.values()) == SENDS, pairs
        assert {p.partition(".")[2] for p in pairs} == {"dp0", "dp1"}, pairs
        assert run["store"]["hit_keys"] > 0, run["store"]
        floor = int(PREFILL_ENV["OFFLOAD_MIN_LOAD_TOKENS"])
        loaded = sorted(c["loaded_tokens"] for c in offload.values())
        assert loaded[-1] >= floor and sum(c["saved_tokens"] for c in offload.values())
