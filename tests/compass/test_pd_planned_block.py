# SPDX-License-Identifier: MIT
"""A simulated prefill-decode transfer moves the paged KV block each engine's
runner planned.

Each engine's runner publishes one entry of the paged class ATOM's
`get_num_blocks` planned; the engine's connector, built inside
`compass_run.engine` as `Scheduler` builds it, prices a block at it once every
engine of the run has published, and refuses deployments that plan different
blocks; LP lmcache sizes a chunk and a state image at the same plan.
DeepSeek-V4-Pro's compressed cache and DeepSeek-R1-0528's MLA latent
(`deepseek_r1_0528_config.json`, its config.json byte for byte at revision
4236a6af538feda4548eca9ab308586007567f52) are planned by ATOM's own runner,
built driverless in a process of its own as `compass trace ops` builds one.
"""

import concurrent.futures
import copy
import json
import os
import pathlib
import shutil
import subprocess
import sys
import uuid
from types import SimpleNamespace

import pytest
from conftest import atom_config_double
from test_dp_slice import DP_MACHINE
from test_lmcache_lp import _run
from test_memory_readings import DOCUMENT

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.utils.distributed import utils as dist_utils
from compass.core import runtime as clock
from compass.core.clock import ClockAuthority
from compass.core.clock_transport import serve
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv.connector import WRITE_REQ_KEY

TREE = pathlib.Path(__file__).resolve().parents[2]
CONFIGS = {
    "deepseek-v4-pro": pathlib.Path(__file__).with_name("deepseek_v4_pro_config.json"),
    "deepseek-r1-0528": pathlib.Path(__file__).with_name(
        "deepseek_r1_0528_config.json"
    ),
}
#: Both sides of the stage-4 1P1D cell: DPA-TP8, an fp8 cache, 16-token blocks.
CELL = ["--kv_cache_dtype", "fp8", "--enable-dp-attention", "--block-size", "16"]

#: Builds ATOM's runner driverless for the model under argv's root, on argv's
#: cell, and plans its pool; a plan script goes on from there.
BUILD = """
import json, pathlib, sys, torch
root, out, *atom_args = sys.argv[1:]
from compass.engines.atom.capture import driverless
declared = driverless.install(root, "gfx950")
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from compass.engines.atom.capture import forward
from compass.engines.atom.runner.overrides import publish_planned_transfer
from atom.config import set_current_atom_config
config = forward._config(root + "/model", 8, atom_args)
parallel = config.parallel_config
declared["group"] = driverless.group(1, parallel.data_parallel_size)
set_current_atom_config(config)
fake = driverless.driverless_mode(ShapeEnv())
recorder = forward._Recorder(config.compilation_config.static_forward_context, fake)
driverless.on_wait = recorder.wait
with forward._patches(recorder):
    runner = forward._build_runner(config, fake)
    with fake, torch.inference_mode():
        runner.get_num_blocks()
"""
PLAN = BUILD + """
runner.compass_block_file = pathlib.Path(out)
publish_planned_transfer(runner)
plan = runner.pool_plan
spec = runner.state_runtime.checkpoint_spec
print(json.dumps({"entry_bytes": plan.entry_bytes[plan.paged_class],
                  "block_size": config.kv_cache_block_size,
                  "image_bytes": spec.image_bytes if spec else 0}))
"""


def publish(
    out_dir, name: str, block: int, tp: int = 1, image: int = 0, **more
) -> None:
    """Publish engine `name`'s planned block, and the state image its lmcache
    saves carry, as its runner does."""
    now = pathlib.Path(out_dir) / compass_run.NOW_FILE.format(name)
    path = compass_run._block_file(now)
    compass_run.publish_transfer(path, block, tp, image_bytes=image, **more)


@pytest.fixture
def served(tmp_path, monkeypatch):
    """Serve a prefill-decode run's authority; `served(**more)` writes its run
    file with `more` and returns it."""
    servers = []

    def run_file(**more):
        run = {
            "clock_endpoint": f"inproc:test-pd-block-{uuid.uuid4().hex}",
            "bound_s": 60.0,
            "admission_s": 0.54e-3,
            "ipc_s": 2.0**-14,
            "stream_s": 2.0**-12,
            "router_s": 2.0**-12,
            "kv_write_req_s": 2.0**-10,
            "kv_link": "intra_node",
            "machine": copy.deepcopy(DOCUMENT),
            "out_dir": str(tmp_path),
            **more,
        }
        (tmp_path / "run.json").write_text(json.dumps(run))
        monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
        table = compass_run.channel_table(run)
        servers.append(
            serve(ClockAuthority(table, bound_s=60.0), run["clock_endpoint"])
        )
        return run

    monkeypatch.setattr(clock, "_installed", None)
    monkeypatch.setattr(dist_utils, "LP_OF_RANK", None)
    yield run_file
    for server in servers:
        server.close()


def _connector(role: str, **config):
    """The scheduler half the engine of `role` builds, its sockets closed."""
    kv = {
        "kv_connector": "compass",
        "kv_role": role,
        WRITE_REQ_KEY: f"inproc://kv-write-req-{uuid.uuid4().hex}",
    }
    config = atom_config_double(kv_transfer_config=kv, **config)
    with compass_run.engine(config):
        half = KVConnectorFactory.create_connector(config, role="scheduler")
    for sock in half._socks.values():
        sock.raw.close(linger=0)
    return half


def build_each(root, configs: dict, plan: str, cell: list) -> dict:
    """By model, what `plan` printed last for `cell` and the file its runner
    published, each built under `root` in a process of its own."""

    def build(name):
        (root / name / "model").mkdir(parents=True)
        shutil.copy(configs[name], root / name / "model" / "config.json")
        out = root / name / "now-engine-P.kv_block"
        done = subprocess.run(
            [sys.executable, "-c", plan, str(root / name), str(out), *cell],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            cwd=TREE,
            env={**os.environ, "PYTHONPATH": str(TREE)},
        )
        assert done.returncode == 0, done.stderr[-4000:]
        return json.loads(done.stdout.splitlines()[-1]) | {"published": out}

    with concurrent.futures.ThreadPoolExecutor(len(configs)) as pool:
        return dict(zip(configs, pool.map(build, configs)))


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    """By model, the block ATOM's runner plans for the cell and the file it
    published, each built in a process of its own."""
    return build_each(tmp_path_factory.mktemp("planned"), CONFIGS, PLAN, CELL)


@pytest.mark.parametrize("model", CONFIGS)
@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_a_transferred_block_is_the_paged_entry_atom_planned(
    served, tmp_path, planned, model, role
):
    run = served()
    shutil.copy(planned[model]["published"], tmp_path / "now-engine-P.kv_block")
    shutil.copy(planned[model]["published"], tmp_path / "now-engine-D.kv_block")
    raw = json.loads(CONFIGS[model].read_text())
    half = _connector(
        role,
        hf_config=SimpleNamespace(**raw),
        kv_cache_block_size=planned[model]["block_size"],
        kv_cache_dtype="fp8",
    )
    (transfer,) = half._transfer
    link = run["machine"]["interconnect"]["intra_node"]
    assert transfer.bytes_per_block == planned[model]["entry_bytes"]
    assert transfer.bandwidth_bytes_per_s == pytest.approx(
        link["link_bandwidth_bytes_per_s"] * link["derate"]
    )


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_sides_that_plan_different_blocks_refuse_naming_both(served, tmp_path, role):
    served()
    publish(tmp_path, "engine-P", 1835008, tp=1)
    publish(tmp_path, "engine-D", 917504, tp=2, heads_tp=1)
    with pytest.raises(
        ValueError,
        match="engine-D at TP 2 plans a KV block of 917504 B and engine-P at TP 1 "
        "one of 1835008 B",
    ):
        _connector(role)


#: A TP1 prefill's four stages, 600 + 600 + 600 + 1200 B a block, of which a
#: decode at heads TP 4 holds its heads of the 2400 B split by head and all
#: 600 B of the rest: 1200 B a rank, 4800 B over its four, which the stages'
#: writes carry in proportion to their blocks.
CUT_STAGES = [600, 600, 600, 1200]
CUT_WRITES = [960, 960, 960, 1920]


@pytest.mark.parametrize(
    "decode, outcome",
    [
        ({"block": 1200}, CUT_WRITES),
        # Under DP attention every rank holds every head: no cut.
        ({"block": 1200, "heads_tp": 1}, "1200 B and "),
        # Below a quarter of the prefill's block, or above all of it.
        ({"block": 749}, "749 B and "),
        ({"block": 3001}, "3001 B and "),
        # All of it on each rank, no region split by head (an MLA latent, a
        # DCP slice): the four ranks receive four of it.
        ({"block": 3000}, [4 * b for b in CUT_STAGES]),
    ],
    ids=["cut", "dp-attention", "below-a-quarter", "above-the-whole", "whole"],
)
def test_a_decode_that_cuts_kv_heads_out_of_a_tp1_prefill_receives_its_ranks_blocks(
    served, tmp_path, decode, outcome
):
    """Mooncake writes each decode rank its heads of a TP1 prefill's regions
    split by head, and the whole of each other region
    (`MooncakeConnector._unit_plan`)."""
    served(machine=DP_MACHINE, **{compass_run.PREFILL_PP: 4})
    for k, block in enumerate(CUT_STAGES):
        publish(tmp_path, f"engine-P-pp{k}", block)
    publish(tmp_path, "engine-D", tp=4, **decode)
    if isinstance(outcome, str):
        with pytest.raises(ValueError, match=f"engine-D at TP 4 .* {outcome}engine-P"):
            _connector("kv_consumer")
        return
    assert [m.bytes_per_block for m in _connector("kv_consumer")._transfer] == outcome


def test_a_head_cut_refuses_decodes_that_receive_different_blocks(served, tmp_path):
    """One prefill write prices every decode deployment's transfer."""
    served(decode_instances=2, router_in_s=2.0**-14)
    publish(tmp_path, "engine-P", 3000)
    publish(tmp_path, "engine-D0", 1200, tp=4)
    publish(tmp_path, "engine-D1", 3000, tp=4)
    with pytest.raises(ValueError, match="receive 4800 and 12000 B a block"):
        _connector("kv_producer")


#: The tokens of one page, a stage's paged entry.
PAGE = 16


@pytest.mark.parametrize("dcp, copies", [(4, 1), (1, 4)], ids=["dcp4", "mla"])
def test_a_tp1_prefill_writes_a_tp4_decode_s_prompt_to_every_rank(
    served, tmp_path, dcp, copies
):
    """A TP4 DCP4 decode's block is ``4 x PAGE`` tokens, a page on each rank,
    and the TP1 stage writes all four (`build_dcp_shard_plan`): an N-token
    prompt moves N tokens of each stage's layers. Without DCP each rank holds
    the MLA latent whole, and the stage writes it four times."""
    served(machine=DP_MACHINE, **{compass_run.PREFILL_PP: 4})
    for k, block in enumerate(CUT_STAGES):
        publish(tmp_path, f"engine-P-pp{k}", block)
    publish(tmp_path, "engine-D", sum(CUT_STAGES), tp=4)
    half = _connector(
        "kv_consumer",
        tensor_parallel_size=4,
        decode_context_parallel_size=dcp,
        kv_cache_block_size=PAGE,
    )
    prompt = 1024
    params = {"do_remote_prefill": True, "remote_pp_size": 4}
    half.update_state_after_alloc(
        SimpleNamespace(
            id=0,
            kv_transfer_params=params,
            block_table=list(range(prompt // (PAGE * dcp))),
            num_cached_tokens=0,
            num_prompt_tokens=prompt,
        )
    )
    ((_, _, blocks),) = half._queued
    assert [m.bytes_moved(blocks) for m in half._transfer] == [
        copies * prompt // PAGE * b for b in CUT_STAGES
    ]


@pytest.mark.parametrize(
    "prefill, decode",
    [
        # TP4 into TP4 DCP4, DCP8 into DCP8: each prefill rank holds its own
        # decode rank's share.
        ({"tp": 4}, {"tp": 4}),
        ({"tp": 8}, {"tp": 8}),
        # A TP1 prefill into a DP-attention decode: each rank its own requests.
        ({"tp": 1}, {"tp": 4, "heads_tp": 1}),
    ],
    ids=["tp4-dcp4", "dcp8-dcp8", "dp-attention"],
)
def test_a_decode_a_prefill_rank_writes_once_prices_the_prefill_s_page(
    served, tmp_path, prefill, decode
):
    served()
    publish(tmp_path, "engine-P", 3000, **prefill)
    publish(tmp_path, "engine-D", 3000, **decode)
    assert [m.bytes_per_block for m in _connector("kv_consumer")._transfer] == [3000]


#: MiniMax-M3.1-Flash's planned block by TP, as #5032's 12-GPU search read
#: them at 589b8cea1: TP8 replicates TP4's KV heads, so plans its block.
M31_BLOCK = {1: 6287360, 2: 3420160, 4: 1986560, 8: 1986560}
REFUSED = "Compass prices a write between TP sizes only from a TP1 prefill"


@pytest.mark.parametrize(
    "p, d, landing, outcome",
    [
        (4, 8, False, f"engine-P at TP 4 writes engine-D at TP 8: {REFUSED}"),
        (4, 8, True, f"engine-P at TP 4 writes engine-D at TP 8: {REFUSED}"),
        # ATOM lands a TP1 prefill's write alone.
        (2, 4, True, f"engine-P at TP 2 writes engine-D at TP 4: {REFUSED}"),
        # Unequal blocks keep their own line.
        (4, 2, False, "engine-D at TP 2 plans a KV block of 3420160 B and engine-P"),
        (1, 4, False, [4 * M31_BLOCK[4]]),
        (2, 2, False, [M31_BLOCK[2]]),
        (4, 4, True, [M31_BLOCK[4]]),
    ],
    ids=["tp4-tp8", "tp4-tp8-landing", "tp2-tp4-landing", "tp4-tp2", "tp1-tp4"]
    + ["tp2-tp2", "tp4-tp4-landing"],
)
def test_a_prefill_above_tp1_writes_only_a_decode_at_its_own_tp(
    served, tmp_path, monkeypatch, p, d, landing, outcome
):
    """Compass prices a write between TP sizes only from a TP1 prefill, the
    one producer ATOM's Mooncake connector cuts KV heads from; on MiniMax-M3.1
    it refuses any other before a write, landing or not
    (`MooncakeConnector._unit_plan`)."""
    served()
    publish(tmp_path, "engine-P", M31_BLOCK[p], tp=p)
    publish(tmp_path, "engine-D", M31_BLOCK[d], tp=d)
    config = {}
    if landing:
        monkeypatch.setenv("ATOM_PD_MINIMAX_LANDING", "1")
        m3 = SimpleNamespace(architectures=["MiniMaxM3SparseForCausalLM"])
        config = {"hf_config": m3, "decode_context_parallel_size": 1}
    if isinstance(outcome, str):
        with pytest.raises(ValueError, match=f"^{outcome}"):
            _connector("kv_consumer", **config)
        return
    half = _connector("kv_consumer", **config)
    assert [m.bytes_per_block for m in half._transfer] == outcome


def test_an_engine_waits_a_bounded_time_for_the_others_blocks(
    served, tmp_path, monkeypatch
):
    served(decode_instances=2, router_in_s=2.0**-14)
    publish(tmp_path, "engine-P", 1000)
    publish(tmp_path, "engine-D0", 1000)
    monkeypatch.setattr(compass_run, "PLANNED_BLOCK_WAIT_S", 0.2)
    with pytest.raises(TimeoutError, match="^engine-D1 published no planned KV"):
        _connector("kv_producer")


def test_an_engine_whose_runner_published_nothing_refuses_at_once(served):
    served()
    with pytest.raises(RuntimeError, match="runner published no planned KV block"):
        _connector("kv_consumer")


@pytest.mark.parametrize("model", CONFIGS)
def test_lp_lmcache_sizes_a_chunk_and_image_at_what_atom_planned(
    tmp_path, planned, model
):
    shutil.copy(planned[model]["published"], tmp_path / "now-engine.kv_block")
    image = planned[model]["image_bytes"]
    # DeepSeek-V4 keeps PAGE-backed state checkpoints, whose image its saves
    # carry; DeepSeek-R1's MLA latent keeps none.
    assert (image > 0) == (model == "deepseek-v4-pro")
    blocks = 256 // planned[model]["block_size"]  # a 256-token server chunk
    assert compass_run._lmcache_plan(_run(tmp_path), blocks) == (
        planned[model]["entry_bytes"] * blocks,
        image,
    )
