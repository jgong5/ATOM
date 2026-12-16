# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What a simulated GLM-5.3 1P1D needs to start on no device: ROCm/ATOM CI's
PP4 x TP1 prefill into a TP4 DCP4 decode, and its PP8 into TP8 DCP8 cell.

Each was found starting a cell with `deploy.sh run` on the CPU gate's image.
The prefill instance refused at its start: deploy.sh's run file stated no
prefill pipeline width, and the instance ran four stages. Every decode rank
aborted building its attention: a sparse MLA builder under decode context
parallelism launches a Triton kernel once to compile it, and a simulated
runner has no device to launch it on. And `detect.scenario` failed every run:
a middle stage of the pipeline, which only a pipeline of three stages or more
has, waits for its own sends to settle, which its pipeline check left out.
"""

import json
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from test_dp_slice import DP_MACHINE
from test_pp_stages import IPC, L_DATA
from test_run_hops import model, parsed
from test_runner_non_allocating import Runner, SomeModel

from atom.compass import run as compass_run
from atom.compass.detect.determinism import StepTable
from atom.compass.detect.scenario import pipeline_timeline
from atom.compass.drive import runfile


def test_a_deployment_s_run_file_states_its_pipelined_prefill_s_width(tmp_path):
    args = parsed(tmp_path)
    prefill = model(tmp_path, "--pipeline-parallel-size", "4")
    decode = model(tmp_path, "-tp", "4", "--decode-context-parallel-size", "4")

    run = runfile.prefill_decode(args, prefill, decode, "intra_node")

    assert run[compass_run.PREFILL_PP] == 4
    assert (compass_run._pp(run, "P"), compass_run._pp(run, "D")) == (4, 1)
    # A prefill of one stage states none, as before.
    one = runfile.prefill_decode(args, model(tmp_path), decode, "intra_node")
    assert compass_run.PREFILL_PP not in one


#: Run where aiter imports as a simulated server's does (`drive.on_arch`),
#: which the MLA backend needs. The builder is the cells' decode: GLM-5.3's
#: sparse MLA at DCP4 with the cells' fp8 KV and ATOM_MLA_PAGE_SIZE=1, under
#: which it resolves ATOM's default sparse prefill transport, "auto", and warms
#: the "kv" kernel. Its warm-up is tried with no runner, then, once patched,
#: with a simulated runner and with another runner.
WARM = """
from types import SimpleNamespace
from atom.compass.drive.on_arch import declare
declare("gfx950")
import torch
from atom.compass.runner.overrides import (
    NonAllocatingRunner,
    dcp_sparse_prefill_unwarmed,
)
from atom.model_ops.attentions.aiter_mla import AiterMLAMetadataBuilder

builder = AiterMLAMetadataBuilder.__new__(AiterMLAMetadataBuilder)
builder.is_sparse, builder.dcp_world_size, builder.block_size = True, 4, 1
builder.num_attention_heads, builder.index_topk = 64, 2048
builder.index_topk_out = 2048  # the selection width it warms at, unpooled
builder.cp_kv_cache_interleave_size, builder.device = 1, torch.device("meta")
builder._dcp_sparse_prefill_mode = builder._resolve_dcp_sparse_prefill_mode("fp8")
print(builder._dcp_sparse_prefill_mode)

def warm():
    try:
        print(builder._warm_dcp_sparse_prefill_kv())
    except RuntimeError as refused:
        print(refused)

warm()
dcp_sparse_prefill_unwarmed()
builder.model_runner = NonAllocatingRunner.__new__(NonAllocatingRunner)
warm()
builder.model_runner = SimpleNamespace()
warm()
"""


@pytest.mark.skipif(torch.cuda.is_available(), reason="a driver launches the warm-up")
def test_a_simulated_dcp_decode_s_sparse_mla_builder_warms_no_kernel():
    done = subprocess.run(
        [sys.executable, "-c", WARM],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    refused = "a device-free capture has no Triton driver: get_current_device"
    assert done.stdout.splitlines()[-4:] == ["auto", refused, "None", refused]


def test_a_simulated_runner_s_model_build_leaves_its_own_mla_builder_unwarmed(
    monkeypatch,
):
    """The runner's model build, before ATOM builds the attention builder,
    is what makes its warm-up a no-op, for its own builder alone: another
    runner's builder, or one with no runner as a test assembles, still warms,
    in the same process. The builder module here is a stand-in whose warm-up
    launches, as the real one does on no device."""

    class Builder:
        def __init__(self, model_runner=None):
            if model_runner is not None:
                self.model_runner = model_runner

        def _warm_dcp_sparse_prefill_kv(self):
            raise RuntimeError("a device-free capture has no Triton driver")

    mla = ModuleType("atom.model_ops.attentions.aiter_mla")
    mla.AiterMLAMetadataBuilder = Builder
    monkeypatch.setitem(sys.modules, mla.__name__, mla)
    runner, on_device = Runner(), Builder._warm_dcp_sparse_prefill_kv

    for _ in range(2):  # a second build wraps the warm-up no further
        runner._build_and_load_model(runner.config, SomeModel, None)

    assert Builder(runner)._warm_dcp_sparse_prefill_kv() is None
    for other in (Builder(SimpleNamespace()), Builder()):
        with pytest.raises(RuntimeError, match="no Triton driver"):
            other._warm_dcp_sparse_prefill_kv()
    assert Builder._warm_dcp_sparse_prefill_kv.__wrapped__ is on_device


def _three_stages(middle: list, sent: list, settled: list) -> str:
    """A PP3 step table of forwards 0 to 2: the head's forward n starts at
    1 + n and sends at its half; the middle stage's starts at `middle[n]`,
    sends at `sent[n]` and that send settles at `settled[n]`; the last
    stage's starts at its input."""
    run = {"admission_s": 0.54e-3, "ipc_s": IPC, "stream_s": IPC}
    run |= {"pipeline_parallel_size": 3, "machine": DP_MACHINE}
    table = StepTable(json.dumps(run))
    for n in range(3):
        head = 1.0 + n
        table.record("engine-pp0", head, head + 0.5, "TAR")
        for k in (1, 2):
            meta = f"engine-pp0->engine-pp{k}:meta#pp{k}"
            table.record(f"engine-pp{k}", head - 0.5, head + IPC, "release", meta, n)
        data = "engine-pp0->engine-pp1:pp_data#dp0"
        table.record("engine-pp1", head, head + 0.5 + L_DATA, "release", data, n)
        ack = "engine-pp1->engine-pp0:pp_ack#dp0"
        table.record("engine-pp0", head, head + 0.6, "release", ack, n)
        table.record("engine-pp1", middle[n], middle[n] + 0.3, "TAR")
        data = "engine-pp1->engine-pp2:pp_data#dp0"
        table.record("engine-pp2", head, sent[n] + L_DATA, "release", data, n)
        ack = "engine-pp2->engine-pp1:pp_ack#dp0"
        table.record("engine-pp1", sent[n], settled[n], "release", ack, n)
        table.record("engine-pp2", sent[n] + L_DATA, sent[n] + L_DATA + 0.1, "TAR")
    return table.text()


#: When the middle stage's input for forward n is released: the head's send.
INPUT = [1.5 + n + L_DATA for n in range(3)]


def test_a_middle_stage_s_forward_waits_for_its_own_sends_to_settle():
    # Steady: forward 2 waits behind send 0, which forward 1's call site
    # settles before it sends forward 1's output.
    late = INPUT[2] + 0.1
    middle, sent = [INPUT[0], INPUT[1], late], [INPUT[0] + 0.3, late, late + 0.3]
    settled = [late, late + 0.05, late + 0.35]
    assert pipeline_timeline(_three_stages(middle, sent, settled)) == []
    # Idle: forward 1 waits for the flush of send 0, which settles late.
    late = INPUT[1] + 0.1
    middle = [INPUT[0], late, INPUT[2]]
    sent = [INPUT[0] + 0.3, late + 0.3, INPUT[2] + 0.3]
    settled = [late, late + 0.35, INPUT[2] + 0.35]
    assert pipeline_timeline(_three_stages(middle, sent, settled)) == []
    # A forward at neither its input nor a settle is out of order.
    middle[1] = late - 0.05
    assert pipeline_timeline(_three_stages(middle, sent, settled)) == [
        f"engine-pp1 starts no forward 1 at {INPUT[1]}"
    ]
