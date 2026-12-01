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
runner has no device to launch it on.
"""

import subprocess
import sys

import pytest
import torch
from test_run_hops import model, parsed

from atom.compass import run as compass_run
from atom.compass.drive import runfile


def test_a_deployment_s_run_file_states_its_pipelined_prefill_s_width(tmp_path):
    args = parsed(tmp_path)
    prefill = model(tmp_path, "--pipeline-parallel-size", "4")
    decode = model(tmp_path, "-tp", "4", "--decode-context-parallel-size", "4")

    run = runfile.prefill_decode(args, prefill, decode, "intra_node")

    assert run[compass_run.PREFILL_PP] == 4
    assert (compass_run._pp(run, "P"), compass_run._pp(run, "D")) == (4, 1)
    lps = {lp.name for lp in compass_run.channel_table(run).registry.ids()}
    assert {f"engine-P-pp{k}" for k in range(4)} | {"engine-D"} <= lps
    # A prefill of one stage states none, as before.
    one = runfile.prefill_decode(args, model(tmp_path), decode, "intra_node")
    assert compass_run.PREFILL_PP not in one


#: Run where aiter imports as a simulated server's does (`drive.on_arch`),
#: which the MLA backend needs. The builder is the cells' decode: GLM-5.3's
#: sparse MLA at DCP4, with the cells' fp8 KV and ATOM_MLA_PAGE_SIZE=1.
WARM = """
from atom.compass.drive.on_arch import declare
declare("gfx950")
import torch
from atom.compass.runner.overrides import dcp_sparse_prefill_unwarmed
from atom.model_ops.attentions.aiter_mla import AiterMLAMetadataBuilder

builder = AiterMLAMetadataBuilder.__new__(AiterMLAMetadataBuilder)
builder.is_sparse, builder.dcp_world_size, builder.block_size = True, 4, 1
builder.num_attention_heads, builder.index_topk = 64, 2048
builder.cp_kv_cache_interleave_size, builder.device = 1, torch.device("meta")
builder._dcp_sparse_prefill_mode = builder._resolve_dcp_sparse_prefill_mode("fp8")
print(builder._dcp_sparse_prefill_mode)
try:
    builder._warm_dcp_sparse_prefill_kv()
except RuntimeError as refused:
    print(refused)
dcp_sparse_prefill_unwarmed()
print(builder._warm_dcp_sparse_prefill_kv())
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
    assert done.stdout.splitlines()[-3:] == [
        "kv",
        "a device-free capture has no Triton driver: get_current_device",
        "None",
    ]
