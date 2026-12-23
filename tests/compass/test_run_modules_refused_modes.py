# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Two distributed modes the step roofline has no class for, refused by name
rather than priced as the plain layout they replace (#4717).

MiniMax-M3's sequence-parallel prefill (`ATOM_M3_SP_PREFILL`): where ATOM
builds the model for it (`sp_state.supported`), a long prefill runs its layers
on each TP rank's share of the tokens, its all-reduces an all-to-all, a
reduce-scatter and all-gathers, which the walk would price as TP; the model is
refused, naming the switch. Where ATOM builds it without, it prices as before.
`test_run_modules_minimax_m3`'s config, its linears MXFP8 as SP prefill needs
them, builds on the meta device at TP4 with the switch on.

EPLB (`--eplb-enable`): an expert-parallel MoE routes its every step through
EPLB's remap and load record, and EPLB migrates experts between ranks; neither
is priced, so the MoE is refused, naming EPLB. DeepSeek-V3's meta build at TP8
with EP8, cut to four layers, on the MLA test's build, is walked with it on;
the same build with it off is that test's.
"""

import json
from types import SimpleNamespace

import pytest
import test_backend_step_roofline_mla as mla
import torch
from test_backend_step_roofline_v4 import view
from test_run_modules_minimax_m3 import M3

from compass.cost.resolver import CostRefused
from compass.cost.spec import MachineSpec
from compass.pricing.roofline.step_roofline import UNCLASSIFIED, StepRooflineBackend

MACHINE = MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))
#: A long prefill and a decode: every step of a refused walk is refused.
STEPS = [view((8192, 8192, False)), view((1, 4096, True))]
#: Why an M3 model built for SP prefill is refused, at ATOM's default size.
SP_PREFILL = (
    "each TP rank's share of a prefill of 4096 tokens or more "
    "(ATOM_M3_SP_PREFILL, ATOM_M3_SP_MIN_TOKENS), its all-reduces an "
    "all-to-all, a reduce-scatter and all-gathers, which no roofline class "
    "prices"
)
#: Quark's MXFP8: fp8 weights, an e8m0 scale for each 1x32 block, and dynamic
#: fp8 activations, the native group-32 linears SP prefill runs.
MXFP8 = {
    "quant_method": "quark",
    "global_quant_config": {
        "weight": {"dtype": "fp8_e4m3", "qscheme": "per_block", "block_size": [1, 32]},
        "input_tensors": {
            "dtype": "fp8_e4m3",
            "qscheme": "per_group",
            "group_size": 32,
            "is_dynamic": True,
        },
    },
}


def _stub(qualname, module, **attrs):
    """An instance of a module class named as ATOM's `module`.`qualname`."""
    found = type(qualname, (torch.nn.Module,), {"__module__": module})()
    for k, v in attrs.items():
        setattr(found, k, v)
    return found


@pytest.mark.parametrize("supported", [True, False], ids=["sp-built", "sp-off"])
def test_an_m3_model_built_for_sequence_parallel_prefill_is_refused_by_name(
    monkeypatch, supported
):
    """Built for it, the model is unclassified and not gone into, its reason
    naming the switch and the step size it shards from, and every step is
    refused. Built without, the walk goes into it as before (here a pipeline
    stage's stand-in, which prices nothing)."""
    from compass.engines.atom.run import modules

    monkeypatch.delenv("ATOM_M3_SP_MIN_TOKENS", raising=False)
    model = _stub(
        "MiniMaxM3Model",
        "atom.models.minimax_m3.model",
        sp_state=SimpleNamespace(supported=supported),
    )
    model.layers = _stub("PPMissingLayer", "atom.models.utils")
    found = modules.walk(model)

    if not supported:
        assert found == []
        return
    assert [(m.name, m.kind) for m in found] == [
        (f"MiniMaxM3Model at the root ({SP_PREFILL})", UNCLASSIFIED)
    ]
    for step in STEPS:
        with pytest.raises(CostRefused, match="ATOM_M3_SP_PREFILL"):
            StepRooflineBackend(MACHINE, found).price(step)


def test_m3s_tp4_meta_build_under_sp_prefill_is_refused_by_name(monkeypatch):
    """ATOM builds M3's MXFP8 linears for SP prefill at TP4, each attention
    with its unsharded `o_proj` copy; the walk refuses the model whole."""
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    monkeypatch.setenv("ATOM_M3_SP_PREFILL", "1")
    monkeypatch.delenv("ATOM_M3_SP_MIN_TOKENS", raising=False)
    walked = mla._build("tp4", {**M3, "quantization_config": MXFP8})

    assert [m.name for m in walked if m.kind == UNCLASSIFIED] == [
        f"MiniMaxM3Model at model ({SP_PREFILL})"
    ]
    assert not [m for m in walked if "o_proj" in m.name]


def test_an_expert_parallel_moe_under_eplb_is_refused_by_name(monkeypatch):
    config = {**json.loads(mla.CONFIG.read_text()), "num_hidden_layers": 4}
    on = 'kv_cache_dtype="fp8", eplb_enable=True,'
    monkeypatch.setattr(mla, "BUILD", mla.BUILD.replace('kv_cache_dtype="fp8",', on))
    walked = mla._build("tp8ep8", config)

    from compass.engines.atom.run.modules import EPLB

    # Its first MoE layer, the fourth, names EPLB; nothing else is refused.
    assert [m.name for m in walked if m.kind == UNCLASSIFIED] == [
        f"FusedMoE at model.layers.3.mlp.experts ({EPLB})"
    ]
    assert not [m for m in walked if m.kind == "moe"]
    for step in STEPS:
        with pytest.raises(CostRefused, match=r"EPLB \(--eplb-enable\)"):
            StepRooflineBackend(MACHINE, walked).price(step)
