# SPDX-License-Identifier: MIT
"""MegaMoE over MoRI v2 (``ATOM_MORI_V2=1``) prices the wires ATOM sends.

On gfx1250 ATOM runs every MoE layer of an expert-parallel, data-parallel
group on MegaMoEGfx1250 when ``ATOM_MORI_V2=1``, as the MI455X lanes turn it
on by environment: Kimi-K3's decode (DP8 EP8 and DP16 EP16) with
``MEGA_DISPATCH_WIRE=fp4 ATOM_MEGA_STAGE1_FUSED=1 ATOM_MEGA_STAGE2_FUSED=1
ATOM_MEGA_COMBINE_WIRE=fp4``, and DeepSeek-V4.1-Flash's prefill and decode
(DEP4, DP16 EP16) with the same but a bf16 combine wire. Its dispatch sends
the expert products' activation format, and its combine the quantized wire on
a step some rank of the group prefills, bf16 on a decode step unless
``ATOM_MEGA_DECODE_COMBINE_QUANT`` (`combine_wire_for_step`). Each setting
is read once, at `mori_v2_prepare_finalize`'s import, so each case walks in
a process of its own, over a model-agnostic MoE layer (wuhuikx/LLM-Booster#953
item 2, scenarios 4, 5 and 8).
"""

import dataclasses
import json
import os
import subprocess
import sys
import tempfile
from math import comb

import pytest
from test_backend_step_roofline_v4 import BOUND, EP2, LINK, TREE, WALK, _price, view

from atom.compass.backends import BatchView, RequestShape
from atom.compass.backends.step_roofline import Module

#: One case of `WALK`: an Mxfp4 method, MoRI's backend, MoRI on, no MoRI v1
#: quantization, MoRI v2 on.
CASE = {"v2": ["Mxfp4MoEMethod", "auto", "0", "none", False, "1"]}
#: The recipe's switches, and what each case changes.
RECIPE = {
    "MEGA_DISPATCH_WIRE": "fp4",
    "ATOM_MEGA_STAGE1_FUSED": "1",
    "ATOM_MEGA_STAGE2_FUSED": "1",
    "ATOM_MEGA_COMBINE_WIRE": "fp4",
}
CASES = {
    "recipe": {},
    "decode-combine-quant": {"ATOM_MEGA_DECODE_COMBINE_QUANT": "1"},
    "stage1-unfused": {"ATOM_MEGA_STAGE1_FUSED": "0"},
    "fp8-dispatch": {"MEGA_DISPATCH_WIRE": "fp8", "ATOM_MEGA_COMBINE_WIRE": "fp8"},
    "bf16-dispatch": {"MEGA_DISPATCH_WIRE": "bf16"},
}
#: Each walked module's fields the cases differ in.
FIELDS = """
import atom.compass.run.modules as modules
_modules_walk = modules.walk
def walk(block):
    return [
        type("M", (), {"kind": m.kind, "name": m.name, "wire": (
            *m.wire, *m.prefill_wire, m.act, int(m.fused))})
        for m in _modules_walk(block)
    ]
"""


def _walk(case: str) -> list:
    script = WALK.replace("from atom.compass.run.modules import walk", FIELDS)
    assert script != WALK
    env = {**os.environ, "PYTHONPATH": str(TREE), **RECIPE, **CASES[case]}
    with tempfile.TemporaryDirectory() as root:
        done = subprocess.run(
            [sys.executable, "-c", script, root, json.dumps(CASE)],
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
            cwd=TREE,
            env=env,
        )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.splitlines()[-1])["v2"]


@pytest.mark.parametrize(
    "case, walked",
    [
        # Dispatch, decode combine, prefill dispatch and combine, act, fused.
        ("recipe", ["fp4", "bf16", "fp4", "fp4", "fp4", 1]),
        ("decode-combine-quant", ["fp4", "fp4", "fp4", "fp4", "fp4", 1]),
        ("stage1-unfused", ["fp4", "bf16", "fp4", "fp4", "fp4", 0]),
        ("fp8-dispatch", ["fp8", "bf16", "fp8", "fp8", "fp8", 1]),
    ],
)
def test_megamoe_over_mori_v2_sends_the_wires_atom_reads(case, walked):
    assert _walk(case) == [["moe", "experts", *walked]]


def test_a_bf16_dispatch_states_no_expert_format_and_is_unclassified():
    (row,) = _walk("bf16-dispatch")
    assert row[:2] == ["unclassified", "FusedMoE at experts"]


@BOUND
def test_the_combine_is_quantized_on_a_step_the_group_prefills(spec):
    """EP2 on MoRI v2: fp4 out on every step; back in bf16 on a decode step,
    in fp4 where this rank or another of its group prefills."""
    v2 = Module(
        "experts",
        "moe",
        EP2,
        "fp4",
        ranks=2,
        act="fp4",
        wire=("fp4", "bf16"),
        prefill_wire=("fp4", "fp4"),
    )
    plain = dataclasses.replace(v2, prefill_wire=())
    rows = (RequestShape(1, 9, True),) * 3
    decoding = BatchView(rows, moe_rows=6)
    peers = dataclasses.replace(decoding, group_prefills=True)
    prefilling = view((3, 3, False), moe_rows=6)
    sent = 3 * 32 * 2 * (1 - comb(4, 2) / comb(8, 2))
    bf16, fp4 = sent * 2 / 2 / LINK, sent * 0.5 / 2 / LINK

    def moe(module, step):
        return _price([module], step, spec)["roofline.moe"]

    # A decode step: the same price as a module with one wire.
    assert moe(v2, decoding) == pytest.approx(moe(plain, decoding))
    # A peer's prefill, or this rank's, quantizes the way back.
    assert moe(plain, peers) - moe(v2, peers) == pytest.approx(bf16 - fp4)
    assert moe(plain, prefilling) - moe(v2, prefilling) == pytest.approx(bf16 - fp4)
