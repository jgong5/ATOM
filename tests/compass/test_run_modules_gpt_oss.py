# SPDX-License-Identifier: MIT
"""GPT-OSS-120B's meta build: the step roofline prices its windowed layers'
attention over their sliding window and its full attention layers' over the
whole context, and refuses no step. And which module all-reduces the routed
experts' output, in GPT-OSS and the other models whose block does not say.

Its config is `gpt_oss_120b_config.json`, openai/gpt-oss-120b's config.json
byte for byte at revision b5c939de8f754692c1647ca79fbf85e8c1e70f8a. The build
owns its process because the driverless declarations are process-global.
"""

import collections
import json
import pathlib

import pytest
import test_backend_step_roofline_mla as mla
from test_backend_step_roofline_v4 import _module, view
from test_run_modules import GLM4, M2, MIMO

from compass.cost.spec import MachineSpec
from compass.cost.work import Work, attention
from compass.pricing.roofline.step_roofline import StepRooflineBackend

CONFIG = json.loads(
    pathlib.Path(__file__).with_name("gpt_oss_120b_config.json").read_text()
)
QWEN3_MOE = json.loads(
    pathlib.Path(__file__).with_name("qwen3_30b_a3b_config.json").read_text()
)


def test_a_windowed_layer_prices_its_attention_over_its_window_by_hand():
    # Cut to its first two layers: a windowed one, then a full attention one.
    types = CONFIG["layer_types"][:2]
    walked = mla._build("tp1", {**CONFIG, "num_hidden_layers": 2, "layer_types": types})
    machine = MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))
    attn = [(m.layer, m.dims, m.fmt) for m in walked if m.kind == "attention"]
    # A 2048-token chunk at context 4096 and four decodes there.
    step = view((2048, 4096, False), *[(1, 4096, True)] * 4)
    terms = {
        t.name: t.seconds
        for t in StepRooflineBackend(machine, walked).price(step).terms
    }
    # 64 heads over 8 KV heads of 64 on the fp8 cache; the window, 128 keys a
    # query, every chunk query past it; Q read and O written in bf16, the
    # chunk's whole context read once, each decode's last 128.
    pairs = (2048 + 4) * 128
    keys = 4096 + 4 * 128
    windowed = Work(
        {"bf16": 4 * 64 * 64 * pairs},
        2052 * 2 * 64 * 64 * 2 + keys * 2 * 8 * 64 * 1,
    )
    full = attention([2048, 1, 1, 1, 1], [4096] * 5, 64, 64, 8, kv_fmt="fp8")

    assert not [m.name for m in walked if m.kind == "unclassified"]
    assert attn == [(0, (64, 8, 64, 128, 1), "fp8"), (1, (64, 8, 64), "fp8")]
    # Its heads are too small for the fp8 prefill; both layers decode in fp8.
    assert {m.backends for m in walked if m.kind == "attention"} == {("bf16", "fp8")}
    # Both layers write K and V in their rotary embedding's kernel.
    assert "roofline.kv_write" not in terms
    assert terms["roofline.attention"] == pytest.approx(
        _module(windowed, machine) + _module(full, machine), rel=1e-12
    )


#: The all-reduces of two layers that leave their outputs to the next norms, each of
#: which fuses one, or without that reduce them: two attentions, two MoEs.
LEAVES = {"norm": 4}, {"gemm": 2, "moe": 2}
#: MiMo-V2's reduce them either way; its first layer's MLP is dense.
OWN = ({"gemm": 3, "moe": 1},) * 2


@pytest.mark.parametrize("fuses", [True, False])
@pytest.mark.parametrize(
    "config, fused, apart",
    [
        (QWEN3_MOE, *LEAVES),
        ({**CONFIG, "layer_types": CONFIG["layer_types"][:2]}, *LEAVES),
        (GLM4, *LEAVES),
        (M2, *LEAVES),
        (MIMO, *OWN),
    ],
    ids=["qwen3-moe", "gpt-oss", "glm4-moe", "minimax-m2", "mimo-v2"],
)
def test_each_sub_layers_output_is_all_reduced_once(
    config, fused, apart, fuses, monkeypatch
):
    monkeypatch.setenv("ATOM_ENABLE_ALLREDUCE_RMSNORM_FUSION", str(int(fuses)))
    walked = mla._build("tp4", {**config, "num_hidden_layers": 2})
    ends = "embedding", "lm_head"
    found = [m.kind for m in walked if m.ranks > 1 and m.kind not in ends]
    assert collections.Counter(found) == (fused if fuses else apart)
