# SPDX-License-Identifier: MIT
"""A pipelined Kimi-K3 prefill under ReplaySSM writes the record cursor from
every stage onto the decode's one cursor.

ReplaySSM keeps one int32 record cursor a state slot, shared by every KDA
layer of a process, so each pipeline stage holds its own and the
whole-model decode holds one. Every stage writes its cursor with its slot:
on Mooncake each stage publishes it as its last slot region and places it at
the peer's one cursor (`_KimiMLAGDNCommon._pp_consumer_region_indices`); on
MoRIIO each stage registers it once beside its layers' state tensors and
writes every registered tensor (ROCm/ATOM `k3-455-dev`,
`MoRIIOConnector._register_state` and `_state_writes`). So the prefill's
stages sum to the decode's slot plus ``(stages - 1) x 4`` B, and the planner
counts the shared cursor once on the landing side while pricing each stage's
write with its own (wuhuikx/LLM-Booster#953 item 2, scenario 4: the 455
recipe's PP8 x TP1 prefill and DP8 EP8 decode under
``ATOM_ENABLE_REPLAYSSM=1``).
"""

import sys
from types import SimpleNamespace

import pytest
from test_dp_slice import DP_MACHINE
from test_pd_planned_block import _connector, publish, served  # noqa: F401

from atom.compass import run as compass_run
from atom.compass.runner import overrides

#: The state slot each of the 455 recipe's eight prefill stages planned for
#: Kimi-K3 (split 12,13,13,13,12,11,11,8, TP1, ReplaySSM on), each with its
#: own 4 B cursor, and the one the DP8 EP8 decode planned, as the S4 start on
#: the simulated MI455X published them.
STAGES = [
    47112196,
    52346884,
    52346884,
    52346884,
    47112196,
    41877508,
    41877508,
    26173444,
]
DECODE = 361193476
CURSOR = 4
BLOCK = 1000


def _publish(tmp_path, stages, decode, shared=CURSOR):
    for k, slot in enumerate(stages):
        publish(
            tmp_path,
            f"engine-P-pp{k}" if len(stages) > 1 else "engine-P",
            BLOCK,
            slot_bytes=slot,
            slot_after_blocks=True,
            slot_shared_bytes=shared,
        )
    publish(
        tmp_path,
        "engine-D",
        len(stages) * BLOCK,
        heads_tp=1,
        slot_bytes=decode,
        slot_after_blocks=True,
        slot_shared_bytes=shared,
    )


def test_the_recipes_stages_sum_to_the_decodes_slot_and_seven_cursors():
    assert sum(STAGES) - DECODE == (len(STAGES) - 1) * CURSOR


def test_each_stage_writes_its_own_cursor_onto_the_decodes_one(
    served, tmp_path  # noqa: F811
):
    """Decode builds the stages' transfer models, one a stage, as the PP4
    cases of `test_pd_planned_block` do."""
    served(machine=DP_MACHINE, **{compass_run.PREFILL_PP: len(STAGES)})
    _publish(tmp_path, STAGES, DECODE)
    models = _connector("kv_consumer")._transfer
    # The wire carries every stage's slot, its cursor included.
    assert [m.slot_bytes for m in models] == STAGES
    assert all(m.slot_after_blocks for m in models)


@pytest.mark.parametrize(
    "decode, stages",
    [(DECODE + 1, STAGES), (DECODE - CURSOR, STAGES)],
    ids=["a byte more", "no cursor"],
)
def test_a_slot_that_differs_past_the_shared_cursor_refuses_naming_both(
    served, tmp_path, decode, stages  # noqa: F811
):
    served(machine=DP_MACHINE, **{compass_run.PREFILL_PP: len(stages)})
    _publish(tmp_path, stages, decode)
    with pytest.raises(
        ValueError,
        match=f"engine-D at TP 1 plans a state slot of {decode} B and engine-P at "
        "TP 1 one of 47112196 \\+ .* B: both ends of a transfer price one slot, "
        "each stage's 4 B shared part landing once",
    ):
        _connector("kv_consumer")


def test_without_a_shared_part_the_stages_sum_must_equal_the_decodes_slot(
    served, tmp_path  # noqa: F811
):
    """A plan that states no shared part, as before it was published, sums
    every stage's slot, so the 455 recipe's eight cursors refuse."""
    served(machine=DP_MACHINE, **{compass_run.PREFILL_PP: len(STAGES)})
    _publish(tmp_path, STAGES, DECODE, shared=0)
    with pytest.raises(ValueError, match=f"plans a state slot of {DECODE} B and"):
        _connector("kv_consumer")


def test_one_stage_and_its_decode_hold_one_cursor_each(served, tmp_path):  # noqa: F811
    served()
    _publish(tmp_path, [DECODE], DECODE)
    (model,) = _connector("kv_producer")._transfer
    assert model.slot_bytes == DECODE


class _KimiMLAGDNCommon:
    """Stands in for Kimi's builder base, whose module reads the GPU arch at
    import, which no declared arch answers in this process."""


@pytest.fixture
def kimi_builder(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.attentions.kimi_mla_gdn_attn",
        SimpleNamespace(_KimiMLAGDNCommon=_KimiMLAGDNCommon),
    )
    return type("KimiAiterMLAGDNMetadataBuilder", (_KimiMLAGDNCommon,), {})


@pytest.mark.parametrize("replayssm, shared", [(True, CURSOR), (False, 0)])
def test_kimis_builder_shares_the_cursor_under_replayssm_alone(
    kimi_builder, replayssm, shared
):
    builder = kimi_builder()
    builder.replayssm = replayssm
    runner = SimpleNamespace(attn_metadata_builder=builder)
    assert overrides._slot_shared_bytes(runner) == shared


def test_another_builder_shares_nothing(kimi_builder):
    runner = SimpleNamespace(attn_metadata_builder=SimpleNamespace(replayssm=True))
    assert overrides._slot_shared_bytes(runner) == 0
