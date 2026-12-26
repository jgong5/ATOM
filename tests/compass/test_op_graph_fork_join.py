# SPDX-License-Identifier: MIT
"""A two-stream region of a graph a step replays costs its longer branch plus
one fork and join, the spec's `device.fork_join_s`, under ``par.fork_join``;
an eager step's regions, and a spec without the field, add nothing."""

import pytest
from test_backend_step_linear import view
from test_op_graph import DECODE, backend, by_name, g
from test_work import SPEC

from compass.cost.shape import BatchView, RequestShape
from compass.cost.spec import MachineSpec
from compass.pricing.op.op_graph import JOINED, OpGraphBackend

#: One fork and join, as a probe on MI355X read it.
JOIN_S = 13.6e-6
LONG, SHORT = g(2, 4096, 4096), g(2, 1024, 4096)
REGION = {
    "seq": [
        {"par": [LONG, SHORT], "join": "max"},
        g(2, 64, 4096),
        {"par": [LONG, SHORT], "join": "resource_bound"},
    ]
}


def joined(seconds=JOIN_S):
    written = SPEC.echo()
    written["device"]["fork_join_s"] = seconds
    return MachineSpec.from_mapping(written)


def test_a_replayed_step_adds_one_fork_and_join_a_region():
    plain = by_name(backend(REGION).price(DECODE))
    cost = by_name(backend(REGION, machine=joined()).price(DECODE))

    assert cost.pop(JOINED) == pytest.approx(2 * JOIN_S)
    assert cost == pytest.approx(plain)


def test_an_eager_step_and_a_spec_without_the_field_add_none():
    eager = view((1, 900, True), (1, 300, True))

    assert JOINED not in by_name(backend(REGION, machine=joined()).price(eager))
    assert JOINED not in by_name(backend(REGION).price(DECODE))
    assert "no device.fork_join_s" in backend(REGION).describe()


def test_a_dp_prefill_s_drafter_replaying_its_group_s_width_adds_it_its_target_none():
    prefill = BatchView(
        (RequestShape(64, 64, False),), produces_output=True, draft_group_bs=4
    )

    cost = OpGraphBackend(joined(), backend(REGION).graph, kv="bf16", drafts=1)
    terms = by_name(cost.price(prefill))

    assert JOINED not in terms
    assert terms["draft " + JOINED] == pytest.approx(2 * JOIN_S)


def test_validate_accuracy_tallies_the_fork_and_join_apart_from_the_roofline(
    tmp_path,
):
    from test_validate_cost import _record, _steps

    from compass.cost.work import gemm, price
    from compass.tools.validate.cost import cost_accuracy

    # about the record's 20 ms a decode step, so none is set aside as warm
    big = g(4096, 4096, 4096)
    count = int(0.02 / price(gemm(4096, 4096, 4096), SPEC))
    body = {"repeat": big, "count": count, "index": "l0", "start": 0, "step": 1}
    region = {"seq": [*REGION["seq"], body]}
    graph = lambda phase, *_: region if phase == "decode" else None  # noqa: E731
    record = _record(tmp_path / "steps", _steps())

    plain = cost_accuracy(record, OpGraphBackend(SPEC, graph, kv="bf16"))
    report = cost_accuracy(record, OpGraphBackend(joined(), graph, kv="bf16"))

    # ten decode steps at rung 1, each replaying two regions
    assert report["methods"]["decode"] == {
        "analytical": pytest.approx(plain["methods"]["decode"]["analytical"]),
        "fork_join": pytest.approx(10 * 2 * JOIN_S),
    }
