# SPDX-License-Identifier: MIT
"""A budget space's ``margins`` (`space.expand`, `compass advice`): each a
margin `bounds.MARGINS` names, at least its value. A narrower one, another
name, a roofline margin of 1 and ``margins`` outside a budget space are
refused by name. A wider one bounds each cell, the roofline's lowers each
pair lacking a law, and each cell's lines print it with the space as its
source; a rerun changing only ``margins`` plans each cell again from OUT's
outcomes, checking and starting nothing and simulating only what its rounds
add.

The space and its stubs are `test_advice_budget`'s: 3 GPUs on one node, TP1
and TP2 with readings, each point's TTFT p90 its shape's multiple of `TTFT`.
Each test states its own margins in `bounds.MARGINS`."""

import json
import shutil

import pytest
import test_advice_sizing
from test_advice_budget import advise, budgeted, cell_lines  # noqa: F401
from test_advice_calibrating import _config
from test_advice_cell import AIPERF, _margins
from test_advice_check import starts, stubbed  # noqa: F401
from test_advice_check_layouts import budget_space, resolving  # noqa: F401
from test_advice_roofline import walked  # noqa: F401
from test_advice_sizing import C, sizing  # noqa: F401

from compass.engines.atom import run as compass_run
from compass.tools.advice import bounds, results, space

#: The margins the refusals are judged against.
STATED = _margins(closed=0.1, estimate=0.2, stability=0.3)


@pytest.mark.parametrize(
    "margins, named",
    [
        (
            {"stability": 0.25},
            (
                "margins.stability is 0.25, narrower than the code's 0.3 (a test): a "
                "space only widens a margin"
            ),
        ),
        (
            {"tail": 1.0},
            (
                "margins: unknown field 'tail'; the fields are closed-loop, estimate, "
                "stability, roofline"
            ),
        ),
        ({"roofline": 1}, "margins.roofline takes a number below 1"),
        ({"estimate": "0.5"}, "margins.estimate takes a number"),
    ],
    ids=["narrower", "another", "roofline-1", "not-a-number"],
)
def test_a_narrower_or_unknown_margin_is_refused_by_name(
    tmp_path, monkeypatch, margins, named
):
    monkeypatch.setattr(bounds, "MARGINS", STATED)
    budget_space(tmp_path, margins=margins)

    with pytest.raises(ValueError) as refused:
        space.expand(tmp_path / "space.json")

    assert named in str(refused.value)


def test_margins_at_least_the_code_s_expand_and_none_outside_a_budget_space(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(bounds, "MARGINS", STATED)
    stated = {"stability": 0.3, "roofline": 0.5}
    given = budget_space(tmp_path, margins=stated)

    assert space.expand(tmp_path / "space.json")["margins"] == stated
    budget_space(tmp_path)
    assert space.expand(tmp_path / "space.json")["margins"] == {}
    del given["budget"]
    single = {"slo": {"max_ttft_p90_s": 1}, "dimensions": {"tp": {"one": {}}}}
    (tmp_path / "space.json").write_text(json.dumps(given | single))
    with pytest.raises(ValueError, match="unknown field 'margins'"):
        space.expand(tmp_path / "space.json")


def rerun(tmp_path, budgeted, resolving, capsys, **wider) -> tuple:  # noqa: F811
    """`advise` at TTFT p90 at most 2.5 times `TTFT`, the cell's record; then
    again with `wider` margins, nothing started, resolved or checked again:
    the cell's record, its lines, and the points the rerun simulated."""
    advise(tmp_path, 2.5)
    sizes = tmp_path / "out" / results.SIZING
    before, ran = json.loads(sizes.read_text())[f"c{C}"], len(budgeted["ran"])
    started, resolved = len(starts(tmp_path)), len(resolving.resolved)
    capsys.readouterr()

    advise(tmp_path, 2.5, margins=wider)

    printed = capsys.readouterr().out
    assert (
        "only in its SLO or its margins: its results again, nothing checked, each "
        "cell's rounds planned again"
    ) in printed
    assert len(starts(tmp_path)) == started and len(resolving.resolved) == resolved
    after = json.loads(sizes.read_text())[f"c{C}"]
    return before, after, cell_lines(printed), [r for r in budgeted["ran"][ran:] if r]


def widened(tmp_path, name: str, value: float) -> str:
    """The line of margin `name` widened by the space to `value` from 0, its
    client kept."""
    at = (tmp_path / "space.json").resolve()
    client = "no client" if name == "roofline" else f"client aiperf {AIPERF}"
    return (
        f"  {name} {value:g}: worst stated, a test; {at} widens it from 0; a test;"
        f" {client}"
    )


def test_a_wider_stability_margin_reruns_its_cell_simulating_nothing_again(
    tmp_path, budgeted, resolving, monkeypatch, capsys  # noqa: F811
):
    """Margins 0. At 3,000 blocks a rank each deployment's prefill working set
    binds past 1 + s, so the cell's frontier ran 2P1D, at 1.92, and 1P1D. At
    s 1, 2P1D alone is within 1 + s: level 3's walk takes it, simulated
    already."""
    rank = test_advice_sizing.rank
    monkeypatch.setattr(
        test_advice_sizing, "rank", lambda *a, **k: rank(*a, **k | {"blocks": 3000})
    )

    before, after, said, ran = rerun(
        tmp_path, budgeted, resolving, capsys, stability=1.0
    )

    assert before["levels"] == [] and len(before["simulated"]) == 2
    assert after["levels"] == [3] and ran == []
    assert after["rounds"] == [
        [["TP1-TP1-2p1d-c8", "level 3, N*, the estimate's three"]]
    ]
    assert {o["why"] for o in after["not_simulated"]} == {
        "past 1 + s, 2.00: prefill working set 3.70"
    }
    assert said[0] == f"cell c{C} within 3 GPUs on 1 nodes: levels 3"
    assert widened(tmp_path, "stability", 1.0) in said
    assert after["margins"]["stability"]["value"] == 1.0


def test_wider_bounds_rerun_their_cell_simulating_only_what_its_rounds_add(
    tmp_path, budgeted, resolving, capsys  # noqa: F811
):
    """Margins 0: 2P1D's B* skips levels 2 and 3 by their closed-loop bounds
    and passes both its own. At a closed-loop margin of 10 and an estimate's
    of 2 no bound is at most B*: a second round takes level 3's other two."""
    wider = {"closed-loop": 10.0, "estimate": 2.0}

    before, after, said, ran = rerun(tmp_path, budgeted, resolving, capsys, **wider)

    assert after["rounds"][0] == before["rounds"][0]
    (second,) = after["rounds"][1:]
    assert ran == [[p for p, _ in second]]
    assert {p for p, _ in second} == {o["point"] for o in before["not_simulated"]}
    assert before["skipped_levels"] and before["violations"]
    assert after["skipped_levels"] == after["violations"] == []
    at = said.index("the margins in force:")
    assert said[at + 1 : at + 5] == [
        widened(tmp_path, "closed-loop", 10.0),
        widened(tmp_path, "estimate", 2.0),
        f"  stability 0: worst stated, a test; a test; client aiperf {AIPERF}",
        "  roofline 0: worst stated, a test; a test; no client",
    ]


def test_a_wider_roofline_margin_lowers_and_bounds_each_pair_lacking_a_law(
    tmp_path, budgeted, capsys  # noqa: F811
):
    """No law under step linear laws: each pair lacks one, sized from the
    step-roofline search's start of it, its prices lowered at the space's
    roofline margin, 0.5, and bounded at its closed-loop margin, 1; a
    step-roofline search at other margins refused."""
    wider = {"roofline": 0.5, "closed-loop": 1.0}
    given = {"calibration_config": _config(tmp_path), "margins": wider}
    advise(tmp_path, 2.5, out="roof", **given)
    shutil.rmtree(tmp_path / "records")
    roofline = ("--roofline", str(tmp_path / "roof"))
    advise(tmp_path, 2.5, *roofline, backend=compass_run.STEP_LINEAR, **given)

    lowered = json.loads((tmp_path / "out" / results.SIZING).read_text())[f"c{C}"]
    roof = json.loads((tmp_path / "roof" / results.SIZING).read_text())[f"c{C}"]
    assert set(lowered["lacking_pairs"]) == {"TP1-TP1", "TP1-TP2", "TP2-TP1"}
    for pair, one in lowered["lacking_pairs"].items():
        mu, was = one["inputs"]["mu"], roof["pairs"][pair]["inputs"]["mu"]
        assert mu["value"] == pytest.approx(2 * was["value"])
        assert mu["source"].endswith(", lowered by the roofline's margin 0.5")
    assert {one["state"] for one in lowered["lacking"]} == {"open"}
    for one in lowered["lacking"]:
        pair, shape = one["point"].rsplit("-", 2)[:2]
        held = lowered["lacking_pairs"][pair]
        gpus = next(r["gpus"] for r in held["rows"] if r["deployment"] == shape.upper())
        z, isl, osl = (held["inputs"][k]["value"] for k in ("Z", "ISL", "OSL"))
        assert one["closed-loop"] == pytest.approx(2 * C * (isl + osl) / (z * gpus))
    # ROOF_OUT's search is the same space's: its margins too.
    given["margins"] = wider | {"roofline": 0.6}
    with pytest.raises(SystemExit, match="differs from .* in margins, not in its"):
        advise(tmp_path, 2.5, *roofline, backend=compass_run.STEP_LINEAR, **given)
