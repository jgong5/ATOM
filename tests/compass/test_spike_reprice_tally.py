# SPDX-License-Identifier: MIT
"""The op-level spike's `reprice.py` tally (#5075): the platform constant, a
replayed region's fork and join (#5980's ``par.fork_join``), has a column
of its own, ``fork_join`` as `validate accuracy` names it, and is out of the
roofline's share; the gates table writes both shares."""

import importlib.util
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from compass.cost.provenance import Method

REPRICE = Path(__file__).resolve().parents[2] / "spike/dsv41_op_level/reprice.py"


def _reprice():
    spec = importlib.util.spec_from_file_location("reprice", REPRICE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _term(name, seconds, method, source):
    held = SimpleNamespace(method=method, validated=True, source=source)
    return SimpleNamespace(name=name, seconds=seconds, provenance=held)


def test_the_fork_join_constant_is_its_own_column_out_of_the_roofline_share():
    reprice = _reprice()
    seconds = defaultdict(float)
    reprice.tally(
        [
            _term("op.fused_moe_.price_list", 0.900, Method.MEASURED, "price-list"),
            _term("op.rmsnorm", 0.025, Method.ANALYTICAL, "roofline"),
            _term("par.fork_join", 0.060, Method.DECLARED, "spec"),
            _term("draft.par.fork_join", 0.015, Method.DECLARED, "spec"),
        ],
        seconds,
    )
    methods = reprice.share(seconds)
    assert methods["fork_join"] == pytest.approx(0.075)
    assert "declared" not in methods  # its method's column holds none of it
    assert methods["roofline_share"] == pytest.approx(0.025)
    assert methods["fork_join_share"] == pytest.approx(0.075)
    assert methods["price_list_s"] == pytest.approx(0.900)

    gate = {"steps": 1, "total_error": 0.0, "mismatched": 0, "methods": methods}
    result = {"record": "r", "gates": {"decode target": gate}, "refused": {}}
    header, row = reprice.table("c8", result).splitlines()[1:3]
    assert "roofline share | platform constant" in header
    assert "| 2.50% | 7.50% |" in row
