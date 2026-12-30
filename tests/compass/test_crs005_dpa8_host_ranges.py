# SPDX-License-Identifier: MIT
"""The crs005 DeepSeek-V4-Pro DPA8 laws' host terms price what #3498's
configuration (1P1D DPA8, prefix caching on, concurrency 256 over cc-traces 0
to 255) brings each side, as a simulated run of it read them (#3666): its
HTTP intakes of request bodies below and above the bytes #3525's records
spanned lie inside the laws' bytes, charged and not extrapolated, and the
decode side's tokenizer decodes of 0 and 20 tokens are charged, not refused.

The intakes go through the frontend's HTTP channel and the decodes through
its decode wrapper, each under the law's own term.
"""

import json
from pathlib import Path

import pytest
from test_compass_event_loop import run  # noqa: F401
from test_intake_hull_extrap import _served

from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.loop import wrap_decode
from compass.core.runtime import LPRuntime
from compass.cost.json_file import read_json
from compass.engines.atom import run as compass_run
from compass.engines.atom.topology import single_engine_table

LAWS = Path(__file__).resolve().parents[2] / "scripts" / "compass" / "laws"
LAW = "deepseek-v4-pro-dpa8-mi355x-crs005-{}.json.xz"
#: Per side, the smallest and the largest body #3666's run refused that the
#: record of the configuration the laws were refitted on also spans.
BODIES = {"prefill": (1524, 971151), "decode": (828465, 2198117)}
#: The decode side's decodes #3666's run refused: fewer and more tokens than
#: #3525's records decoded.
DECODES = (0, 20)


def host(side: str) -> dict:
    return read_json(LAWS / LAW.format(side))["host"]


@pytest.mark.parametrize("side", sorted(BODIES))
def test_each_side_takes_in_the_configurations_bodies_inside_its_bytes(
    run, monkeypatch, tmp_path, side  # noqa: F811
):
    path = tmp_path / "run.json"
    entry = {"http_intake": host(side)["http_intake"]}
    path.write_text(json.dumps({"bound_s": 600.0, "host": entry}))
    monkeypatch.setenv(compass_run.ENV, str(path))
    monkeypatch.setattr(compass_run, "_extrapolated_intakes", extrapolated := [])

    _served(run, monkeypatch, dict(enumerate(BODIES[side])))

    assert extrapolated == []


def test_the_decode_side_charges_its_decodes_unrefused(monkeypatch):
    table = single_engine_table(admission_s=0.54e-3, ipc_s=1e-3, stream_s=2e-3)
    frontend = LPRuntime(LpId("frontend"), table, None)
    monkeypatch.setattr(clock, "_installed", frontend)
    rate = host("decode")["tokenizer"]["decode"]
    decode = wrap_decode(lambda ids: "x" * len(ids), rate)

    for n in DECODES:
        decode(list(range(n)))

    assert frontend.refusals == []
