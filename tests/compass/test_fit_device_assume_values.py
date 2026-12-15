# SPDX-License-Identifier: MIT
"""`compass fit device --assume-values`: a person's file of values for a
device never run, each with its source, stated over the readings
`--assume-from` carries. MI455X B0's, the 455 line's measurements, replace
the carried kernel floor and in-tray latency, add the hop between trays
(`interconnect.intra_domain`) and cap the bandwidth curve at the measured
read ceiling, every field still assumed and the entry's notes naming each
source; the spec composed from them prices a TP8 group on that hop and a TP4
one in the tray. A field no assumed entry holds, a value with no source, a
value the field table refuses, and the file without `--assume-from` are
refused, naming them.
"""

import json

import pytest
from test_artifact_invalidation import STANZA
from test_spec_domain_hop import DOMAIN, NBYTES, NODE, PEAK, legacy

from atom.compass import cli
from atom.compass.artifacts import ArtifactStore, Key, Kind
from atom.compass.backends.work import allreduce, parts
from atom.compass.fit import device
from atom.compass.fit.device import compose
from atom.compass.spec import SpecRefusal
from atom.compass.spec.layers import composed, datasheet


@pytest.fixture
def fit(monkeypatch, tmp_path):
    """`compass fit device ARGV` into one store, its readable copy."""
    monkeypatch.setattr(device, "roots_for", lambda m: STANZA.source_roots)

    def run(*argv):
        out = tmp_path / f"fit{len(list(tmp_path.glob('fit*')))}"
        store = ["--store", str(tmp_path / "store"), "--out", str(out)]
        cli.main(["fit", "device", *argv, *store])
        return json.loads((out / "platform_readings.json").read_text())

    return run


ASSUME = ("--device", "mi455x-b0", "--assume-from", "MI355X", "--ptl", "disabled")
FILE = json.loads((device.ASSUMED / "mi455x-b0.json").read_text())["values"]


def test_the_455_lines_b0_values_state_over_the_carried_readings(fit, tmp_path):
    carried = fit(*ASSUME)
    (tmp_path / "store").rename(tmp_path / "carried")
    entry = fit(*ASSUME, "--assume-values", "mi455x-b0")
    assert entry["key"] == carried["key"]
    for path in ("device.kernel_floor_s", f"{NODE}.link_latency_s"):
        assert entry[path] == FILE[path]["value"] != carried[path]
    for path in (f"{DOMAIN}.link_latency_s", f"{DOMAIN}.derate"):
        assert entry[path] == FILE[path]["value"]
    assert f"{DOMAIN}.link_latency_s" not in carried
    ratios = "device.memory.bandwidth_derate_curve"
    cap = FILE[ratios]["cap"]
    assert entry[ratios] == [[s, min(r, cap)] for s, r in carried[ratios]]
    assert max(r for _, r in carried[ratios]) > cap
    # Every other carried reading stands, and every field is assumed.
    kept = {p: v for p, v in carried.items() if p not in FILE and p != "provenance"}
    assert {p: entry[p] for p in kept} == kept
    origins = entry["provenance"]["origins"]
    assert set(origins) == {p for p in entry if p not in ("key", "token")} - {
        *device.READINGS_HEADER
    }
    assert {o["origin"] for o in origins.values()} == {"assumed"}
    notes = entry["provenance"]["notes"]
    assert all(path in notes and FILE[path]["source"] in notes for path in FILE)

    machine = compose("mi455x-b0", ArtifactStore(tmp_path / "store"), "disabled")
    assert machine.value(f"{DOMAIN}.link_bandwidth_bytes_per_s") == PEAK
    assert machine.origin(f"{DOMAIN}.link_latency_s") == {"origin": "assumed"}
    assert machine.value("device.memory.derate") == pytest.approx(cap)
    tp8 = parts(allreduce(8, NBYTES), machine)
    tp4 = parts(allreduce(4, NBYTES), machine)
    assert tp8["comm.latency"] == FILE[f"{DOMAIN}.link_latency_s"]["value"]
    assert tp4["comm.latency"] == FILE[f"{NODE}.link_latency_s"]["value"]

    # Without them B0's datasheet peak has no derate and is left out: every
    # collective rides the one link, as before.
    before = compose("mi455x-b0", ArtifactStore(tmp_path / "carried"), "disabled")
    assert not [p for p in before.values if p.startswith(DOMAIN)]
    work = allreduce(8, NBYTES)
    got = parts(work, before)
    assert (got["comm.latency"], got["comm.transfer"]) == legacy(work.comm[0], before)

    # A datasheet stating no peak for the hop composes a latency alone: refused.
    key = Key.of(Kind.PLATFORM_READINGS, **entry["key"])
    document = {k: v for k, v in entry.items() if k not in ("key", "token")}
    with pytest.raises(SpecRefusal, match=f"`{DOMAIN}.link_bandwidth_bytes_per_s`"):
        composed(datasheet("mi455x-a0"), key, document)


@pytest.mark.parametrize(
    ("values", "said"),
    [
        (
            {f"{DOMAIN}.link_bandwidth_bytes_per_s": {"value": 1e12, "source": "x"}},
            f"`{DOMAIN}.link_bandwidth_bytes_per_s` is no field an assumed readings",
        ),
        ({"device.kernel_floor_s": {"value": 1e-6}}, "states no `source`"),
        (
            {f"{DOMAIN}.derate": {"value": 1.5, "source": "x"}},
            f"`{DOMAIN}.derate` is 1.5, which is not a fraction in (0, 1]",
        ),
    ],
    ids=["datasheet-field", "no-source", "not-a-derate"],
)
def test_an_assumed_value_the_entry_cannot_hold_is_refused_naming_it(
    fit, tmp_path, values, said
):
    path = tmp_path / "assumed.json"
    path.write_text(json.dumps({"name": "test", "values": values}))
    with pytest.raises(SystemExit) as refused:
        fit(*ASSUME, "--assume-values", str(path))
    assert said in str(refused.value)
    assert not list((tmp_path / "store" / "platform_readings").glob("*/entry.json"))


def test_assumed_values_take_assume_from(fit):
    with pytest.raises(SystemExit) as refused:
        fit("--assume-values", "mi455x-b0", "some-record")
    assert "--assume-values states values over --assume-from's" in str(refused.value)
