# SPDX-License-Identifier: MIT
"""`scripts/compass/pair/`: a side pair's params and its pair.json. `write_pair.py` on a synthetic calibration laid out
as `dsv41.json` names it writes the `pairs/` entry the reuse check finds by its laws' tokens, under run switches a
search sets as they stand; `fit_loop.py` reads its intake term from the host laws it is given. CPU only, synthetic
fixtures."""

import json
import shutil
from pathlib import Path

import pytest
from test_pair_tools import HEAD, R3KPSC_INTAKE, entry, loop_record, pair_config, py

from compass.core import loop as compass_loop
from compass.cost.artifacts import ArtifactStore, Key, Kind
from compass.cost.artifacts.keys import KEY_FIELDS, LAYOUT, SWITCHES
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import reuse

PAIR = Path(__file__).resolve().parents[2] / "scripts" / "compass" / "pair"
CONFIG = json.loads((PAIR / "dsv41.json").read_text())


def law_key(kind: Kind, i: int) -> Key:
    """A key of `kind` as the store keys one, its values made up, told apart by `i`."""
    made = {
        f: True if f in SWITCHES else 1 if f in LAYOUT else f"v{i}"
        for f in KEY_FIELDS[kind]
    }
    return Key.of(kind, **made)


#: The four laws, each side's step linear law then its host laws, prefill first, and another step law.
LAWS = [
    law_key(kind, i)
    for i, kind in enumerate((Kind.STEP_LINEAR_LAW, Kind.HOST_LAWS) * 2)
]
OTHER = law_key(Kind.STEP_LINEAR_LAW, 9)
TOKENS = [key.token() for key in LAWS]
P_WAKE = {"probe_s": 0.0, "phase2_s": 0.0005, "phase2_per_token_s": 1e-8}


def concurrency(record: str, point: str) -> int:
    """A point's synthetic client concurrency: cN's N, `sd`'s 512, but 600 on caladdps, whose one point only the
    prefill side's contention run reads, and 64 elsewhere."""
    if record == "caladdps":
        return 600
    if point == "sd":
        return 512
    return (
        int(point[1:].split(":")[0]) if point[0] == "c" and point[1].isdigit() else 64
    )


def calibrated(tmp_path: Path) -> tuple[Path, Path]:
    """A calibration OUT holding every point of every record dsv41.json names, and its synthetic params; a store
    holding the four laws' entries."""
    out = tmp_path / "cell_x"
    for record, points in CONFIG["records"]["points"].items():
        (out / record / "real").mkdir(parents=True)
        for p in points:
            export = out / record / p["point"] / "artifacts" / "client_run.json"
            export.parent.mkdir(parents=True)
            load = concurrency(record, p["point"])
            export.write_text(
                json.dumps({"arguments": {"phases.profiling.concurrency": load}})
            )
    (out / "params").mkdir()
    (out / "params/admit.json").write_text(
        json.dumps(
            {
                "head_s_per_byte": 6e-9,
                "loop": {"response_s": 5e-4, "response_token_s": 6e-8},
            }
        )
    )
    (out / "params/aiperf_start.json").write_text(json.dumps({"gap_s": 1e-4}))
    (out / "params/p_wake.json").write_text(json.dumps(P_WAKE | {"fit": {}}))
    store = tmp_path / "store"
    for key in (
        *LAWS,
        OTHER,
    ):  # each entry restating its key, as key_from_token reads it
        place = ArtifactStore(store).directory_for(key)
        place.mkdir(parents=True)
        (place / "entry.json").write_text(
            json.dumps({"kind": key.kind.value, "key": key.values})
        )
    return out, store


def write_pair(out, store, *tokens, config=PAIR / "dsv41.json", check=True):
    words = (out, config, store, *(tokens or TOKENS))
    return py("write_pair.py", *words, check=check, env=HEAD)


def test_a_pair_json_from_synthetic_params(tmp_path, monkeypatch):
    out, store = calibrated(tmp_path)
    write_pair(out, store)
    path = store / "pairs" / "cell_x.json"
    got = json.loads(path.read_text())
    params = {
        "COMPASS_HTTP_ADMIT": str(out / "params/admit.json"),
        "COMPASS_HARNESS_AIPERF_START": str(out / "params/aiperf_start.json"),
        "COMPASS_P_WAKE": str(out / "params/p_wake.json"),
    }
    assert got == {
        "tokens": TOKENS,
        "run_switches": CONFIG["run_switches"] | params,
        "covered": {"prefill": 600, "decode": 512},
        "config": str(PAIR / "dsv41.json"),
        "records": {r: str(out / r) for r in ("addp", "cal", "caladdps", "hi")},
    }
    # the reuse check finds it by either side's step and host tokens, and no other pair
    held = ArtifactStore(store)
    assert reuse._pair(held, TOKENS[:2]) == reuse._pair(held, TOKENS[2:]) == str(path)
    assert reuse._pair(held, [OTHER.token(), TOKENS[1]]) is None
    # a run under its switches as they stand reads each params file where it names it
    for k, v in got["run_switches"].items():
        monkeypatch.setenv(k, v)
    assert compass_run.p_wake() == P_WAKE
    assert compass_loop.http_admit()["head_s_per_byte"] == 6e-9
    write_pair(out, store)  # a rerun writes the same pair again


def _swapped(out, store, config):
    return [TOKENS[1], TOKENS[0], *TOKENS[2:]], config


def _sets_a_params_switch(out, store, config):
    held = json.loads(config.read_text())
    held["run_switches"]["COMPASS_P_WAKE"] = "dsv41_cal1"
    config.write_text(json.dumps(held))
    return TOKENS, config


def _lacks_p_wake(out, store, config):
    (out / "params/p_wake.json").unlink()
    return TOKENS, config


def _another_pair_there(out, store, config):
    write_pair(out, store)
    return [OTHER.token(), *TOKENS[1:]], config


def _renamed(out, store, config):
    """The decode host laws' directory renamed by hand: it ends in a token its key does not have."""
    place = ArtifactStore(store).directory_for(LAWS[3])
    token = TOKENS[3][:-1] + ("0" if TOKENS[3][-1] != "0" else "1")
    place.rename(place.with_name(place.name[:-12] + token))
    return [*TOKENS[:3], token], config


def _misspelled_switch(out, store, config):
    held = json.loads(config.read_text())
    held["run_switches"]["COMPASS_NIC_MODLE"] = "1"
    config.write_text(json.dumps(held))
    return TOKENS, config


def _no_concurrency(out, store, config):
    (out / "cal/sd/artifacts/client_run.json").write_text("{}")
    return TOKENS, config


@pytest.mark.parametrize(
    "case, why",
    [
        (_swapped, f"{TOKENS[1]} names no step_linear_law entry"),
        (_renamed, "names no host_laws entry"),
        (_misspelled_switch, "['COMPASS_NIC_MODLE'] are no run switches"),
        (_sets_a_params_switch, "which name the pair's params"),
        (_lacks_p_wake, "p_wake.json"),
        (_another_pair_there, "holds another pair"),
        (_no_concurrency, "states no phases.profiling.concurrency"),
    ],
)
def test_write_pair_refuses(tmp_path, case, why):
    out, store = calibrated(tmp_path)
    config = tmp_path / "pair.json"
    shutil.copy(PAIR / "dsv41.json", config)
    tokens, config = case(out, store, config)
    got = write_pair(out, store, *tokens, config=config, check=False)
    assert got.returncode and "refused: " in got.stderr and why in got.stderr


def test_fit_loop_reads_its_intake_term_from_the_host_laws(tmp_path):
    """Another intake term moves the response terms the r3kpsC one gives; host laws without one are refused."""
    out = tmp_path / "cal"
    loop_record(out, "cal", "c64:600", 3)
    loop_record(out, "hi", "c256:900", 4)
    config = pair_config(
        tmp_path / "pair.json",
        loop={"runs": {"cal": "c64:600", "hi": "c256:900"}, "window_s": 2},
    )
    got = {}
    for name, intake in (
        ("r3kpsC", R3KPSC_INTAKE),
        ("half", {k: v / 2 for k, v in R3KPSC_INTAKE.items()}),
    ):
        entry(tmp_path / name, {"http_intake": intake}, "/rec/cal")
        py("fit_loop.py", out, config, tmp_path / name)
        held = json.loads((out / "params/loop.json").read_text())
        got[name] = [
            held[k] for k in ("response_s", "response_token_s", "baseline_s_per_s")
        ]
    assert got["r3kpsC"][0] == pytest.approx(0.0005316048780768617, rel=1e-9)
    assert got["half"] != got["r3kpsC"]
    entry(tmp_path / "none", {"tokenizer": {}}, "/rec/cal")
    refused = py("fit_loop.py", out, config, tmp_path / "none", check=False)
    assert refused.returncode and "holds no http_intake" in refused.stderr


def test_dsv41_s_params_name_its_records_points():
    """Every point dsv41.json's params read is one of its records' points, and its run switches are each a name
    `compass.engines.atom.run` knows."""
    points = {
        r: {p["point"] for p in ps} for r, ps in CONFIG["records"]["points"].items()
    }
    params = CONFIG["params"]
    named = [
        (r, p)
        for f in ("admit", "aiperf_start")
        for r, ps in params[f]["runs"].items()
        for p in ps
    ]
    named += list(params["loop"]["runs"].items())
    assert all(p in points[r] for r, p in named) and set(
        params["p_wake"]["records"]
    ) <= set(points)
    assert set(CONFIG["run_switches"]) <= set(compass_run.RUN_SWITCHES)
