# SPDX-License-Identifier: MIT
"""The host key states ``--api-server-count`` above one, so a run at N refuses
host laws fitted at another N and never borrows them.

Above one front-end worker a server's hops run through the hub and its loops
each take a share of the requests (`atom.utils.compass_loop.Lanes`), so its host
laws are another entry. The count reaches the key three ways: the API server's
``main`` exports it for the engines it starts (`run._take_api_servers`), whose
runner writes or checks the key; a drive-side config built from ATOM's
arguments states it (`bench.measure.atom_config`); and run.json's identity
reads it off the command line. A count of one states nothing, so every key
written before stays as it was.

The decode side of the crs005 V4-Pro EP8 cell's checked-in law stands in for
the entry fitted at one worker, a copy keyed at four for the entry fitted at
four. The server's engine config is the law's own (`step_grid.keyed` stands
in), so no ATOM config is built: no kernel module is imported.
"""

import copy
import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from atom.compass import run as compass_run
from atom.compass.artifacts import machine_platform
from atom.compass.backends.json_file import read_json
from atom.compass.backends.launch_features import GRAPHS
from atom.compass.drive import identity as drive_identity
from atom.compass.run import (
    API_SERVER_COUNT,
    API_SERVERS_ATTR,
    API_SERVERS_ENV,
    api_server_count,
    api_server_count_of,
    host_key_of,
    step_grid,
)
from atom.compass.spec import MachineSpec
from atom.utils import compass_loop

HERE = Path(__file__).resolve().parent
LAW = (
    HERE.parents[1]
    / "scripts/compass/laws/deepseek-v4-pro-dpa8-ep8-mi355x-crs005-decode.json.xz"
)
MACHINE = HERE / "machines" / "mi355x-crs005.json"
#: The config.json the law's model digest names (`test_capture_v4_pro`).
MODEL_CONFIG = HERE / "deepseek_v4_pro_config.json"


@pytest.fixture(autouse=True)
def no_count(monkeypatch):
    monkeypatch.delenv(API_SERVERS_ENV, raising=False)
    yield
    compass_loop.set_api_servers(1)


def platform() -> dict:
    return machine_platform(MachineSpec.from_mapping(json.loads(MACHINE.read_text())))


@pytest.fixture
def server(tmp_path, monkeypatch):
    """The decode server of the law's cell: its model directory, and the law's
    engine config as `step_grid.keyed` reads its config; the law's host entry."""
    host = read_json(LAW)["host"]
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_bytes(MODEL_CONFIG.read_bytes())
    engine = {k: v for k, v in host["key"]["engine"].items() if k != GRAPHS}
    monkeypatch.setattr(step_grid, "keyed", lambda config: dict(engine))
    return SimpleNamespace(model=str(model)), host


def _at(host: dict, n: int) -> dict:
    """`host`, as if fitted at `n` front-end workers."""
    host = copy.deepcopy(host)
    host["key"][API_SERVER_COUNT] = n
    return host


def test_a_count_of_one_states_nothing_and_above_one_its_count():
    assert API_SERVER_COUNT not in host_key_of("/nonexistent-model", {})
    assert API_SERVER_COUNT not in host_key_of("/nonexistent-model", {}, 1)
    assert host_key_of("/nonexistent-model", {}, 4)[API_SERVER_COUNT] == 4


def test_the_count_is_the_config_s_then_the_api_server_s_then_one(monkeypatch):
    assert api_server_count() == 1
    monkeypatch.setenv(API_SERVERS_ENV, "4")
    assert api_server_count() == 4 == api_server_count(SimpleNamespace())
    assert api_server_count(SimpleNamespace(**{API_SERVERS_ATTR: 2})) == 2


@pytest.mark.parametrize(
    "args, n",
    [
        (["--model", "m"], 1),
        (["--model", "m", "--api-server-count", "4"], 4),
        (["--api-server-count=8", "-tp", "8"], 8),
    ],
)
def test_atom_s_arguments_state_their_count(args, n):
    assert api_server_count_of(args) == n


@pytest.mark.parametrize("simulated", [False, True], ids=["real", "simulated"])
def test_the_api_server_exports_its_count_for_its_engines(
    monkeypatch, tmp_path, simulated
):
    """Read off ``main``'s frame before the engines start: exported for them
    on any run; a simulated run's process then serves the workers itself."""
    if simulated:
        path = tmp_path / "run.json"
        path.write_text(json.dumps({"bound_s": 1.0}))
        monkeypatch.setenv(compass_run.ENV, str(path))

    def main(n):
        args = SimpleNamespace(api_server_count=n)
        compass_run._take_api_servers(simulated, (Path(__file__), "main"))
        return args

    assert main(4).api_server_count == (1 if simulated else 4)
    assert os.environ[API_SERVERS_ENV] == "4"
    assert compass_loop.api_servers() == (4 if simulated else 1)
    main(1)
    assert API_SERVERS_ENV not in os.environ


def test_run_json_s_identity_states_the_command_s_count(tmp_path, monkeypatch):
    monkeypatch.setattr(
        drive_identity, "git_tree_root", lambda *a: SimpleNamespace(as_json=dict)
    )
    monkeypatch.setattr(drive_identity, "_device", lambda gpus: [])
    monkeypatch.setattr(drive_identity, "_ptl", lambda gpus: None)
    monkeypatch.setattr(drive_identity, "_stack", dict)
    monkeypatch.setattr(drive_identity, "keyed_of", lambda e: {})
    engine = tmp_path / "dp0.engine.json"
    engine.write_text("{}")
    argv = ["compass", "record", "--out", "o", "--", "--model", "/m"]
    got = drive_identity.identity(
        engine, "/nonexistent-model", argv + ["--api-server-count", "4"]
    )
    assert got["host_key"][API_SERVER_COUNT] == 4
    got = drive_identity.identity(engine, "/nonexistent-model", argv)
    assert API_SERVER_COUNT not in got["host_key"]


def test_a_server_at_four_refuses_laws_fitted_at_one_and_takes_those_at_four(
    server, monkeypatch
):
    """The decode server's engines, at four workers (as the API server
    exported), refuse the entry fitted at one, naming the count; the same
    entry keyed at four passes. A run at one refuses that one."""
    config, one = server
    compass_run.refuse_unfitted_host(one, config, platform())
    monkeypatch.setenv(API_SERVERS_ENV, "4")
    with pytest.raises(ValueError, match=API_SERVER_COUNT):
        compass_run.refuse_unfitted_host(one, config, platform())
    compass_run.refuse_unfitted_host(_at(one, 4), config, platform())
    monkeypatch.delenv(API_SERVERS_ENV)
    with pytest.raises(ValueError, match=API_SERVER_COUNT):
        compass_run.refuse_unfitted_host(_at(one, 4), config, platform())


def test_a_run_file_s_host_laws_at_both_counts_give_each_server_its_own(
    server, monkeypatch
):
    config, one = server
    four = _at(one, 4)
    run = {"host": [one, four]}
    compass_run.pick_fitted(run, "host", config)
    assert run["host"] == one
    monkeypatch.setenv(API_SERVERS_ENV, "4")
    run = {"host": [one, four]}
    compass_run.pick_fitted(run, "host", config)
    assert run["host"] == four


@dataclasses.dataclass
class _Config:
    """Stands in for ATOM's `Config`, which `atom_config` builds by its fields."""

    model: str
    enable_dp_attention: bool = False


def test_a_drive_side_config_states_its_arguments_count(server, monkeypatch):
    """`compass run --check` and law reuse build the server's config from
    ATOM's arguments, with no API server to export the count: the config
    states it, and the host-law check reads it there."""
    import atom.config
    from atom.compass.bench import measure

    monkeypatch.setattr(atom.config, "Config", _Config)
    config, one = server
    built = measure.atom_config(["--model", config.model], server=True)
    assert getattr(built, API_SERVERS_ATTR) == 1
    args = ["--model", config.model, "--api-server-count", "4"]
    four = measure.atom_config(args, server=True)
    assert getattr(four, API_SERVERS_ATTR) == 4
    with pytest.raises(ValueError, match=API_SERVER_COUNT):
        compass_run.refuse_unfitted_host(one, four, platform())
    compass_run.refuse_unfitted_host(_at(one, 4), four, platform())
