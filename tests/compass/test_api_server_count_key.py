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

The decode side of the crs005 V4-Pro EP8 cell stands in for a server: its law
is the entry fitted at one worker; a copy keyed at four is the entry fitted at
four (`test_crs005_ep8_host_laws`).
"""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_capture_v4_pro import CONFIG as V4_PRO
from test_crs005_ep8_host_laws import (
    EP8,
    LAYOUT,
    SIDE,
    environment,  # noqa: F401 - its autouse clears the keyed variables
    side_config,
)
from test_crs005_mtp_host_laws import COMMON, ROLE, law, platform
from test_key_index_cache_dtype import served

from atom.compass import run as compass_run
from atom.compass.drive import identity as drive_identity
from atom.compass.run import (
    API_SERVER_COUNT,
    API_SERVERS_ATTR,
    API_SERVERS_ENV,
    api_server_count,
    api_server_count_of,
    host_key_of,
)
from atom.utils import compass_loop


@pytest.fixture(autouse=True)
def no_count(monkeypatch):
    monkeypatch.delenv(API_SERVERS_ENV, raising=False)
    yield
    compass_loop.set_api_servers(1)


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
    import os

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
    engine = tmp_path / "dp0.engine.json"
    engine.write_text("{}")
    monkeypatch.setattr(drive_identity, "keyed_of", lambda e: {})
    argv = [
        "compass",
        "record",
        "--out",
        "o",
        "--",
        "--model",
        "/m",
        "--api-server-count",
        "4",
    ]
    got = drive_identity.identity(engine, "/nonexistent-model", argv)
    assert got["host_key"][API_SERVER_COUNT] == 4
    got = drive_identity.identity(engine, "/nonexistent-model", argv[:-2])
    assert API_SERVER_COUNT not in got["host_key"]


def _at(host: dict, n: int) -> dict:
    """`host`, as if fitted at `n` front-end workers."""
    host = copy.deepcopy(host)
    host["key"][API_SERVER_COUNT] = n
    return host


def test_a_server_at_four_refuses_laws_fitted_at_one_and_takes_those_at_four(
    tmp_path, monkeypatch
):
    """The decode server's engines, at four workers (as the API server
    exported), refuse the entry fitted at one, naming the count; the same
    entry keyed at four passes. A run at one refuses that one."""
    config = side_config(tmp_path, monkeypatch, "decode")
    delattr(config, API_SERVERS_ATTR)  # as an engine's own config holds none
    one = law(EP8.format("decode"))["host"]
    compass_run.refuse_unfitted_host(one, config, platform())
    monkeypatch.setenv(API_SERVERS_ENV, "4")
    with pytest.raises(ValueError, match=API_SERVER_COUNT):
        compass_run.refuse_unfitted_host(one, config, platform())
    compass_run.refuse_unfitted_host(_at(one, 4), config, platform())
    monkeypatch.delenv(API_SERVERS_ENV)
    with pytest.raises(ValueError, match=API_SERVER_COUNT):
        compass_run.refuse_unfitted_host(_at(one, 4), config, platform())


def test_a_run_file_s_host_laws_at_both_counts_give_each_server_its_own(
    tmp_path, monkeypatch
):
    config = side_config(tmp_path, monkeypatch, "decode")
    delattr(config, API_SERVERS_ATTR)  # as an engine's own config holds none
    one = law(EP8.format("decode"))["host"]
    four = _at(one, 4)
    run = {"host": [one, four]}
    compass_run.pick_fitted(run, "host", config)
    assert run["host"] == one
    monkeypatch.setenv(API_SERVERS_ENV, "4")
    run = {"host": [one, four]}
    compass_run.pick_fitted(run, "host", config)
    assert run["host"] == four


def test_a_drive_side_config_states_its_arguments_count(tmp_path, monkeypatch):
    """`compass run --check` and law reuse build the server's config from
    ATOM's arguments, with no API server to export the count: the config
    states it, and the host-law check reads it there."""
    import json as _json

    side = "decode"
    config = side_config(tmp_path, monkeypatch, side)  # the host CPU, the hash
    transfer = _json.dumps({"kv_role": ROLE[side], "kv_connector": "mooncake"})
    args = [
        *f"{COMMON} {LAYOUT} {SIDE[side]}".split(),
        "--kv-transfer-config",
        transfer,
    ]
    four = served(
        tmp_path, monkeypatch, "gfx950", V4_PRO, *args, "--api-server-count", "4"
    )
    assert (
        getattr(config, API_SERVERS_ATTR) == 1 and getattr(four, API_SERVERS_ATTR) == 4
    )
    one = law(EP8.format(side))["host"]
    with pytest.raises(ValueError, match=API_SERVER_COUNT):
        compass_run.refuse_unfitted_host(one, four, platform())
    compass_run.refuse_unfitted_host(_at(one, 4), four, platform())
