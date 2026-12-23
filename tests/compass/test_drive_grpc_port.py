# SPDX-License-Identifier: MIT
"""The driver owns a server's gRPC port as it owns its other ports: `serve`
serves ATOM's gRPC service on a drawn port, or on the one it is given, and
``server.json`` names it as ``grpc_url``; ATOM's own ``--grpc-port`` refuses;
`compass record --grpc-port [P]` asks for it, and refuses
``ATOM_GRPC_DECODE_KV_OUTPUT=1``. The planted server is `test_drive_serve.py`'s.
"""

import json
import re
import sys

import pytest
from test_drive_serve import ARGS, _seen, planted  # noqa: F401 - the fixture

from compass.cost.records import READY_FILE
from compass.engines.atom.drive import record, serve
from compass.tools import cli

DECODE_KV_OUTPUT = "ATOM_GRPC_DECODE_KV_OUTPUT"


def _assigned(seen) -> dict:
    """The flags the driver put after ATOM's arguments, with their values."""
    argv = seen["argv"]
    return dict(zip(argv[2 + len(ARGS) :: 2], argv[3 + len(ARGS) :: 2]))


def test_a_server_serving_grpc_on_a_drawn_port_names_it_in_server_json(
    planted, monkeypatch  # noqa: F811
):
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    out = planted / "out"
    serve.serve(ARGS, out, (7,), grpc=serve.GRPC_PORT_ANY)
    assigned = _assigned(_seen(planted))
    assert assigned.keys() == {"--host", "--server-port", "--port", "--grpc-port"}
    port = int(assigned["--grpc-port"])
    ports = {int(assigned["--server-port"]), int(assigned["--port"]), port}
    assert len(ports) == 3 and port in serve.below_ephemeral(serve.SERVE_PORTS)
    ready = json.loads((out / READY_FILE).read_text())
    assert ready["grpc_url"] == f"grpc://127.0.0.1:{port}"
    assert ready["url"] == f"http://127.0.0.1:{assigned['--server-port']}"


def test_a_server_serving_grpc_on_a_given_port_names_it(
    planted, monkeypatch  # noqa: F811
):
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    out = planted / "out"
    serve.serve(ARGS, out, (7,), grpc=24150)
    assert _assigned(_seen(planted))["--grpc-port"] == "24150"
    assert json.loads((out / READY_FILE).read_text())["grpc_url"] == (
        "grpc://127.0.0.1:24150"
    )


def test_a_server_serving_no_grpc_is_handed_no_grpc_port(
    planted, monkeypatch  # noqa: F811
):
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    out = planted / "out"
    serve.serve(ARGS, out, (7,))
    assert "--grpc-port" not in _seen(planted)["argv"]
    assert "grpc_url" not in json.loads((out / READY_FILE).read_text())


@pytest.mark.parametrize(
    "flag", [["--grpc-port", "24150"], ["--grpc_port=24150"], ["--grpc", "24150"]]
)
def test_atom_s_own_grpc_port_refuses_before_the_server_starts(
    planted, monkeypatch, flag  # noqa: F811
):
    monkeypatch.setenv("PLANTED_EXIT", "early:0")
    with pytest.raises(serve.ServeError, match=f"^{re.escape(flag[0])} .*driver owns"):
        serve.serve([*ARGS, *flag], planted / "out", (7,))
    assert not (planted / "argv.json").exists()


class Served(Exception):
    """What the replaced `serve.serve` raises once it has its arguments."""


@pytest.fixture
def served(monkeypatch):
    """The keywords each call of `serve.serve`, replaced, was given."""
    calls = []

    def stand_in(atom_args, *_, **kwargs):
        calls.append(kwargs)
        raise Served

    monkeypatch.setattr(serve, "serve", stand_in)
    monkeypatch.delenv(DECODE_KV_OUTPUT, raising=False)
    return calls


@pytest.mark.parametrize(
    "ours, grpc",
    [
        ([], None),
        (["--grpc-port"], serve.GRPC_PORT_ANY),
        (["--grpc-port", "24150"], 24150),
    ],
)
def test_compass_record_asks_its_server_for_the_grpc_port_it_takes(
    tmp_path, served, ours, grpc
):
    argv = ["--gpu", "7", *ours, "--out", str(tmp_path / "out")]
    with pytest.raises(Served):
        record.main([*argv, "--", "--model", "m"])
    assert served[0]["grpc"] == grpc


@pytest.mark.parametrize("value, refused", [("1", True), ("0", False)])
def test_decode_kv_output_refuses_before_a_server_starts(
    tmp_path, served, monkeypatch, value, refused
):
    monkeypatch.setenv(DECODE_KV_OUTPUT, value)
    argv = ["--gpu", "7", "--grpc-port", "--out", str(tmp_path / "out")]
    argv += ["--", "--model", "m"]
    if not refused:
        with pytest.raises(Served):
            record.main(argv)
        return
    with pytest.raises(ValueError, match=f"^{DECODE_KV_OUTPUT}=1 is set"):
        record.main(argv)
    assert served == []


def test_the_record_command_names_the_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "SERVER", (sys.executable, "-c", "pass"))
    monkeypatch.setenv(DECODE_KV_OUTPUT, "1")
    out = tmp_path / "out"
    argv = ["record", "--gpu", "7", "--grpc-port", "--out", str(out)]
    with pytest.raises(SystemExit, match=f"^compass record: {DECODE_KV_OUTPUT}=1"):
        cli.main([*argv, "--", "--model", "m"])
    assert not out.exists()
