# SPDX-License-Identifier: MIT
"""A start in `compass advice`'s check that finds a port already in use: it
starts once more, drawing its ports again, its first attempt's directory and
log kept beside it; a second such start gives its candidate ``failed`` with
both lines, not ``refused``; any other failure refuses as before.

The budget space, its pairs and the start stub are `test_advice_check_starts`'s,
the server candidates `test_advice_check`'s. Each start first takes the next
port of the file ``STUB_PORTS`` names, binds it and listens, as a process of a
deployment binds a port drawn for it, all under a lock, so two starts handed
one port bind it in turn; ``0`` draws a fresh port. A bind refused raises
Python's own error into the start's ``decode.log`` and leaves, as `deploy.sh`
leaves on an instance's failed start; else the stub starts, the port held. A
start handed a port another start is handed after it holds it until that
other's bind has failed.
"""

import json
import os
import socket
import sys

import pytest
from test_advice_check import advise, stubbed  # noqa: F401
from test_advice_check_starts import PAIRS, checked, paired  # noqa: F401
from test_advice_reuse import law, law_file
from test_advice_roofline import walked  # noqa: F401  (a fixture)

from compass.engines.atom.advice import check
from compass.tools.advice.__main__ import _paired
from compass.tools.advice.check import state_lines
from tests.compass.held_ports import held_ports

CLASHING = """#!{python}
import fcntl, os, socket, sys, time, traceback
from pathlib import Path

argv = sys.argv[1:]
at = Path(argv[0] if argv[0] != "run" else argv[argv.index("--out") + 1])
ports, refused = Path(os.environ["STUB_PORTS"]), Path(os.environ["STUB_PORTS"] + ".refused")
held = socket.socket()
held.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # beside held_ports' holder
with ports.open("r+") as drawn:
    fcntl.flock(drawn, fcntl.LOCK_EX)
    port, *rest = drawn.read().split()
    drawn.seek(0)
    drawn.truncate()
    drawn.write(" ".join(rest))
    try:
        held.bind(("127.0.0.1", int(port)))
        held.listen()
    except OSError:
        at.mkdir(parents=True)
        (at / "decode.log").write_text(traceback.format_exc())
        refused.touch()
        sys.exit(f"deploy: the decode instance failed at start; see {{at}}/decode.log")
for _ in range(600 if port != "0" and port in rest else 0):
    if refused.exists():
        break
    time.sleep(0.1)
held.set_inheritable(True)
os.execv({stub!r}, [{stub!r}, *argv])
"""
IN_USE = "OSError: [Errno 98] Address already in use"


@pytest.fixture
def ports(tmp_path, stubbed, monkeypatch):  # noqa: F811
    """Each start behind `CLASHING`, taking its port from the file it
    returns."""
    clashing, held = tmp_path / "clashing", tmp_path / "ports"
    stub = str(tmp_path / "stub")
    clashing.write_text(CLASHING.format(python=sys.executable, stub=stub))
    clashing.chmod(0o755)
    monkeypatch.setattr(check, "COMPASS", clashing)
    monkeypatch.setattr(check, "DEPLOY", clashing)
    monkeypatch.setenv("STUB_PORTS", str(held))
    return held


def test_a_pair_handed_a_port_another_holds_starts_again_with_one_cpu_s_states(
    tmp_path, paired, ports, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0})
    ports.write_text("0 " * 2 * len(PAIRS))
    one = checked(tmp_path)
    paired.most = 0
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(4)))
    with held_ports(1) as [shared]:
        ports.write_text(f"{shared} {shared} " + "0 " * 2 * len(PAIRS))
        four = checked(tmp_path)

    assert paired.most == 2
    assert four == one
    assert {n: s["state"] for n, s in json.loads(four).items()} == {
        n: "refused" if n.startswith("TEP1") else "searchable" for n in PAIRS
    }
    starts = tmp_path / "out" / check.STARTS
    (log,) = starts.glob(f"*{check.CLASHED}.log")
    first = log.with_suffix("")
    assert first.name.removesuffix(f"-c8{check.CLASHED}") in PAIRS[:4]
    assert (first / "decode.log").read_text().splitlines()[-1] == IN_USE


def test_a_port_held_through_both_starts_fails_the_pair_with_both_lines(
    tmp_path, paired, ports, monkeypatch, capsys  # noqa: F811
):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0})
    with socket.create_server(("127.0.0.1", 0)) as held:
        port = held.getsockname()[1]
        ports.write_text(f"{port} {port} " + "0 " * len(PAIRS))
        found = json.loads(checked(tmp_path))
    out = tmp_path / "out"
    _paired(json.loads((out / check.LAYOUTS).read_text()), found, out)

    at = out / check.STARTS / f"{PAIRS[0]}-c8"
    line = f"deploy: the decode instance failed at start; see {at}/decode.log"
    why = [f"{line}; {IN_USE}"] * 2
    failed = {"state": "failed", "why": why, "made_by": [], "points": {}}
    assert found[PAIRS[0]] == failed
    assert {n: s["state"] for n, s in found.items()} == {PAIRS[0]: "failed"} | {
        n: "refused" if n.startswith("TEP1") else "searchable" for n in PAIRS[1:]
    }
    listed = json.loads((out / check.LAYOUTS).read_text())
    assert listed["pairs"][PAIRS[0]] == {"state": "failed", "why": why}
    assert state_lines(found[PAIRS[0]]) == [
        "  state: failed",
        *(f"    failed: {w}" for w in why),
    ]
    assert f"pair {PAIRS[0]}: failed: {'; '.join(why)}\n" in capsys.readouterr().out


def test_a_server_s_start_finding_its_port_held_twice_fails_its_candidate(
    tmp_path, stubbed, ports  # noqa: F811
):
    law_file(tmp_path, law(stubbed))
    with socket.create_server(("127.0.0.1", 0)) as held:
        ports.write_text(f"{held.getsockname()[1]} " * 2)
        found = advise(tmp_path, {"d": {}})

    at = tmp_path / "out" / check.STARTS / "d-c1"
    line = f"deploy: the decode instance failed at start; see {at}/decode.log"
    assert found["d"]["state"] == "failed"
    assert found["d"]["why"] == [f"{line}; {IN_USE}"] * 2
    assert (at.with_name(at.name + check.CLASHED) / "decode.log").is_file()
