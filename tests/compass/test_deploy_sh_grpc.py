# SPDX-License-Identifier: MIT
"""`deploy.sh OUT record` over atomesh's gRPC Session: router args carrying
--atom-grpc-session give each instance `compass record --grpc-port`, the router
each instance's server.json `grpc_url`, and the router
ATOM_COMPASS_ROUTER_STAMPS, a file on this node's disk that the script copies
to OUT/router.stamps once the router has left. An instance naming no
`grpc_url` fails the record before the router starts. Without the flag the
record is as it was.

The planted pieces are `test_deploy_sh`'s. Its instance, standing in for
`compass record`, also names a `grpc_url` when given --grpc-port. Its router,
standing in for an atomesh built with Compass's stamps, asks no gRPC URL for
its health and writes a stamp as it starts and another as it stops. Two
prefill instances serve on another node, started through a prefix that, as
`ssh <node>` does, runs its words in a shell of its own and carries stdin; the
decode and the router run here.
"""

import json
import os
import signal
import subprocess
from pathlib import Path

import pytest
from test_deploy_sh import (  # noqa: F401
    INSTANCE,
    PREFILL,
    ROUTER,
    ROUTER_ARGS,
    SCRIPT,
    _parent,
    _until,
    planted,
)


def _replaced(text: str, *pairs: tuple[str, str]) -> str:
    """`text` with each pair's first word replaced by its second, each present."""
    for old, new in pairs:
        assert old in text, old
        text = text.replace(old, new)
    return text


_READY = 'ready = {"url": f"http://{host}:{server.server_port}", "pid": os.getpid()}\n'
_GRPC_URL = 'ready["grpc_url"] = f"grpc://{host}:{server.server_port + 1}"\n'
GRPC_INSTANCE = _replaced(
    INSTANCE, (_READY, f'{_READY}if "--grpc-port" in argv:\n    {_GRPC_URL}')
)
START = "7 1 start 7 0 -1 -1 v=1\n"
END = "9 1 end 8 0 -1 -1 status=200\n"
_DUMPED = 'open(os.environ["PLANTED_ROUTER"], "w"))\n'
_STAMP = (
    "def stamp(line):\n"
    '    path = os.environ.get("ATOM_COMPASS_ROUTER_STAMPS")\n'
    '    path and open(path, "a").write(line)\n'
)
_EXIT = "    os._exit(0)\n\nsignal.signal(signal.SIGTERM, stop)"
_HEALTH = '    urllib.request.urlopen(argv[argv.index(flag) + 1] + "/health")\n'
_GRPC_HEALTH = (
    "    url = argv[argv.index(flag) + 1]\n"
    '    url.startswith("grpc://") or urllib.request.urlopen(url + "/health")\n'
)
GRPC_ROUTER = _replaced(
    ROUTER,
    (_DUMPED, f"{_DUMPED}{_STAMP}stamp({START!r})\n"),
    (_EXIT, f"    stamp({END!r})\n{_EXIT}"),
    (_HEALTH, _GRPC_HEALTH),
)
#: A command prefix as `ssh <node>`: its words in a shell of its own, stdin carried.
SSH = '#!/bin/sh\nnode=$1\nshift\necho "$node $*" >>"$PLANTED_ON"\nexec sh -c "$*"\n'
GRPC_ARGS = [*ROUTER_ARGS, "--atom-grpc-session", "--fastokens-models", "*"]
NAMES = ("prefill0", "prefill1", "decode")


@pytest.fixture
def grpc(tmp_path, planted):  # noqa: F811
    """`planted`'s environment, its instance and router able to serve gRPC, the
    prefix as bin/on, and TMPDIR a directory of its own, local/."""
    env, _ = planted
    (tmp_path / "instance.py").write_text(GRPC_INSTANCE)
    atomesh = tmp_path / "bin" / "atomesh"
    atomesh.write_text(_replaced(atomesh.read_text(), (ROUTER, GRPC_ROUTER)))
    prefix = tmp_path / "bin" / "on"
    prefix.write_text(SSH)
    prefix.chmod(0o755)
    (tmp_path / "local").mkdir()
    env |= {"PLANTED_ON": str(tmp_path / "on.log"), "PLANTED_BIND": "127.0.0.1"}
    env |= {"TMPDIR": str(tmp_path / "local"), "CLOCK_PAIR_S": "1"}
    return env


def _record(tmp_path, router, host="10.0.0.2") -> list[str]:
    """Two DEP2 prefill instances on node-b, on GPUs 0-1 and 2-3, serving at
    `host`; the decode here on all eight."""
    model = ["--model", str(tmp_path)]
    on = ["--on", f"{tmp_path / 'bin' / 'on'} node-b"]
    words = ["bash", str(SCRIPT), str(tmp_path / "d"), "record"]
    for gpus in ("0,1", "2,3"):
        own = ["--gpu", gpus, "--host", host]
        words += ["--prefill", *on, *own, "--", *model, *PREFILL]
    words += ["--decode", "--gpu", "0,1,2,3,4,5,6,7", "--", *model]
    return [*words, "--router", "--", *router]


def _stop(d: Path, script) -> tuple[str, str]:
    """Stop the deployment as a client does, through server.json's process."""
    ready = json.loads((d / "server.json").read_text())
    os.kill(_parent(ready["pid"]), signal.SIGTERM)
    return script.communicate(timeout=120)


def test_a_grpc_record_hands_the_router_each_grpc_url_and_keeps_its_stamps(
    tmp_path, grpc
):
    d = tmp_path / "d"
    script = subprocess.Popen(
        _record(tmp_path, GRPC_ARGS),
        env=grpc,
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _until(d / "server.json", script)
    grpc_url = {}
    for name, own in zip(
        NAMES,
        (
            ["--gpu", "0,1", "--host", "10.0.0.2"],
            ["--gpu", "2,3", "--host", "10.0.0.2"],
            ["--gpu", "0,1,2,3,4,5,6,7"],
        ),
    ):
        seen = json.loads((d / f"{name}.argv.json").read_text())
        assert seen[: 2 + len(own)] == ["record", "--grpc-port", *own]
        grpc_url[name] = json.loads((d / name / "server.json").read_text())["grpc_url"]
    router = json.loads((tmp_path / "router.json").read_text())
    assert router["argv"][-len(GRPC_ARGS) - 7 :] == [
        "--pd-disaggregation",
        "--prefill", grpc_url["prefill0"], "--prefill", grpc_url["prefill1"],
        "--decode", grpc_url["decode"],
        *GRPC_ARGS,
    ]  # fmt: skip
    assert grpc_url["prefill1"].startswith("grpc://10.0.0.2:")
    # Its stamps on this node's disk, one request's decode entries in 32.
    stamps = Path(router["env"].pop("ATOM_COMPASS_ROUTER_STAMPS"))
    assert router["env"] == {"ATOM_COMPASS_ROUTER_STAMPS_ENT_EVERY": "32"}
    assert stamps.parent.parent == tmp_path / "local" and stamps.name == "router.stamps"
    assert stamps.read_text() == START and not (d / "router.stamps").exists()

    _, err = _stop(d, script)

    assert script.returncode == 0, err
    # Whole, the line written as the router stopped included; none left behind.
    assert (d / "router.stamps").read_text() == START + END
    assert not stamps.parent.exists()
    ran = (tmp_path / "on.log").read_text().splitlines()
    assert ran[:2] == [f"node-b bash {d}/prefill0.sh", f"node-b bash {d}/prefill1.sh"]
    # The prefill node's clock, paired as on an HTTP record.
    rows = (d / "clock_pairs.jsonl").read_text().splitlines()
    assert rows and {json.loads(row)["node"] for row in rows} == {"10.0.0.2"}
    assert json.loads((d / "run.json").read_text())["kv_link"] == "inter_node"


def test_an_http_record_hands_the_router_each_url_and_sets_no_stamps(tmp_path, grpc):
    d = tmp_path / "d"
    script = subprocess.Popen(
        _record(tmp_path, ROUTER_ARGS, host="127.0.0.1"),
        env=grpc,
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _until(d / "server.json", script)
    urls = []
    for name in NAMES:
        assert "--grpc-port" not in json.loads((d / f"{name}.argv.json").read_text())
        ready = json.loads((d / name / "server.json").read_text())
        assert "grpc_url" not in ready
        urls.append(ready["url"])
    router = json.loads((tmp_path / "router.json").read_text())
    assert router["argv"][-len(ROUTER_ARGS) - 7 :] == [
        "--pd-disaggregation",
        "--prefill", urls[0], "--prefill", urls[1], "--decode", urls[2],
        *ROUTER_ARGS,
    ]  # fmt: skip
    assert router["env"] == {}

    _, err = _stop(d, script)

    assert script.returncode == 0, err
    assert not (d / "router.stamps").exists()
    assert not list((tmp_path / "local").glob("compass-router-stamps.*"))


def test_a_grpc_record_whose_instance_names_no_grpc_url_fails_before_the_router(
    tmp_path, grpc
):
    (tmp_path / "instance.py").write_text(INSTANCE)  # names no grpc_url
    d = tmp_path / "d"

    done = subprocess.run(
        _record(tmp_path, GRPC_ARGS),
        env=grpc,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert done.returncode == 1, done.stderr
    assert (
        "deploy: the prefill0 instance's server.json names no grpc_url, "
        "by which --atom-grpc-session reaches it" in done.stderr
    )
    assert not (tmp_path / "router.json").exists()
    assert not list((tmp_path / "local").glob("compass-router-stamps.*"))
    # Each instance was given --grpc-port and stopped as the record failed.
    for name in NAMES:
        assert "--grpc-port" in json.loads((d / f"{name}.argv.json").read_text())
        assert (d / name / "run.json").exists(), name
