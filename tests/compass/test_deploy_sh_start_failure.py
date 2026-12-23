# SPDX-License-Identifier: MIT
"""`deploy.sh` ends a deployment at once, exit 1, naming the instance, when an
instance's engine raised at start, as `pd_sim.sh` does (#4874).

An engine core that raises at start leaves ATOM's API server waiting for its
READY for ever (#4873): the instance neither answers nor exits. A simulated
Kimi-K3 PD deployment whose engines all refused in Compass's transfer planner
waited so until stopped by hand. ATOM logs the raise as `run_engine failed`
in the instance's server log, which the script reads.

The authority, the instances and the router are `test_deploy_sh`'s planted
ones; the planted instance named by `PLANTED_RAISE` logs ATOM's line and
waits, as such a server does. Nothing needs a driver.
"""

import os
import subprocess
import time
from pathlib import Path

from test_deploy_sh import INSTANCE, argv, planted  # noqa: F401

#: As ATOM's API server whose engine core raised at start: the line ATOM logs
#: (`atom/model_engine/engine_core.py`, `run_engine`), then no answer, ever,
#: and a stop that takes a while, as a server's teardown does.
RAISED = """\
if os.environ.get("PLANTED_RAISE") == os.path.basename(out):
    signal.signal(signal.SIGTERM, lambda *_: (time.sleep(3), os._exit(0)))
    open(out + "/server.log", "w").write("[atom 14:05:17] run_engine failed\\n")
    while True:
        time.sleep(1)
"""


def test_an_instance_whose_engine_raised_at_start_ends_the_deployment_naming_it(
    tmp_path, planted  # noqa: F811
):
    env, flags = planted
    (tmp_path / "instance.py").write_text(
        INSTANCE.replace("os.makedirs(out)\n", "os.makedirs(out)\n" + RAISED, 1)
    )
    env["PLANTED_RAISE"] = "decode"
    started = time.monotonic()

    done = subprocess.run(
        argv(tmp_path, flags),
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )

    assert done.returncode == 1, done.stderr
    log = tmp_path / "d" / "decode" / "server.log"
    assert (
        f"deploy: the decode instance failed at start: its engine raised; see {log}"
        in done.stderr
    )
    # Well before WAIT_S (60 s here), which it would have waited out.
    assert time.monotonic() - started < int(env["WAIT_S"])
    assert not (tmp_path / "d" / "server.json").exists()
    # The waiting instance has left by the time the script has.
    pid = int((tmp_path / "d" / "decode.pid").read_text())
    assert not _alive(pid), _shown(pid)


def test_atom_still_logs_the_line_the_script_reads():
    # The script stands in for #4873 on ATOM's wording of the raise.
    source = Path(__file__).resolve().parents[2] / "atom/model_engine/engine_core.py"
    assert "run_engine failed" in source.read_text()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie has left; its parent has not reaped it yet.
    with open(f"/proc/{pid}/stat") as stat:
        return stat.read().rsplit(")", 1)[1].split()[0] != "Z"


def _shown(pid: int) -> str:
    """Process `pid`'s command line, state and signals."""
    proc = Path(f"/proc/{pid}")
    try:
        status = (proc / "status").read_text().splitlines()
        command = (proc / "cmdline").read_text().replace("\0", " ")
    except (FileNotFoundError, ProcessLookupError):
        return "it has left since"
    kept = [s for s in status if s.startswith(("State", "PPid", "Sig", "ShdPnd"))]
    return "\n".join([command, *kept])
