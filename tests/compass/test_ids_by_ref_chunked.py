# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A chunked one-host `deploy.sh run` hands its ids inline (#4522). Ids go by
reference by default where every instance starts on the authority's host
(#4443), and `run.spec` refuses them under a chunked transfer, whose router
drains prefill's reply. With no switch, the run file holds them off and the
run takes it; ``--ids-by-ref`` still holds them on, and the run refuses that.
The authority and instances are `test_deploy_sh`'s planted ones."""

import json
import signal
import subprocess

import pytest
from test_deploy_sh import _until, argv, planted  # noqa: F401  a fixture
from test_deploy_sh_side_kv import CHUNKED

from atom.compass import run as compass_run

#: The planted router's health check, as `test_deploy_sh.ROUTER` asks it.
HEALTH = '"/health", timeout=10)'
#: Here it waits longer: a host at load 90 to 130 has taken over 10 s to
#: answer it, and the router then exits before the run starts.
PATIENT = '"/health", timeout=60)'


def _patient(tmp_path) -> None:
    """Give this test's planted router PATIENT's health check, leaving the
    fixture's own as it is."""
    router = tmp_path / "bin" / "atomesh"
    text = router.read_text()
    assert text.count(HEALTH) == 1, "the planted router's health check moved"
    router.write_text(text.replace(HEALTH, PATIENT))


@pytest.mark.parametrize("flags", [(), ("--ids-by-ref",)], ids=["unset", "asked"])
def test_a_one_host_chunked_deployment_hands_ids_inline_unless_the_command_asks(
    tmp_path, planted, monkeypatch, flags  # noqa: F811
):
    env, run_flags = planted
    _patient(tmp_path)
    env["PREFILL_KV_EXTRA"] = json.dumps(CHUNKED)
    d = tmp_path / "d"
    script = subprocess.Popen(
        argv(tmp_path, [*run_flags, *flags]), env=env, cwd=tmp_path,
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        _until(d / "server.json", script)
    finally:
        script.send_signal(signal.SIGTERM)
        script.communicate(timeout=60)

    path = d / "run_file.json"
    run = json.loads(path.read_text())
    assert (run["kv_link"], run[compass_run.KV_CHUNKED]) == ("intra_node", True)
    assert run[compass_run.IDS_BY_REF] is bool(flags)
    monkeypatch.setenv(compass_run.ENV, str(path))
    if not flags:
        assert compass_run.spec()[compass_run.IDS_BY_REF] is False
        return
    with pytest.raises(ValueError, match="ids_by_ref is True.*chunked transfer"):
        compass_run.spec()
