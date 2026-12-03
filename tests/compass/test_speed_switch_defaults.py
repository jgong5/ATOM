# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The speed switches that change no simulated result run by default, each
with a ``--no-`` form (#4432): wide local grants wherever local grants run,
the authority's selector serve, and ids by reference in a prefill-decode run
whose instances all start on the authority's host.
"""

import json
import signal
import subprocess

import platforms
import pytest
from test_deploy_sh import _until, argv, planted  # noqa: F401  the fixture
from test_memory_readings import DOCUMENT
from test_run_hops import model, parsed

from atom.compass import run as compass_run
from atom.compass.drive import runfile


@pytest.mark.parametrize(
    "flags, wide",
    [
        ((), True),
        (("--no-local-grants",), False),
        (("--no-local-grants", "--no-wide-local-grants"), False),
        # The authority refuses wide ceilings without local grants.
        (("--no-local-grants", "--wide-local-grants"), True),
    ],
)
def test_wide_local_grants_follow_local_grants_unless_the_command_says(
    tmp_path, flags, wide
):
    run = runfile.build(parsed(tmp_path, *flags), model(tmp_path))

    assert run[compass_run.WIDE_LOCAL_GRANTS] is wide
    assert run[compass_run.SELECT_SERVE] is True


@pytest.mark.parametrize(
    "flags, one_host, by_ref",
    [
        ((), True, True),
        ((), False, False),
        (("--no-ids-by-ref",), True, False),
        (("--ids-by-ref",), False, True),
    ],
    ids=["one-host", "elsewhere", "turned-off", "asked-for"],
)
def test_a_prefill_decode_run_hands_ids_by_reference_where_its_hosts_allow(
    tmp_path, flags, one_host, by_ref
):
    """On where every instance starts on the authority's host, whose tmpfs
    holds the run's ids directory, unless the command says otherwise; a
    single deployment's run file, from the same flags, holds it off."""
    args = parsed(tmp_path, *flags)

    run = runfile.prefill_decode(
        args, model(tmp_path), model(tmp_path), "intra_node", one_host=one_host
    )

    assert run[compass_run.IDS_BY_REF] is by_ref
    assert runfile.build(args, model(tmp_path))[compass_run.IDS_BY_REF] is (
        "--ids-by-ref" in flags
    )


@pytest.mark.parametrize("elsewhere", [False, True], ids=["here", "on"])
def test_a_deployment_with_no_switch_runs_all_three_ids_by_reference_only_here(
    tmp_path, planted, elsewhere  # noqa: F811
):
    """`deploy.sh run` with no switch: wide local grants and the selector
    serve on, and ids by reference unless ``--on`` starts an instance on
    another node, whose tmpfs the authority's ids directory is not on."""
    env, flags = planted
    words = argv(tmp_path, flags)
    if elsewhere:
        prefix = tmp_path / "bin" / "on"
        prefix.write_text('#!/bin/sh\nshift\nexec sh -c "$*"\n')
        prefix.chmod(0o755)
        at = words.index("--decode") + 1
        words[at:at] = ["--on", f"{prefix} node-b"]
        # An instance on another node prices the KV on the network.
        words[4:4] = platforms.network(DOCUMENT, tmp_path)
    d = tmp_path / "d"
    script = subprocess.Popen(
        words, env=env, cwd=tmp_path, stdout=subprocess.PIPE, text=True
    )
    try:
        _until(d / "server.json", script)
    finally:
        script.send_signal(signal.SIGTERM)
        script.communicate(timeout=60)

    run = json.loads((d / "run_file.json").read_text())
    assert run["kv_link"] == ("inter_node" if elsewhere else "intra_node")
    assert run[compass_run.WIDE_LOCAL_GRANTS] is True
    assert run[compass_run.SELECT_SERVE] is True
    assert run[compass_run.IDS_BY_REF] is not elsewhere
