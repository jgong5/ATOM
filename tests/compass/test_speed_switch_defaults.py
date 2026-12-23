# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The speed switches that change no simulated result run by default, each
with a ``--no-`` form (#4432): wide local grants wherever local grants run,
the authority's selector serve, and ids by reference in a prefill-decode run
whose instances all start on the authority's host, whose hand-off goes inline
where the run's tmpfs has no room for its file.
"""

import itertools
import json
import os
import signal
import subprocess

import platforms
import pytest
from starlette.responses import JSONResponse
from test_deploy_sh import _until, argv, planted  # noqa: F401  the fixture
from test_handoff_codec import LONG, _response, pristine  # noqa: F401  the fixture
from test_ids_by_ref import by_ref  # noqa: F401  the fixture
from test_memory_readings import DOCUMENT
from test_run_hops import model, parsed

from compass.core.runfile import WIDE_LOCAL_GRANTS
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import runfile
from compass.engines.atom.run import handoff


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

    assert run[WIDE_LOCAL_GRANTS] is wide
    assert run[compass_run.SELECT_SERVE] is True


@pytest.mark.parametrize(
    "flags, one_host, by_reference",
    [
        ((), True, True),
        ((), False, False),
        (("--no-ids-by-ref",), True, False),
        (("--ids-by-ref",), False, True),
    ],
    ids=["one-host", "elsewhere", "turned-off", "asked-for"],
)
def test_a_prefill_decode_run_hands_ids_by_reference_where_its_hosts_allow(
    tmp_path, flags, one_host, by_reference
):
    """On where every instance starts on the authority's host, whose tmpfs
    holds the run's ids directory, unless the command says otherwise; a
    single deployment's run file, from the same flags, holds it off."""
    args = parsed(tmp_path, *flags)

    run = runfile.prefill_decode(
        args, model(tmp_path), model(tmp_path), "intra_node", one_host=one_host
    )

    assert run[compass_run.IDS_BY_REF] is by_reference
    assert runfile.build(args, model(tmp_path))[compass_run.IDS_BY_REF] is (
        "--ids-by-ref" in flags
    )


@pytest.mark.parametrize("where", ["here", "kv-over-network", "on"])
def test_a_deployment_with_no_switch_runs_all_three_ids_by_reference_only_here(
    tmp_path, planted, where  # noqa: F811
):
    """`deploy.sh run` with no switch: wide local grants and the selector
    serve on, and ids by reference unless ``--on`` starts an instance on
    another node, whose tmpfs the authority's ids directory is not on; an
    inter_node KV link alone, ``--kv-over-network``'s, leaves them on."""
    env, flags = planted
    if where == "kv-over-network":
        flags = ["--kv-over-network", *flags, *platforms.network(DOCUMENT, tmp_path)]
    words = argv(tmp_path, flags)
    if where == "on":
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
    assert run["kv_link"] == ("intra_node" if where == "here" else "inter_node")
    assert run[WIDE_LOCAL_GRANTS] is True
    assert run[compass_run.SELECT_SERVE] is True
    assert run[compass_run.IDS_BY_REF] is (where != "on")


def test_a_hand_off_whose_file_finds_no_room_goes_inline_and_the_next_by_reference(
    by_ref, monkeypatch  # noqa: F811
):
    """A full tmpfs takes no file (`/dev/full` answers a write as one does,
    with ENOSPC): prefill's response carries the ids inline, byte for byte as
    with ids by reference off, and leaves no file; the next hand-off, with
    room, goes by reference."""
    monkeypatch.setattr(handoff, "_FILES", itertools.count())
    (by_ref / f"{os.getpid()}_0").symlink_to("/dev/full")
    content = {**_response([1]), handoff.KEY: LONG}

    full = JSONResponse(content).body

    monkeypatch.setattr(handoff, "_DIR", None)
    assert full == JSONResponse(content).body
    monkeypatch.setattr(handoff, "_DIR", str(by_ref))
    assert handoff.inline_extra(full) == 0 and os.listdir(by_ref) == []
    ref = json.loads(JSONResponse(content).body)[handoff.KEY]
    assert ref[:3] == [handoff.REF, os.getpid(), 1]
    assert os.listdir(by_ref) == [f"{os.getpid()}_1"]
