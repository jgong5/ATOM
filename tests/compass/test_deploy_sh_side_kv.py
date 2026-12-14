# SPDX-License-Identifier: MIT
"""`deploy.sh`'s per-side kv settings: PREFILL_KV_EXTRA and DECODE_KV_EXTRA
reach their side's kv config, whole in a record, and in a simulated run only
those the simulated connector honours (`SIM_KV_KEYS`: `pd_admission`), the
rest named on stderr. The M3.1 1P1D recipe's decode runs `pd_admission` and
its prefill chunked transfer. The authority and instances are
`test_deploy_sh`'s planted ones. A prefill that answers early runs the
1P1D's router as LP `router`."""

import json
import signal
import subprocess

import pytest
from test_deploy_sh import (  # noqa: F401  planted is a fixture
    ROUTER_ARGS,
    _tree_commit,
    _until,
    argv,
    planted,
)

from atom.compass import run as compass_run
from atom.compass.drive import runfile

ADMISSION = {
    "pd_admission": {
        "enabled": True,
        "max_pending_kv_fraction": 0.15,
        "num_reserved_decode_tokens": 512,
    }
}
CHUNKED = {"enable_chunked_transfer": True, "chunked_admission_timeout_s": 1500}


def _kv(d, name):
    return json.loads(json.loads((d / f"{name}.argv.json").read_text())[-1])


@pytest.mark.parametrize("cmd", ["run", "record"])
def test_each_side_s_kv_settings_reach_its_kv_config(
    tmp_path, planted, cmd  # noqa: F811
):
    env, flags = planted
    env |= {
        "PREFILL_KV_EXTRA": json.dumps(CHUNKED),
        "DECODE_KV_EXTRA": json.dumps({**ADMISSION, "ib_device": "rdma4"}),
    }
    words = argv(tmp_path, flags if cmd == "run" else ["--gpu", "0,1"])
    words[3] = cmd
    d = tmp_path / "d"
    script = subprocess.Popen(
        words, env=env, cwd=tmp_path, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        _until(d / "server.json", script)
    finally:
        script.send_signal(signal.SIGTERM)
        _, err = script.communicate(timeout=60)

    p, dk = _kv(d, "prefill"), _kv(d, "decode")
    assert (p["kv_role"], dk["kv_role"]) == ("kv_producer", "kv_consumer")
    assert dk["pd_admission"] == ADMISSION["pd_admission"]
    assert "pd_admission" not in p
    assert {k: p[k] for k in CHUNKED} == CHUNKED
    if cmd == "record":
        assert p["kv_connector"] == dk["kv_connector"] == "mooncake"
        assert dk["ib_device"] == "rdma4"
    else:
        assert p["kv_connector"] == dk["kv_connector"] == "compass"
        assert "ib_device" not in dk
        assert "DECODE_KV_EXTRA leaves ['ib_device'] out" in err
        assert "PREFILL_KV_EXTRA leaves" not in err
        # Chunked: the run file says so, and both ends name one notice address.
        run = json.loads((d / "run_file.json").read_text())
        assert run["kv_chunked"] is True
        assert p["compass_kv_write_done"] == dk["compass_kv_write_done"]


@pytest.mark.parametrize(
    ("given", "early"),
    [
        ({}, True),
        ({"PREFILL_ENV": "ATOM_PD_EARLY_HANDOFF=0"}, False),
        ({"ATOM_PD_EARLY_HANDOFF": "off"}, False),
        ({"PREFILL_KV_EXTRA": json.dumps(CHUNKED)}, False),
    ],
)
def test_a_prefill_answers_early_as_atom_reads_its_switch(
    tmp_path, planted, given, early  # noqa: F811
):
    """ATOM_PD_EARLY_HANDOFF is on unless set off, in the script's own
    environment or PREFILL_ENV, as ATOM reads it, and a chunked transfer's
    prefill offers no early handoff. One that answers early marks the run
    file, both ends name one write-done notice address, and the 1P1D's
    router, given no --dp-aware, runs as LP `router` on the run's clock; any
    other writes the run file and starts the router as before."""
    env, flags = planted
    env.pop("ATOM_PD_EARLY_HANDOFF", None)
    env |= given | {"PLANTED_BUILD": f"{_tree_commit()} clean"}
    d = tmp_path / "d"
    words = argv(tmp_path, flags, router=[*ROUTER_ARGS, "--disable-retries"])
    script = subprocess.Popen(
        words, env=env, cwd=tmp_path, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        _until(d / "server.json", script)
    finally:
        script.send_signal(signal.SIGTERM)
        script.communicate(timeout=60)
    run = json.loads((d / "run_file.json").read_text())
    assert run.get("kv_early_handoff", False) is early
    p, dk = _kv(d, "prefill"), _kv(d, "decode")
    if early or "PREFILL_KV_EXTRA" in given:
        assert p["compass_kv_write_done"] == dk["compass_kv_write_done"]
    else:
        assert "compass_kv_write_done" not in p and "compass_kv_write_done" not in dk
    lps = compass_run.channel_table(run).registry.ids()
    assert (compass_run.ROUTER in lps) is early
    router = json.loads((tmp_path / "router.json").read_text())["env"]
    clock = run["clock_endpoint"] if early else None
    assert router.get("ATOM_COMPASS_CLOCK_ENDPOINT") == clock


def test_a_1p1d_that_answers_early_refuses_a_router_that_retries(
    tmp_path, planted  # noqa: F811
):
    """Its router runs as LP `router`, whose retry resends a request under its
    first seq: without --disable-retries the script exits 2 before any
    instance starts, and leaves OUT empty for a corrected rerun."""
    env, flags = planted
    env.pop("ATOM_PD_EARLY_HANDOFF")
    env["PLANTED_BUILD"] = f"{_tree_commit()} clean"
    done = subprocess.run(
        argv(tmp_path, flags), env=env, cwd=tmp_path, capture_output=True,
        text=True, check=False, timeout=60,
    )  # fmt: skip
    assert done.returncode == 2, done.stderr
    early = "release the load of a prefill that answers early as LP router"
    assert f"{early} but not --disable-retries" in done.stderr
    assert not any((tmp_path / "d").iterdir())


def test_prefill_instances_that_differ_in_answering_early_are_refused():
    def instances(*values):
        envs = [{} if v is None else {runfile.EARLY_HANDOFF_ENV: v} for v in values]
        return {"prefill": [(f"prefill{k}", lambda e=e: e) for k, e in enumerate(envs)]}

    assert runfile.answers_early(instances(None, "1"), chunked=False)
    assert not runfile.answers_early(instances(None, None), chunked=True)
    assert not runfile.answers_early(instances("0", " False "), chunked=False)
    with pytest.raises(ValueError, match="differ in ATOM_PD_EARLY_HANDOFF"):
        runfile.answers_early(instances(None, "0"), chunked=False)


def test_a_side_s_kv_settings_that_are_no_json_object_exit_2(
    tmp_path, planted  # noqa: F811
):
    env, flags = planted
    env["DECODE_KV_EXTRA"] = "[1]"
    done = subprocess.run(
        argv(tmp_path, flags), env=env, cwd=tmp_path, capture_output=True,
        text=True, check=False, timeout=60,
    )  # fmt: skip
    assert done.returncode == 2, done.stderr
    assert "DECODE_KV_EXTRA is no JSON object: [1]" in done.stderr
