# SPDX-License-Identifier: MIT
"""The run file `drive.runfile` builds from a command's flags.

It is read back through `run.spec` and installed by `run.runner` on
`installed_run`'s worker.
"""

import argparse
import dataclasses
import hashlib
import json
import math

import platforms
import pytest
from installed_run import _installed, _run_file
from test_memory_readings import DOCUMENT, META_8B

from compass.core.clock import NER, LpId
from compass.core.runfile import (
    LOCAL_GRANTS,
    RECORDED_MODEL_NAME,
    SERVED_MODEL_NAME,
    configuration,
)
from compass.cost.spec import SpecRefusal
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import runfile
from compass.pricing import StepStubBackend
from compass.pricing.roofline.step_roofline import StepFallbackBackend
from compass.pricing.step.step_stub import Coefficients


def build(tmp_path, *flags, atom=(), machine=DOCUMENT, platform=None):
    """The run file of `flags`, with the suite's machine, or the `platform`
    flags, and the store."""
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)
    common = platform or platforms.flags(tmp_path / "store", machine, tmp_path)
    args = parser.parse_args([*common, "--store", str(tmp_path / "store"), *flags])
    return runfile.build(args, ["--model", str(tmp_path), *atom])


def install(tmp_path, monkeypatch, run, r):
    """`run` as the server hands it to `r`'s worker, through `run.spec`."""
    (tmp_path / "run_file.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run_file.json"))
    monkeypatch.setenv(compass_run.NOW_ENV, str(tmp_path / "now.bin"))
    table = compass_run.channel_table(compass_run.spec())
    compass_run._PublishedClock(compass_run.ENGINE, table, None)
    compass_run.runner(r, META_8B)


def test_a_step_stub_file_is_stated_with_its_digest(monkeypatch, tmp_path):
    r = _installed(monkeypatch, tmp_path, eager=False)
    stub = dataclasses.asdict(Coefficients(prefill_step=3e-3))
    (tmp_path / "stub.json").write_text(json.dumps(stub))
    run = build(tmp_path, "--step-stub", str(tmp_path / "stub.json"))

    install(tmp_path, monkeypatch, run, r)

    assert isinstance(r.compass_backend, StepStubBackend)
    assert dataclasses.asdict(r.compass_backend.coefficients) == stub
    stated = json.dumps(stub, sort_keys=True).encode()
    digest = "sha256:" + hashlib.sha256(stated).hexdigest()
    assert run["backend"] == {"digest": digest, "provenance": None}


PLATFORM_AND_STORE = ["--device", "d", "--ptl", "disabled", "--store", "s"]


@pytest.mark.parametrize(
    "flags,named",
    [
        (
            [*PLATFORM_AND_STORE, "--step-grid", "a", "--step-linear", "b"],
            "not allowed",
        ),
        (
            ["--step-grid", "a"],
            "the following arguments are required: --device, --ptl, --store",
        ),
    ],
    ids=["two-backends", "no-platform-or-store"],
)
def test_the_flags_refuse_two_backends_and_no_platform_or_store(capsys, flags, named):
    # No backend flag parses: --step-roofline alone names the backend, which
    # `runfile.named_backend` checks (test_run_step_roofline_alone).
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)

    with pytest.raises(SystemExit):
        parser.parse_args(flags)
    assert named in capsys.readouterr().err


@pytest.mark.parametrize(
    "given,named",
    [
        ("prefill=0", "device_time_factor prefill=0.0: a factor is a number above 0"),
        ("decode=-0.5", "device_time_factor decode=-0.5: a factor is a number above 0"),
        (
            "decode=1",
            "device_time_factor decode=1.0: a factor is a number above 0, and not 1",
        ),
        (
            "middle=0.5",
            "device_time_factor names 'middle'; it takes prefill and decode",
        ),
        ("prefill", "'prefill' is no key=factor"),
        ("decode=0.5,decode=0.8", "decode is named twice"),
    ],
    ids=["zero", "negative", "one", "another-key", "no-factor", "twice"],
)
def test_the_device_time_factor_flag_refuses_naming_why(capsys, given, named):
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)

    with pytest.raises(SystemExit):
        parser.parse_args([*PLATFORM_AND_STORE, "--device-time-factor", given])
    assert f"argument --device-time-factor: {named}" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags,written",
    [
        ((), None),
        (("--device-time-factor", "decode=0.8"), {"decode": 0.8}),
        (
            ("--device-time-factor", "decode=0.8,prefill=2"),
            {"prefill": 2, "decode": 0.8},
        ),
    ],
    ids=["off", "decode", "both"],
)
def test_the_device_time_factor_flag_writes_each_kind_s_factor(
    tmp_path, flags, written
):
    run = build(tmp_path, "--step-roofline", *flags)

    assert run.get(compass_run.DEVICE_TIME_FACTOR) == written
    assert list(written or ()) == list(run.get(compass_run.DEVICE_TIME_FACTOR, ()))


@pytest.mark.parametrize(
    "given,named",
    [
        ("0", "kv_blocks_factor 0.0: a factor is a number above 0"),
        ("1", "kv_blocks_factor 1.0: a factor is a number above 0, and not 1"),
        ("inf", "kv_blocks_factor inf: a factor is a number above 0"),
        ("decode=-2", "kv_blocks_factor decode=-2.0: a factor is a number above 0"),
        ("middle=2", "kv_blocks_factor names 'middle'; it takes prefill and decode"),
        ("ten", "'ten' is no factor"),
        ("decode=2,decode=4", "decode is named twice"),
    ],
    ids=["zero", "one", "infinite", "negative", "another-key", "no-factor", "twice"],
)
def test_the_kv_blocks_factor_flag_refuses_naming_why(capsys, given, named):
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)

    with pytest.raises(SystemExit):
        parser.parse_args([*PLATFORM_AND_STORE, "--kv-blocks-factor", given])
    assert f"argument --kv-blocks-factor: {named}" in capsys.readouterr().err


@pytest.mark.parametrize("flags,written", [((), None), (("10",), 10.0)])
def test_a_single_server_s_run_file_holds_its_bare_kv_blocks_factor(
    tmp_path, flags, written
):
    given = ("--kv-blocks-factor", *flags) if flags else ()

    run = build(tmp_path, "--step-roofline", *given)

    assert run.get(compass_run.KV_BLOCKS_FACTOR) == written


def test_a_single_server_refuses_a_side_s_kv_blocks_factor_by_name(tmp_path):
    with pytest.raises(
        ValueError, match="kv_blocks_factor {'decode': 4.0} names a side"
    ):
        build(tmp_path, "--step-roofline", "--kv-blocks-factor", "decode=4")


@pytest.mark.parametrize(
    "atom,width",
    [
        ((), 1),
        (("-dp", "2"), 2),
        (("-tp", "2", "-dp", "2", "--enable-dp-attention"), 4),
    ],
)
def test_the_fixed_keys_and_the_dp_width_from_atoms_arguments(tmp_path, atom, width):
    stub = tmp_path / "stub.json"
    stub.write_text(json.dumps(dataclasses.asdict(Coefficients())))

    run = build(tmp_path, "--step-stub", str(stub), "--on-refusal", "abort", atom=atom)

    assert run["data_parallel_size"] == width
    assert {k: run[k] for k in runfile.FIXED} == runfile.FIXED
    assert run["on_refusal"] == "abort" and run["step_roofline"] is False
    assert run["client_runs"] is None


@pytest.mark.parametrize(
    "flags, on",
    [((), True), (("--local-grants",), True), (("--no-local-grants",), False)],
)
def test_local_grants_are_on_unless_the_command_turns_them_off(tmp_path, flags, on):
    stub = tmp_path / "stub.json"
    stub.write_text(json.dumps(dataclasses.asdict(Coefficients())))

    run = build(tmp_path, "--step-stub", str(stub), *flags)

    assert run[LOCAL_GRANTS] is on


@pytest.mark.parametrize(
    "key, ceilings", [({}, True), ({"local_grants": False}, False)]
)
def test_a_run_file_without_the_key_gives_grants_their_ceilings(
    tmp_path, key, ceilings
):
    run = json.loads(_run_file(tmp_path, **key).read_text())
    authority = compass_run._RecordingAuthority(run)

    replies = authority.on_request(LpId("traffic"), NER, math.inf, [])
    for lp in (compass_run.ENGINE, compass_run.FRONTEND):
        replies += authority.on_request(lp, NER, 1.0, [])

    assert [(i, g) for i, g, _ in replies] == [
        (compass_run.ENGINE, 1.0),
        (compass_run.FRONTEND, 1.0),
    ]
    assert all((r.ceiling is not None) is ceilings for _, _, r in replies)


def test_a_datasheet_that_is_no_datasheet_refuses_before_any_entry_is_read(tmp_path):
    (tmp_path / "sheet.json").write_text(json.dumps({"device": {}}))
    platform = ["--device", str(tmp_path / "sheet.json"), "--ptl", "disabled"]
    with pytest.raises(SpecRefusal):
        build(tmp_path, "--step-grid", "0123456789ab", platform=platform)


def test_padding_none_prices_real_rows_under_the_step_roofline(monkeypatch, tmp_path):
    r = _installed(monkeypatch, tmp_path, eager=False)
    stub = tmp_path / "stub.json"
    stub.write_text(json.dumps(dataclasses.asdict(Coefficients())))

    run = build(
        tmp_path, "--step-stub", str(stub), "--step-roofline", "--padding", "none"
    )
    install(tmp_path, monkeypatch, run, r)

    assert run["padding"] == "none" and "parameter_count" not in run
    assert isinstance(r.compass_backend, StepFallbackBackend)
    assert r.compass_backend.roofline.padded is False


@pytest.mark.parametrize(
    "atom, named",
    [((), None), (("--served-model-name", "/models/m"), "/models/m")],
    ids=["none", "named"],
)
def test_the_run_file_states_atom_s_served_model_name_only_where_given(
    tmp_path, atom, named
):
    """The name each request carries is priced by its bytes, so the run file
    states it as configuration; a run giving none is built as before."""
    run = build(tmp_path, "--step-roofline", atom=atom)

    assert run.get(SERVED_MODEL_NAME) == named
    assert configuration(run).get(SERVED_MODEL_NAME) == named
    assert (SERVED_MODEL_NAME in run) is (named is not None)


@pytest.mark.parametrize(
    "atom, sent",
    [
        ((), None),
        (("--served-model-name", "/models/m"), "/models/m"),
        (("--served-model-name", "/models/other"), "/models/other"),
    ],
    ids=["model-path", "recorded", "another"],
)
def test_a_host_entry_s_recorded_name_apart_from_the_sent_one_prints_one_notice(
    tmp_path, capsys, atom, sent
):
    """A host entry stating the model name its recording sent, built for a run
    whose client sends another, its served name or else its model's path,
    prints one line naming both, and the run file is built as without the
    field; one sending the recorded name prints none."""
    sent = sent or str(tmp_path)
    host = {"key": {}, "laws": {}, "hops": {"ipc_s": 1e-4}}
    law, bare = tmp_path / "law.json", tmp_path / "bare.json"
    law.write_text(json.dumps({"host": host | {RECORDED_MODEL_NAME: "/models/m"}}))
    bare.write_text(json.dumps({"host": host}))

    run = build(tmp_path, "--step-roofline", "--host-laws", str(law), atom=atom)
    printed = capsys.readouterr().err.splitlines()
    plain = build(tmp_path, "--step-roofline", "--host-laws", str(bare), atom=atom)

    assert len(printed) == (sent != "/models/m")
    assert all("/models/m" in line and sent in line for line in printed)
    assert run.pop("host") == plain.pop("host") | {RECORDED_MODEL_NAME: "/models/m"}
    assert run == plain
    assert not capsys.readouterr().err
