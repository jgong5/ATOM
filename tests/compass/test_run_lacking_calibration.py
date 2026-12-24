# SPDX-License-Identifier: MIT
"""`compass run --check` prints a lacking step linear law with the
`calibrate.sh` command that records and fits one for the configuration: a
first-turn record for each decode rung it schedules, at that rung's batch on
every DP rank, then the trace runs where `compass record --trace` takes one,
on the cards ATOM's ranks use; then each client variable it requires that the
environment does not set; then its expected time, unknown.

The deployment is `test_run_step_grid`'s, at the ladder and bounds a test
sets, checked as `test_run_lacking_rungs` checks it; the printed command runs
in the stub tree `test_calibrate` runs `calibrate.sh` in. A side of a
`deploy.sh` deployment, checked as `test_run_check_side` checks it, prints
`deploy.sh record` and a fit of that side's records for its step linear law
and host laws instead. A server that decodes on pipeline stages prints why no
command serves, as the fit cuts a stage's decode steps; so does a side pair's
command for a decoder on pipeline stages, naming why the other side's records
need it, where a producer on them takes its command. A server over prefill
context-parallel ranks prints the designed calibration in place of a command,
and so does such a side in place of the fit of its records.
"""

import json
import os
import re
import shlex
import subprocess
from types import SimpleNamespace

import platforms
import pytest
from test_calibrate import _path, _tree
from test_memory_readings import DOCUMENT
from test_run_check_side import checked, pair, side_args
from test_run_lacking import served
from test_run_lacking_rungs import DEFAULT_SIZES, DPA8, mtp
from test_run_step_grid import deployment

from atom.benchmarks.results.metadata import PERFORMANCE_KEYS
from compass.cost.json_file import read_json
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import lacking
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.runner.overrides import schedulable_ladder

FIRST_TURN = "--trajectory-start-min-ratio 0 --trajectory-start-max-ratio 0"
TRACES = ["trace 16", "trace 4"]
#: The bounds of the DeepSeek-V4-Pro template's single-node configurations.
TEMPLATE = {"capture_sizes": DEFAULT_SIZES, "max_num_seqs": 512}
TEMPLATE |= {"max_num_batched_tokens": 16384, "speculative_config": mtp(3)}
TP8 = ["-tp", "8", "--max-num-seqs", "512", "--max-num-batched-tokens", "16384"]
#: A token no store entry has.
ABSENT = "0123456789ab"
UNKNOWN = "expected time: unknown, as no earlier calibration's status is read for it"


@pytest.fixture(autouse=True)
def clients(monkeypatch):
    """The clients' variables `calibrate.sh` requires, set at `--check`."""
    monkeypatch.setenv("TRACES", "/cc/traces.jsonl")
    monkeypatch.setenv("AIPERF_PYTHON", "/real/python")


def printed(
    tmp_path, monkeypatch, capsys, atom_args, *flags, law=None, side=None, **config
):
    """The deployment's config with `config`, and the step linear law's lack
    `--check` prints under ATOM's arguments `atom_args` and `flags`, of the
    deployment's `side` when given, for the law file `law`, else a token the
    store holds none of: the command that makes it, as printed, and each line
    printed after it."""
    r = deployment(tmp_path, **config)
    served(monkeypatch, r.config)
    at = read_json(law)["platform"] if law else None
    common = platforms.flags(tmp_path / "store", DOCUMENT, tmp_path, at=at)
    common += ["--store", str(tmp_path / "store"), *flags]
    checked = ["--check", *([side] if side else []), "--"]
    given = ["--step-linear", str(law or ABSENT), *common, *checked]
    with pytest.raises(SystemExit):
        drive_run.main([*given, "--model", str(tmp_path), *atom_args])
    out = capsys.readouterr().out
    state = r": stale \(coverage\)" if law else f" {ABSENT}: missing"
    lack = re.search(
        rf"^lacking step linear law{state}\n  refused: [^\n]*\n  made by: (.*?)\n"
        r"(?=lacking |apart: |\Z)",
        out,
        re.MULTILINE | re.DOTALL,
    )
    command, *after = lack[1].split("\n  ")
    return r.config, command, after


def parts(command):
    """A printed command's variables, script, OUT and RECORD arguments."""
    words = shlex.split(command)
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z_]+=", w))
    script, out, *records = words[len(env) :]
    return env, script, out, records


def test_each_rung_of_a_tp_ladder_is_a_first_turn_record_then_the_trace_runs(
    tmp_path, monkeypatch, capsys
):
    # S1: no law resolves, so the configuration was never calibrated.
    config, command, after = printed(tmp_path, monkeypatch, capsys, TP8, **TEMPLATE)

    env, script, out, records = parts(command)
    ladder = schedulable_ladder(config)
    assert records == [f"{rung} {FIRST_TURN}" for rung in ladder] + TRACES
    assert ladder[-1] == 512
    assert env["GPU"] == "0,1,2,3,4,5,6,7"
    assert (env["MODEL"], env["SERVER_ARGS"]) == (str(tmp_path), " ".join(TP8))
    assert (script, out) == (str(lacking.CALIBRATE), os.path.abspath("cal"))
    assert after == [UNKNOWN]


def test_a_dp_rank_takes_each_rung_s_batch_and_no_trace_run_is_planned(
    tmp_path, monkeypatch, capsys
):
    # S2, against the shipped DPA8 decode law, which it schedules rungs past.
    dpa8 = [*TP8, "--enable-dp-attention"]
    config, command, after = printed(
        tmp_path, monkeypatch, capsys, dpa8, law=DPA8, **TEMPLATE
    )

    env, _, _, records = parts(command)
    assert records == [f"{8 * r} {FIRST_TURN}" for r in schedulable_ladder(config)]
    assert env["GPU"] == "0,1,2,3,4,5,6,7"
    untraced = (
        "no trace run, which compass record refuses: --trace reduces each TP "
        "rank's busy time per pipeline stage, and ATOM's arguments run DP ranks; "
        "so the law's prefill stays unfitted"
    )
    assert after == [untraced, UNKNOWN]


@pytest.mark.parametrize(
    "eager, ladder", [(False, ["1", "2", "4", "8", "16", "48"]), (True, ["48"])]
)
def test_the_eager_rung_is_recorded_at_the_scheduler_s_bound(
    tmp_path, monkeypatch, capsys, eager, ladder
):
    bounds = {"capture_sizes": [1, 2, 4, 8, 16], "max_num_seqs": 48}
    atom_args = ["--max-num-seqs", "48", *(["--enforce-eager"] * eager)]
    _, command, _ = printed(
        tmp_path, monkeypatch, capsys, atom_args, enforce_eager=eager, **bounds
    )

    env, _, _, records = parts(command)
    assert records == [f"{n} {FIRST_TURN}" for n in ladder] + TRACES
    assert env["GPU"] == "0"


def test_the_command_takes_every_rank_s_card_under_the_keyed_environment(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("GPU_MAX_HW_QUEUES", "5")
    _, command, _ = printed(tmp_path, monkeypatch, capsys, ["-dp", "2", "-tp", "4"])

    env, *_ = parts(command)
    assert env["GPU"] == "0,1,2,3,4,5,6,7"
    assert env["GPU_MAX_HW_QUEUES"] == "5"


@pytest.mark.parametrize(
    "given", [{"TRACES": None, "AIPERF_PYTHON": None}, {"AIPERF_PYTHON": ""}]
)
def test_each_client_variable_this_environment_does_not_set_is_named(
    tmp_path, monkeypatch, capsys, given
):
    # calibrate.sh refuses an empty value as it refuses an unset one.
    for name, value in given.items():
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)
    _, command, after = printed(tmp_path, monkeypatch, capsys, ["-tp", "2"])

    env, *_ = parts(command)
    assert [k for k in lacking.CLIENT_ENV if k in env] == [
        k for k in lacking.CLIENT_ENV if k not in given
    ]
    named = (
        f"before it runs, set {' and '.join(given)}, which calibrate.sh requires "
        "and this environment does not set"
    )
    assert after == [named, UNKNOWN]


def test_an_argument_calibrate_sh_would_split_prints_why_in_place_of_a_command(
    tmp_path, monkeypatch, capsys
):
    quant = ["--online_quant_config", '{"use_index_cache": true}']
    _, command, after = printed(tmp_path, monkeypatch, capsys, ["-tp", "2", *quant])

    assert command == (
        "no calibrate.sh command: it splits SERVER_ARGS on whitespace, so it "
        f"cannot pass ATOM's argument {quant[1]!r}"
    )
    assert after == []


def test_a_server_that_decodes_on_pipeline_stages_prints_why_in_place_of_a_command(
    tmp_path, monkeypatch, capsys
):
    _, command, after = printed(
        tmp_path, monkeypatch, capsys, ["-pp", "2"], pipeline_parallel_size=2
    )

    assert command == (
        "no calibrate.sh command: it decodes on 2 pipeline stages, and the fit "
        "cuts each stage's decode steps, whose window holds the stream hold of "
        "the stage's last send and its wait for the stage before, which no label "
        "parts from its own work"
    )
    assert after == []


@pytest.mark.parametrize("pcp", [1, 2])
def test_a_server_over_prefill_context_parallel_ranks_names_the_designed_calibration(
    tmp_path, monkeypatch, capsys, pcp
):
    atom_args = ["-tp", "2", "-pcp", str(pcp)]
    _, command, after = printed(
        tmp_path, monkeypatch, capsys, atom_args, prefill_context_parallel_size=pcp
    )

    if pcp == 1:
        env, script, *_ = parts(command)
        assert (script, env["GPU"]) == (str(lacking.CALIBRATE), "0,1")
        return
    assert command == (
        "no calibrate.sh command: it splits each prefill over 2 prefill "
        "context-parallel ranks, whose step linear law is left to the designed "
        f"calibration: {lacking.CALIBRATE.parent / 'calib' / 'README.md'}"
    )
    assert after == []


@pytest.mark.parametrize("pcp", [1, 2])
def test_a_prefill_side_over_context_parallel_ranks_names_the_designed_calibration(
    tmp_path, monkeypatch, capsys, pcp
):
    # The side's check sets AITER_LOG_LEVEL, restored after it.
    monkeypatch.setenv("AITER_LOG_LEVEL", "WARNING")
    atom_args = ["-tp", "1", "-pcp", str(pcp)]
    _, command, after = printed(
        tmp_path,
        monkeypatch,
        capsys,
        atom_args,
        side="prefill",
        prefill_context_parallel_size=pcp,
    )

    if pcp == 1:
        assert command == (
            "deploy.sh OUT record of the deployment, then compass fit steps "
            "--backend step-linear on each OUT/prefill"
        )
    else:
        assert command == (
            "no fit of this side's records: it splits each prefill over 2 prefill "
            "context-parallel ranks, whose step linear law is left to the designed "
            f"calibration: {lacking.CALIBRATE.parent / 'calib' / 'README.md'}"
        )
    assert after == []


#: Each 1P1D side's transfer config, by its role.
ROLES = {
    side: {"kv_role": role, "kv_connector": "compass"}
    for side, role in drive_run.ROLES.items()
}


@pytest.mark.parametrize("staged", ["prefill", "decode"])
def test_on_pipeline_stages_a_side_pair_s_producer_takes_its_command_and_a_decoder_none(
    tmp_path, monkeypatch, staged
):
    # The development template's prefill side runs PP4 x TP1, eager.
    config = deployment(tmp_path, max_num_seqs=8, capture_sizes=[1, 2, 4, 8]).config
    sides = {}
    for side, kv in ROLES.items():
        args = ["--model", str(tmp_path), "-tp", "1"]
        resolved = SimpleNamespace(**vars(config) | {"kv_transfer_config": kv})
        if side == staged:
            args += ["-pp", "4", "--enforce-eager"]
            vars(resolved).update(pipeline_parallel_size=4, enforce_eager=True)
        sides[side] = lacking.calibrate_inputs(args, resolved)
    # Its calibration config by name, among the configs, of the model's
    # architecture; the node's own variables unset.
    monkeypatch.setattr(lacking, "PAIR", tmp_path)
    model = json.loads((tmp_path / "config.json").read_text())["architectures"]
    (tmp_path / "cell.json").write_text(json.dumps({"architecture": model[0]}))
    for name in lacking.PAIR_ENV[1:]:
        monkeypatch.delenv(name, raising=False)
    given = "o", "cell", sides, [], 8

    if staged == "decode":
        why = "^it records both sides together and fits both sides' laws from "
        why += "those records, and the decode side: it decodes on 4 pipe"
        with pytest.raises(ValueError, match=why):
            lacking.pair_calibration(*given)
        return
    command, *after = lacking.pair_calibration(*given).split("\n  ")
    env, script, out, config = parts(command)
    assert (script, out, config) == (
        str(lacking.PAIR_CALIBRATE),
        os.path.realpath("o"),
        [str(tmp_path / "cell.json")],
    )
    assert (env["PREFILL_GPU"], env["DECODE_GPU"]) == ("0,1,2,3", "4")
    assert after == [
        (
            "before it runs, set HARNESS_PYTHON and STORE_ENTRY and STORE_RESET and "
            "RAILS, which calibrate.sh requires and this environment does not set"
        ),
        UNKNOWN,
    ]


def test_the_printed_command_runs_as_printed(tmp_path, monkeypatch, capsys):
    _tree(tmp_path)
    stub = tmp_path / "ATOM" / "scripts" / "compass" / "calibrate.sh"
    monkeypatch.setattr(lacking, "CALIBRATE", stub)
    o, atom_args = tmp_path / "o", ["-tp", "2", "--max-num-seqs", "2"]
    bounds = {"capture_sizes": [1, 2, 4], "max_num_seqs": 2}
    _, command, _ = printed(
        tmp_path, monkeypatch, capsys, atom_args, "--out", str(o), **bounds
    )
    # The command states the clients' variables: the shell it runs in has none.
    env = {k: v for k, v in os.environ.items() if k not in lacking.CLIENT_ENV}
    env |= {"LOG": str(tmp_path / "log")}
    env["PATH"] = _path(tmp_path)

    r = subprocess.run(
        ["bash", "-c", command],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert r.returncode == 0, r.stderr
    log = (tmp_path / "log").read_text().splitlines()
    client = "--duration 1800 --stop /real/python"
    traced = "--duration 120 --stop /real/python []"
    assert [line for line in log if line.startswith(("record", "client"))][2:] == [
        f"record --gpu 0,1 --out {o}/cal1-c1",
        f"client {o}/cal1-c1 --traces 256-392 --concurrency 1 {client} [{FIRST_TURN}]",
        f"record --gpu 0,1 --out {o}/cal2-c2",
        f"client {o}/cal2-c2 --traces 256-392 --concurrency 2 {client} [{FIRST_TURN}]",
        f"record --gpu 0,1 --trace --out {o}/trace3-c16",
        f"client {o}/trace3-c16 --traces 256-392 --concurrency 16 {traced}",
        f"record --gpu 0,1 --trace --out {o}/trace4-c4",
        f"client {o}/trace4-c4 --traces 256-392 --concurrency 4 {traced}",
    ]
    inputs = (o / "inputs").read_text().splitlines()
    assert inputs[1:3] == [
        f"atom --model {tmp_path} -tp 2 --max-num-seqs 2",
        "traces /cc/traces.jsonl 256-392",
    ]


@pytest.mark.parametrize("side", ["prefill", "decode"])
def test_a_deployment_side_lacking_its_laws_prints_deploy_sh_record_and_a_fit(
    tmp_path, monkeypatch, capsys, side
):
    # The side's environment alone, and AITER_LOG_LEVEL, which its check sets,
    # restored after it.
    for name in PERFORMANCE_KEYS:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    atom_args = side_args(tmp_path, monkeypatch, side)
    # A tree other than the one the host laws' key states.
    monkeypatch.setattr(compass_run, "atom_digest", lambda: "0" * 64)

    assert checked(pair(tmp_path), side, atom_args) == 1

    out = capsys.readouterr().out
    law = r"^lacking (step linear law|host laws): .*\n  refused: .*\n  made by: (.*)$"
    record = "deploy.sh OUT record of the deployment, then compass fit {} on each "
    record += f"OUT/{side}"
    # The prefill side, a producer, schedules no decode rung its law could
    # lack (`lacking.uncovered_rungs`).
    steps = [("step linear law", record.format("steps --backend step-linear"))]
    assert re.findall(law, out, re.MULTILINE) == [
        *(steps if side == "decode" else []),
        ("host laws", record.format("host")),
    ]
