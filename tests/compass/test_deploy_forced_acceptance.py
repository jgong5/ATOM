# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A graded speculative cell's acceptance, fixed on its real and simulated runs
alike (#4296): each side's ATOM arguments state ``--spec-decode-acceptance-rates``,
and `deploy.sh record` and `deploy.sh run` start every instance with them as
given. A simulated deployment's run file then names no acceptance record, each
instance joins it with the rates its side states, and each engine's hand-in
names the input ``declared`` with them. ATOM resolves each cell's rates as
stated, and its scheduler, over the draws a simulated step makes, counts each
position at its stated rate. A record beside stated rates refuses, naming them.

The rates are #1499's two MTP cells', rounded from its ``real1`` records, as
#4296 registers them. Nothing needs a driver: `deploy.sh` runs on
`test_deploy_sh`'s stubs.
"""

import argparse
import json
import signal
import subprocess

import platforms
import pytest
from test_deploy_measured_acceptance import DPA2, joined, said
from test_deploy_sh import _until, argv, planted  # noqa: F401
from test_drive_run import stub
from test_memory_readings import DOCUMENT
from test_run_measured_acceptance import mtp, recorded
from test_run_speculative_summary import RATES
from test_speculative_step import _serve
from transformers import PretrainedConfig

import atom.config
from atom.model_engine.arg_utils import EngineArgs
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import runfile

#: #1499's MTP cells as #4296 registers them: each one's drafter flags and the
#: rates rounded from its `real1` records.
CELLS = {
    "dpa-mtp1": (mtp(1), [0.75]),
    "tp-mtp3": (mtp(3), [0.73, 0.42, 0.17]),
}


def stated(rates) -> list[str]:
    """ATOM's flag stating `rates`, as a registration writes it."""
    return [RATES, ",".join(map(str, rates))]


def built(tmp_path, prefill, decode, *more) -> dict:
    """The run file `deploy.sh run` builds with a step stub and the flags
    `more`, for a prefill and a decode instance started with ATOM's arguments
    `prefill` and `decode`."""
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)
    parser.add_argument("--acceptance-record")
    store = tmp_path / "store"
    flags = ["--step-stub", stub(tmp_path), "--store", str(store), *more]
    flags += platforms.flags(store, DOCUMENT, tmp_path)
    model = ["--model", str(tmp_path)]
    return runfile.prefill_decode(
        parser.parse_args(flags), [*model, *prefill], [*model, *decode], "intra_node"
    )


@pytest.mark.parametrize("cell", CELLS)
def test_atom_resolves_each_cell_s_rates_and_its_scheduler_counts_them(
    monkeypatch, cell
):
    drafts, rates = CELLS[cell]
    monkeypatch.setattr(
        atom.config, "get_hf_config", lambda *a, **k: PretrainedConfig()
    )
    parser = argparse.ArgumentParser()
    EngineArgs.add_cli_args(parser)
    args = parser.parse_args([*drafts, *stated(rates)])
    spec = EngineArgs.from_cli_args(args)._get_engine_kwargs()["speculative_config"]

    assert spec.synthetic_acceptance_rates == rates
    distribution, _ = _serve(spec.synthetic_acceptance_rates)
    n = sum(distribution.values())
    assert n > 1000
    for i, rate in enumerate(rates):
        seen = sum(v for a, v in distribution.items() if a > i) / n
        assert abs(seen - rate) < 4 * (rate * (1 - rate) / n) ** 0.5


@pytest.mark.parametrize("cell", CELLS)
def test_a_run_file_of_two_stating_sides_names_no_record_and_each_joins_with_them(
    monkeypatch, tmp_path, cell
):
    drafts, rates = CELLS[cell]
    prefill = [*drafts, *stated(rates)]
    decode = [*drafts, *DPA2, *stated(rates)]

    run = built(tmp_path, prefill, decode)

    assert compass_run.ACCEPTANCE_RECORD not in run
    for side, atom_args in (("P", prefill), ("D", decode)):
        served = joined(monkeypatch, tmp_path, run, side, atom_args)
        assert served.count(RATES) == 1, side
        assert runfile._engine_args(served).spec_decode_acceptance_rates == rates
        declared = {"flag": RATES, "value": rates, "method": "declared"}
        assert said(monkeypatch, served, run) == declared, side


def test_a_record_beside_stated_rates_refuses_naming_them(monkeypatch, tmp_path):
    record, *_ = recorded(monkeypatch, tmp_path, [0.7], rank=0)
    refusal = (
        "^the decode instance: --acceptance-record states the acceptance, and "
        "ATOM's arguments state --spec-decode-acceptance-rates too$"
    )

    with pytest.raises(ValueError, match=refusal):
        built(
            tmp_path,
            mtp(1),
            [*mtp(1), *stated([0.75])],
            "--acceptance-record",
            str(record),
        )


@pytest.mark.parametrize("cmd", ["run", "record"])
def test_deploy_starts_every_instance_with_the_rates_its_side_states(
    tmp_path, planted, cmd  # noqa: F811
):
    """TP MTP3's flags and rates on both sides, simulated and real: each
    instance's command carries them as given, once, and the deployment's
    run.json names them in its command line; a simulated run file names no
    record."""
    env, flags = planted
    drafts, rates = CELLS["tp-mtp3"]
    atom_args = [*drafts, *stated(rates)]
    words = argv(tmp_path, flags if cmd == "run" else ["--gpu", "0,1"], atom_args)
    words[3] = cmd
    at = words.index("--router")
    words[at:at] = atom_args
    d = tmp_path / "d"
    script = subprocess.Popen(
        words, env=env, cwd=tmp_path, stdout=subprocess.PIPE, text=True
    )
    try:
        _until(d / "server.json", script)
    finally:
        script.send_signal(signal.SIGTERM)
        out, _ = script.communicate(timeout=60)

    assert script.returncode == 0, out
    for side in ("prefill", "decode"):
        seen = json.loads((d / f"{side}.argv.json").read_text())
        assert seen[0] == cmd, side
        given = seen[seen.index("--") + 1 :]
        assert given[:-2] == ["--model", str(tmp_path), *atom_args], side
        assert given[-2] == "--kv-transfer-config", side
    command = json.loads((d / "run.json").read_text())["command"]
    assert command.count(RATES) == 2
    assert {command[k + 1] for k, w in enumerate(command) if w == RATES} == {
        "0.73,0.42,0.17"
    }
    if cmd == "run":
        run = json.loads((d / "run_file.json").read_text())
        assert compass_run.ACCEPTANCE_RECORD not in run
