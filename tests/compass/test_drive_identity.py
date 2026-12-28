# SPDX-License-Identifier: MIT
"""run.json's identity. The source digest and aiter's commit are read off
planted git checkouts, the host key off the engine file of a step record, and
the device off a planted `rocm-smi`.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest
import torch

from compass.cost import node
from compass.cost.artifacts.publishing import run_fields
from compass.cost.node import GpuRefusal, stack_key
from compass.engines.atom.drive import identity as drive
from compass.engines.atom.run import atom_digest, host_cpu

GIT = shutil.which("git")
CARD = {
    "Card Series": "AMD Instinct MI308X",
    "Card Model": "0x74a2",
    "Card SKU": "M3080202",
    "Node ID": "9",
    "GFX Version": "gfx942",
    "PCI Bus": "0000:0A:00.0",
}
ARGV = ["compass", "record", "--gpu", "7", "--out", "d", "--", "--model", "m"]
#: An engine file's fields that a host key states, and three that it does not.
KEYED = {"tensor_parallel_size": 1, "kv_cache_dtype": "bf16", "ladder": [1, 2, 4, 8]}
UNKEYED = {
    "max_num_seqs": 8,
    "num_kvcache_blocks": 4096,
    "enable_prefix_caching": False,
}
MACHINES = Path(__file__).parents[2] / "tests/compass/machines"

pytestmark = pytest.mark.skipif(GIT is None, reason="needs git")


def _git(tree, *argv):
    return subprocess.run(
        [GIT, "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@t", *argv],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _checkout(tree, tag=None):
    tree.mkdir()
    (tree / "a.py").write_text("a = 1\n")
    for argv in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "s"]):
        _git(tree, *argv)
    if tag:
        _git(tree, "tag", tag)
    return tree


@pytest.fixture
def planted(tmp_path, monkeypatch):
    trees = {
        "atom": _checkout(tmp_path / "atom"),
        "aiter": _checkout(tmp_path / "aiter", "v0"),
    }
    monkeypatch.setattr(drive, "module_root", lambda module: str(trees[module]))
    monkeypatch.setattr(node, "module_root", lambda module: str(trees[module]))
    monkeypatch.setattr(node, "PCI", str(tmp_path / "pci"))
    (tmp_path / "rocm" / ".info").mkdir(parents=True)
    (tmp_path / "rocm" / ".info" / "version").write_text("7.2.4\n")
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm"))
    monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 27, 7))
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "cards.json").write_text(json.dumps({"card6": CARD, "card7": CARD}))
    (bindir / "rocm-smi").write_text(f"#!/bin/sh\ncat {bindir / 'cards.json'}\n")
    (bindir / "rocm-smi").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text('{"hidden_size": 8}')
    engine_file = tmp_path / "steps" / "dp0.engine.json"
    engine_file.parent.mkdir()
    engine_file.write_text(json.dumps(KEYED | UNKEYED))
    return trees, (engine_file, str(tmp_path / "model"))


def test_the_identity_holds_its_entries_and_no_workload(planted, tmp_path):
    trees, served = planted
    config = (tmp_path / "model" / "config.json").read_bytes()
    run = drive.identity(*served, ARGV)
    assert run == {
        "format_version": drive.FORMAT_VERSION,
        "argv": ARGV,
        "source": run["source"],
        "host_key": {
            "host_cpu": host_cpu(),
            "atom": atom_digest(),
            "model": f"sha256:{hashlib.sha256(config).hexdigest()}",
            "engine": KEYED,
        },
        "device": [],
        "ptl": "disabled",
        "stack": {
            "rocm": "7.2.4",
            "aiter": _git(trees["aiter"], "rev-parse", "--short=9", "HEAD"),
            "rccl": "2.27.7",
            "torch": torch.__version__,
        },
        "profiled": False,
    }
    json.dumps(run)


def test_the_source_digest_is_the_tree_git_archive_ships(planted):
    trees, served = planted
    source = drive.identity(*served, ARGV)["source"]
    assert source["revision"] == _git(trees["atom"], "rev-parse", "HEAD^{tree}")
    assert (source["revision_kind"], source["dirty"]) == ("tree", 0)

    (trees["atom"] / "a.py").write_text("a = 2\n")
    (trees["aiter"] / "a.py").write_text("a = 2\n")
    run = drive.identity(*served, ARGV)
    assert (run["source"]["revision"], run["source"]["dirty"]) == (
        source["revision"],
        1,
    )
    commit = _git(trees["aiter"], "rev-parse", "--short=9", "HEAD")
    assert run["stack"]["aiter"] == f"{commit}-dirty"

    _git(trees["atom"], "commit", "-qam", "edit")
    assert drive.identity(*served, ARGV)["source"]["revision"] != source["revision"]


def test_aiter_s_commit_is_read_at_the_length_every_machine_spec_pins(planted):
    trees, served = planted
    pins = {
        json.loads(spec.read_text())["device"]["software_pinned_to"]["aiter"]
        for spec in MACHINES.glob("*.json")
    }
    assert {len(pin) for pin in pins} == {node.AITER_ABBREV}
    # This checkout's own abbreviation is shorter, as a shallow clone's is.
    assert len(_git(trees["aiter"], "rev-parse", "--short", "HEAD")) < len(pins.pop())

    aiter = drive.identity(*served, ARGV)["stack"]["aiter"]
    assert aiter == _git(trees["aiter"], "rev-parse", "--short=9", "HEAD")


def test_an_aiter_root_git_cannot_name_refuses_naming_it(
    planted, tmp_path, monkeypatch
):
    trees, served = planted
    roots = {**trees, "aiter": tmp_path / "plain"}
    roots["aiter"].mkdir()
    monkeypatch.setattr(node, "module_root", lambda module: str(roots[module]))

    named = f"git names no commit at {roots['aiter']}: "
    with pytest.raises(ValueError, match="^" + re.escape(named)):
        drive.identity(*served, ARGV)


def test_each_named_gpu_is_recorded_with_its_model(planted):
    *_, served = planted
    model = {"name": "MI308X", "arch": "gfx942", "bus": "0000:0a:00.0"}
    assert drive.identity(*served, ARGV, (7, 6))["device"] == [
        {"index": 7, **model},
        {"index": 6, **model},
    ]
    with pytest.raises(GpuRefusal, match=r"^rocm-smi lists no GPU \[8\]"):
        drive.identity(*served, ARGV, (7, 8))


def test_the_named_cards_ptl_state_is_recorded(planted, tmp_path):
    *_, served = planted
    ptl = tmp_path / "pci" / CARD["PCI Bus"].lower() / "ptl"
    ptl.mkdir(parents=True)
    (ptl / "ptl_enable").write_text("enabled\n")
    assert drive.identity(*served, ARGV, (7, 6))["ptl"] == "enabled"


#: rocm-smi's listing of GPU 0 in compass-next:nightly-20261013 on an MI355X node.
MI355X_CARD = {
    "Card Series": "AMD Radeon Graphics",
    "Card Model": "0x75a3",
    "Card Vendor": "Advanced Micro Devices, Inc. [AMD/ATI]",
    "Card SKU": "N/A",
    "Subsystem ID": "0x75a3",
    "Device Rev": "0x00",
    "Node ID": "3",
    "GUID": "42583",
    "GFX Version": "gfx950",
}


@pytest.mark.parametrize(
    "card, machine",
    [(CARD, "mi308x-node1"), (CARD, "mi308x-node2"), (MI355X_CARD, "mi355x-node2")],
)
def test_each_machine_s_listing_names_the_device_its_spec_states(
    monkeypatch, card, machine
):
    listing = {"--showbus": {"card0": {"PCI Bus": "0000:0A:00.0"}}}
    monkeypatch.setattr(
        node, "smi", lambda *args: json.dumps(listing.get(args[0], {"card0": card}))
    )
    spec = json.loads((MACHINES / f"{machine}.json").read_text())["device"]
    assert node._device((0,)) == [
        {"index": 0, "name": spec["name"], "arch": spec["arch"], "bus": "0000:0a:00.0"}
    ]


def test_each_gpu_names_its_card_s_bus_which_no_key_or_fit_reads(planted, tmp_path):
    *_, served = planted
    cards = {"card6": {**CARD, "PCI Bus": "0000:0B:00.0"}, "card7": CARD}
    (tmp_path / "bin" / "cards.json").write_text(json.dumps(cards))
    run = drive.identity(*served, ARGV, (7, 6))
    buses = [(gpu["index"], gpu["bus"]) for gpu in run["device"]]
    assert buses == [(7, "0000:0a:00.0"), (6, "0000:0b:00.0")]

    # A run on other cards of the same platform keys and fits as this one.
    moved = {**run, "device": [{**g, "bus": "0000:ff:00.0"} for g in run["device"]]}
    assert run_fields(moved) == run_fields(run)
    assert stack_key(run["stack"], moved["device"]) == stack_key(
        run["stack"], run["device"]
    )


def test_a_card_neither_its_series_nor_its_model_names_refuses_naming_both(
    monkeypatch,
):
    card = {**MI355X_CARD, "Card Model": "0x75a0"}
    monkeypatch.setattr(node, "smi", lambda *args: json.dumps({"card3": card}))
    with pytest.raises(GpuRefusal) as refused:
        node._device((3,))
    assert str(refused.value) == (
        "GPU 3 is AMD Radeon Graphics with model 0x75a0, which no machine spec names"
    )


def test_a_phase_is_recorded_in_wall_and_monotonic_time_and_ends_when_it_does():
    phases = {}
    with drive.phase(phases, "warm-up"):
        assert "end" not in phases["warm-up"]
        time.sleep(0.01)
    with drive.phase(phases, "measuring"):
        time.sleep(0.01)
    for edges in phases.values():
        for clock in ("wall", "monotonic"):
            assert edges["start"][clock] < edges["end"][clock]
    assert (
        phases["warm-up"]["end"]["monotonic"]
        <= phases["measuring"]["start"]["monotonic"]
    )


def read_marked(monkeypatch, marker):
    """`identity._ptl` as it is, touching the file `marker` once it has read."""
    real = drive._ptl

    def ptl(*args):
        try:
            return real(*args)
        finally:
            Path(marker).touch()

    monkeypatch.setattr(drive, "_ptl", ptl)


@pytest.mark.parametrize("gpus, to", [((7,), "enabled"), ((6, 7), "mixed")])
def test_a_ptl_watch_names_each_change_from_when_its_file_exists(
    planted, tmp_path, monkeypatch, gpus, to
):
    """A change before the file exists goes unnamed; GPU 7's after it is named,
    by the reading as the block ends at the latest; cards that disagree read
    as mixed."""
    cards = {"card6": {**CARD, "PCI Bus": "0000:0B:00.0"}, "card7": CARD}
    (tmp_path / "bin" / "cards.json").write_text(json.dumps(cards))
    pci = tmp_path / "pci"
    enable = [pci / c["PCI Bus"].lower() / "ptl/ptl_enable" for c in cards.values()]
    for path in enable:
        path.parent.mkdir(parents=True)
        path.write_text("enabled\n")
    monkeypatch.setattr(drive, "PTL_POLL_S", 0.01)
    read_marked(monkeypatch, tmp_path / "read")
    ready = tmp_path / "server.json"
    with drive.ptl_changes(gpus, ready):
        pass
    assert not (tmp_path / "read").exists()
    with drive.ptl_changes(gpus, ready) as changes:
        for path in enable:
            path.write_text("disabled\n")
        ready.touch()
        for _ in range(1000):
            if (tmp_path / "read").exists():
                break
            time.sleep(0.01)
        # Renamed over whole, so no reading finds the file empty, as on sysfs.
        staged = enable[1].with_name("ptl_enable.new")
        staged.write_text("enabled\n")
        staged.replace(enable[1])

    assert [(c["from"], c["to"]) for c in changes] == [("disabled", to)]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", changes[0]["at"])


def test_a_ptl_watch_whose_reading_failed_raises_as_its_block_ends(planted, tmp_path):
    ready = tmp_path / "server.json"
    ready.touch()
    with pytest.raises(KeyError, match="card8"), drive.ptl_changes((8,), ready):
        pass
