# SPDX-License-Identifier: MIT
"""Under COMPASS_SIM_STATE_PD a simulated Qwen3.8 P/D instance keeps the GDN
state checkpoints of an instance with no connector (fork slots, as Cell A's),
as the ATOM the Cell B design was simulated on did: ATOM's
`Qwen4ExpMetadataBuilder._wants_paged_checkpoints` takes PAGE-image
checkpoints for any configured transfer, the path of the offload tiers it
admits, not of the P/D transfer it refuses (`qwen_pd_checkpoints_unconnected`).
A stand-in builder answers as ATOM's does: PAGE checkpoints for any transfer.
"""

from types import SimpleNamespace

import pytest

from atom.compass.runner import overrides


def config(connector="compass"):
    kv = {"kv_connector": connector, "kv_role": "kv_producer"} if connector else {}
    return SimpleNamespace(kv_transfer_config=kv)


@pytest.mark.parametrize(
    "switch, connector, paged",
    [
        ("qwen4_exp", "compass", False),
        ("", "compass", True),
        ("qwen4_exp", "mooncake", True),
        ("qwen4_exp", None, False),
    ],
)
def test_only_the_admitted_transfer_keeps_unconnected_checkpoints(
    monkeypatch, switch, connector, paged
):
    class Builder:
        def _wants_paged_checkpoints(self, cfg):  # ATOM's rule
            return bool(cfg.kv_transfer_config)

    monkeypatch.setenv("COMPASS_SIM_STATE_PD", "qwen4_exp")
    overrides.qwen_pd_checkpoints_unconnected(config("compass"), Builder)
    overrides.qwen_pd_checkpoints_unconnected(config("compass"), Builder)  # once
    monkeypatch.setenv("COMPASS_SIM_STATE_PD", switch)
    assert Builder()._wants_paged_checkpoints(config(connector)) is paged


def test_the_switch_off_installs_nothing(monkeypatch):
    class Builder:
        def _wants_paged_checkpoints(self, cfg):
            return bool(cfg.kv_transfer_config)

    atoms = Builder._wants_paged_checkpoints
    monkeypatch.delenv("COMPASS_SIM_STATE_PD", raising=False)
    overrides.qwen_pd_checkpoints_unconnected(config("compass"), Builder)
    assert Builder._wants_paged_checkpoints is atoms
