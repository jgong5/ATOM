# SPDX-License-Identifier: MIT
"""A simulated LMCache tier answers `KVConnectorFactory.loads_early` as ATOM's
own scheduler for it does: no early load. The engine asks it at start-up
(`progress_doorbell.serve`), off the scheduler class the registry names,
before any connector is built."""

import importlib
from types import SimpleNamespace

import pytest

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory


@pytest.mark.parametrize("name", ["lmcache_mp", "lmcache_offload"])
def test_a_simulated_lmcache_tier_loads_nothing_early(monkeypatch, name):
    monkeypatch.setattr(
        KVConnectorFactory, "_registry", dict(KVConnectorFactory._registry)
    )
    importlib.import_module(f"compass.engines.atom.kv.{name}").substitute()
    config = SimpleNamespace(kv_transfer_config={"kv_connector": name})

    assert KVConnectorFactory._registry[name]["scheduler_module"].startswith(
        "compass.engines.atom.kv."
    )
    assert KVConnectorFactory.loads_early(config) is False
