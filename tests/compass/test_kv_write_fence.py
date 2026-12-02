# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM #4064's write-request fence through the simulated connector: decode's
write request leaves once the forwards launched before its admission are done
on the device, as Mooncake's write-request thread polls their stream event,
not after the device has run the forward the engine dispatches next (the old
synchronize, ``ATOM_PD_WRITE_EVENT_FENCE=0``, which `test_kv_remote_prefill.py`
keeps)."""

import ast
import pathlib
from types import SimpleNamespace

import pytest
from conftest import atom_config_double
from test_kv_remote_prefill import (  # noqa: F401  (geometry, the module fixture)
    KV,
    PROMPT,
    L,
    at,
    connector,
    geometry,
    runtime,
    scheduler_with,
)
from test_kv_simulated_connector import PEAKS, model_for

from atom.compass.kv import TRANSFER_KEY, WRITE_REQ_KEY
from atom.compass.kv.connector import WRITE_FENCE_POLL_S
from atom.kv_transfer import disaggregation
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.utils import clock

#: What the router relays to decode from a finished prefill, as far as the
#: write request reads it.
RELAYED = {
    "do_remote_prefill": True,
    "do_remote_decode": False,
    "remote_engine_id": "compass-simulated",
    "remote_pp_size": 1,
    "block_size": 4,
    "dcp_size": 1,
    "dp_rank": 0,
}


def test_the_fence_poll_is_mooncakes():
    """The connector restates `WRITE_FENCE_POLL_S`: its package imports no
    device runtime, which Mooncake's connector does."""
    source = (
        pathlib.Path(disaggregation.__file__).parent
        / "mooncake"
        / "mooncake_connector.py"
    ).read_text()
    (value,) = [
        node.value.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", None) == "WRITE_FENCE_POLL_S"
    ]
    assert value == WRITE_FENCE_POLL_S


@pytest.mark.parametrize("dp", [1, 2])
def test_a_write_request_leaves_at_its_fence_not_after_the_next_forward(
    geometry, monkeypatch, seq_factory, dp  # noqa: F811
):
    """At once when the forwards launched so far are done on the device, else
    at the first fence poll past their end; no forward of the admission step,
    nor at DP width two the group's dummy, is waited for."""
    model = model_for(geometry, PEAKS[0])
    address = f"inproc://write-fence-{dp}"
    rt_p, rt_d = runtime("engine-P"), runtime("engine-D")
    keep = connector(rt_p, monkeypatch, model, kv_role="kv_producer", address=address)
    monkeypatch.setattr(clock, "_installed", rt_d)
    half = KVConnectorFactory.create_connector(
        atom_config_double(
            kv_transfer_config={
                "kv_connector": "compass",
                "kv_role": "kv_consumer",
                TRANSFER_KEY: model,
                WRITE_REQ_KEY: address,
            },
            parallel_config=SimpleNamespace(
                data_parallel_rank=0, data_parallel_size=dp
            ),
        ),
        role="scheduler",
    )
    monkeypatch.setattr(clock, "_installed", None)
    d = scheduler_with(half)
    at(rt_d, 1.0)
    half.device_done(0.5)  # a forward long done
    d.add(seq_factory(PROMPT, kv_transfer_params=dict(RELAYED, transfer_id="x")))
    d.schedule()
    assert rt_d.send_log == [(KV, 0, 1.0 + L)], "posted at once"
    at(rt_d, 2.0)
    half.device_done(2.0 + 2.5 * WRITE_FENCE_POLL_S)  # a forward still on the device
    d.add(seq_factory(PROMPT, kv_transfer_params=dict(RELAYED, transfer_id="y")))
    d.schedule()
    assert rt_d.send_log == [(KV, 1, 2.0 + 3 * WRITE_FENCE_POLL_S + L)]
    del keep  # prefill's end, bound until decode has sent


def test_the_fence_follows_its_switch(geometry, monkeypatch):  # noqa: F811
    """``ATOM_PD_WRITE_EVENT_FENCE=0`` keeps the old synchronize."""
    model = model_for(geometry, PEAKS[0])
    for value, fenced in (("1", True), ("0", False)):
        monkeypatch.setenv("ATOM_PD_WRITE_EVENT_FENCE", value)
        address = f"inproc://write-fence-switch-{value}"
        rt_p, rt_d = runtime("engine-P"), runtime("engine-D")
        keep = connector(
            rt_p, monkeypatch, model, kv_role="kv_producer", address=address
        )
        half = connector(
            rt_d, monkeypatch, model, kv_role="kv_consumer", address=address
        )
        assert half._fenced is fenced
        del keep
