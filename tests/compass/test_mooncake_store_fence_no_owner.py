# SPDX-License-Identifier: MIT
"""Not gradeable (#5384's #4672 what-if): with ``COMPASS_STORE_LOAD_FENCE`` and
no Store owner model (no LP fabric), a load runs on `FencedLanes`: its gets at
the fence's law, then its window's unpack kernel, landing at their sum when no
forward is queued on the device stream."""

import json
import math

import pytest
from test_mooncake_store_shell import (  # noqa: F401
    CHUNKS,
    STEP,
    STORE_S,
    Engine,
    _answered,
    _save,
    _seq,
    factory,
)

from atom.compass.kv import mooncake_store as shell_mod

LAW = {"window": 630, "load_s": [2.0**-9, 2.0**-11], "kernel_s": 2.0**-10}


def test_a_fenced_load_without_the_owner_model_lands_at_its_gets_and_kernel(
    tmp_path, monkeypatch, factory  # noqa: F811
):
    law = tmp_path / "fence.json"
    law.write_text(json.dumps(LAW))
    monkeypatch.setenv(shell_mod.LOAD_FENCE, str(law))
    engine = Engine(tmp_path, monkeypatch)
    shell, rt = engine.shell, engine.rt
    assert shell._getfab is None and shell._fence is shell._lanes
    client = shell._inner._lookup_client
    _save(shell, _seq(1))
    stored = STORE_S[0] + CHUNKS * STORE_S[1]
    while rt.now < stored + 3 * STEP:
        engine.step()
    b = _seq(2)
    assert client.submit(b, "2")
    _answered(engine, client, "2")
    assert shell.get_num_new_matched_tokens(b)[1]
    shell.update_state_after_alloc(b)
    sent = rt.now
    shell.build_connector_meta()
    loaded = sent + LAW["load_s"][0] + CHUNKS * LAW["load_s"][1] + LAW["kernel_s"]
    assert shell.next_load_end() == pytest.approx(loaded)
    rt.next_event(shell.next_load_end())
    shell.land_due()
    assert shell.next_load_end() == math.inf
    assert shell._fence.fences["kernels"] == 1
    assert engine.finish()["refusals"] == []
