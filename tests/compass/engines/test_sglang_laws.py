# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The key of SGLang's step law: what of a server's start is in it."""

from types import SimpleNamespace as NS

import pytest
from test_sglang_memory import server_args

from compass.engines.sglang import laws

RESOLVED = dict.fromkeys(laws.STATED, "a")
ENVS = NS()


def _key(resolved=(), graphs=(1, 2), image="sha256:a", **given):
    resolved = {**RESOLVED, **dict(resolved)}
    config = NS(decode=NS(bs=[*graphs]))
    view = NS(**resolved, cuda_graph_config=config)
    return laws.key(server_args(**given), view, ENVS, image)


@pytest.mark.parametrize("name", laws.STATED)
def test_the_key_states_an_argument_as_sglang_resolves_it(name):
    assert _key()[name] == "a" and _key({name: "b"})[name] == "b"


def test_the_key_moves_with_all_that_may_move_a_steps_time(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text("{}")
    plain = _key()
    other = server_args()
    other.model_path = str(tmp_path)
    view = NS(**RESOLVED, cuda_graph_config=NS(decode=NS(bs=[1, 2])))
    keys = [_key(graphs=(1, 2, 4)), _key(image="sha256:b")]
    keys += [laws.key(other, view, ENVS, "sha256:a")]
    keys += [_key(lora_target_modules=["q"]), _key(disable_decode_cuda_graph=True)]
    monkeypatch.setenv("SGLANG_USE_AITER", "0")
    keys += [_key()]
    assert all(key != plain for key in keys)


def test_the_key_leaves_out_what_a_record_states_and_what_moves_no_time(monkeypatch):
    plain = _key()
    monkeypatch.setenv("AITER_JIT_DIR", "/kernels")
    recorded = {"max_running_requests": 4, "schedule_policy": "lpm"}
    assert _key(**recorded, mem_fraction_static=0.7, log_level="warning") == plain


def test_sglang_has_the_arguments_the_key_names():
    pytest.importorskip("sglang")
    import msgspec
    from sglang.srt.server_args import ServerArgs

    held = {field.name for field in msgspec.structs.fields(ServerArgs)}
    assert {*laws.STATED, "cuda_graph_config"} | laws.RECORDED <= held
