# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`carried.match` takes the carried readings at a run's key, or refuses
naming the nearest item and the fields it differs in, an engine config's by
name, with no engine imported."""

import json

import pytest

from compass.cost.artifacts import ArtifactRefusal, Key, Kind, differ
from compass.cost.memory.carried import match

ENGINE = {"block_size": 16, "max_num_seqs": 64}


def key(**engine) -> Key:
    return Key.of(
        Kind.MEMORY_READINGS,
        model="sha256:00",
        dp=1,
        pp=1,
        pcp=1,
        tp=1,
        enable_expert_parallel=False,
        enable_dp_attention=False,
        decode_context_parallel_size=1,
        engine_config=json.dumps(ENGINE | engine, sort_keys=True),
        device="mi355x",
        software_stack="rocm",
        ptl="ptl",
        torch="torch",
    )


def test_an_equal_key_returns_its_item():
    item = {"key": key().values, "members": {}}

    assert match([{"key": key(block_size=1).values}, item], key(), "w", "r") is item


def test_a_key_differing_in_one_engine_config_name_refuses_naming_it():
    held = [{"key": key(max_num_seqs=1).values, "law": "law.json"}]

    with pytest.raises(ArtifactRefusal) as refused:
        match(held, key(), "no entry", "measure it")
    assert refused.value.what == (
        "no entry, and the readings law.json carries differ in "
        "engine_config.max_num_seqs"
    )
    assert refused.value.remedy == "measure it"


def test_the_nearest_item_without_a_law_is_named_by_index():
    held = [{"key": key(block_size=1, max_num_seqs=1).values}]
    held.append({"key": key(block_size=1).values})

    with pytest.raises(ArtifactRefusal, match=r"readings item 1 carries differ in"):
        match(held, key(), "no entry", "measure it")


def test_nothing_carried_refuses_by_name():
    with pytest.raises(ArtifactRefusal, match="no entry, and the run file carries no"):
        match((), key(), "no entry", "measure it")


def test_an_engine_config_that_is_not_a_json_object_is_named_whole():
    ours, theirs = key().values, key().values | {"engine_config": "replay-mns48"}

    assert differ(ours, theirs) == ["engine_config"]


def test_an_engine_config_differing_only_in_form_is_named_whole():
    ours = key().values
    theirs = ours | {"engine_config": json.dumps(ENGINE | {"max_num_seqs": 64.0})}

    assert differ(ours, theirs) == ["engine_config"]
