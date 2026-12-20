# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`refusing` exits with a command's name and the message of a refusal it
raises, each layer's own a `Refusal`, while a JSON decode error keeps its
traceback."""

import json

import pytest

from compass.cost.artifacts import ArtifactRefusal
from compass.cost.refusal import Refusal, refusing
from compass.cost.spec.rules import SpecRefusal
from compass.engines.atom.drive.gpu import GpuRefusal


class Planted(Refusal):
    """A refusal of a layer the command table does not know."""


@pytest.mark.parametrize("layer", [ArtifactRefusal, SpecRefusal, GpuRefusal])
def test_each_layer_s_refusal_is_a_refusal(layer):
    assert issubclass(layer, Refusal)


@pytest.mark.parametrize("refused", [Planted("no"), ValueError("no"), OSError("no")])
def test_a_refusal_exits_with_the_command_s_name_and_its_message(refused):
    def main(argv):
        raise refused

    with pytest.raises(SystemExit, match="^compass fit steps: no$"):
        refusing("compass fit steps", main, [])


def test_a_json_decode_error_keeps_its_traceback():
    with pytest.raises(json.JSONDecodeError):
        refusing("compass fit steps", lambda argv: json.loads("{"), [])
