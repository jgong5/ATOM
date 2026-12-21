# SPDX-License-Identifier: MIT
"""A module that bound a `torch._C` device getter before a capture declared its
device answers as the capture declares, as one that bound it after does.

aiter's FlyDSL stream shim binds the raw-stream getter as it imports, and a
run's lazy trace process imports aiter before its capture installs
(`on_arch.declare`). The declarations are process-global, so the capture runs
in a process of its own, with a stand-in for the shim on each side of it.
"""

import json
import os
import pathlib
import subprocess
import sys

TREE = pathlib.Path(__file__).resolve().parents[2]

#: aiter's `tensor_shim` as far as its device and stream go: the getters bound
#: as it imports.
SHIM = """
import torch

_get_current_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_get_device = torch._C._cuda_getDevice


def answers(index=0):
    return [_get_current_raw_stream(index), _get_device()]
"""

CAPTURE = f"""
import json, sys, types
import torch
from compass.engines.atom.capture import driverless


def shim(name):
    module = types.ModuleType(name)
    exec({SHIM!r}, module.__dict__)
    sys.modules[name] = module
    return module


def answers(module):
    try:
        return module.answers()
    except Exception as why:  # the getter asked HIP for a device
        return f"{{type(why).__name__}}: {{why}}"


before = shim("shim_before")
driverless.install(sys.argv[1], "gfx942")
after = shim("shim_after")
side = torch.cuda.Stream()
with torch.cuda.stream(side):
    on_side = {{"before": answers(before), "after": answers(after)}}
print(json.dumps({{
    "main": {{"before": answers(before), "after": answers(after)}},
    "side": on_side,
    "streams": [driverless.main_stream.cuda_stream, side.cuda_stream],
}}))
"""


def test_a_shim_bound_before_the_capture_answers_its_streams_as_one_bound_after(
    tmp_path,
):
    env = {**os.environ, "PYTHONPATH": str(TREE)}
    done = subprocess.run(
        [sys.executable, "-c", CAPTURE, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env=env,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    seen = json.loads(done.stdout.splitlines()[-1])
    main, side = seen["streams"]
    assert main != side
    # The current stream's handle on each, and the declared device's index.
    assert seen["main"] == {"before": [main, 0], "after": [main, 0]}
    assert seen["side"] == {"before": [side, 0], "after": [side, 0]}
