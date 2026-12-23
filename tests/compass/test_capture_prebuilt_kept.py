# SPDX-License-Identifier: MIT
"""A capture on a declared arch loads aiter's prebuilt JIT modules and answers
aiter's MLA planner the declared arch, as a simulated server does
(`driverless._prebuilt_kept`, `driverless._mla_arch_as`).

`driverless.install` declares the arch to aiter as `on_arch` does, and a
capture runs no kernel either: the device is hidden and every tensor is fake.
On gfx1250 aiter would rebuild each prebuilt module holding no gfx1250 code,
which this image's compiler cannot, so a Kimi capture's MLA builder, sizing
its buffers through `module_mla_metadata`'s host functions, lost its build;
and with no device the planner's own arch probe aborts the process on any arch.
A `trace ops` runner (`forward.Tracer`), here on DeepSeek-V4.1-Flash's
config, keeps the image's module and sizes as the server does.
"""

import json
import os
import re
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest
from test_capture_v41_flash import CONFIG, TP

from compass.engines.atom.drive.on_arch import TREE

#: A `trace ops` runner on a declared gfx1250, then ATOM's MLA sizing call for
#: Kimi-K3's 64-head FP8 decode; it stops, naming it, where aiter would still
#: rebuild (each call would retry the build).
PROBE = """
import json, sys
from compass.engines.atom.capture import forward
forward.Tracer(sys.argv[1], int(sys.argv[2]), sys.argv[3], arch="gfx1250")
from aiter import dtypes
from aiter.jit import core
from aiter.ops import attention

kept = getattr(core._needs_arch_rebuild, "keeps_prebuilt", False)
if not kept:
    print(json.dumps({"kept": False}))
    sys.exit()
sizes = attention.get_mla_metadata_info_v1(
    256, 1, 64, dtypes.fp8, dtypes.fp8, is_sparse=False, fast_mode=True
)
module = sys.modules["aiter.jit.module_mla_metadata"].__file__
sizes = [str(s) for s, _ in sizes]
print(json.dumps({"kept": True, "module": module, "sizes": sizes}))
"""


def test_a_capture_on_gfx1250_sizes_its_mla_from_the_image_s_module(tmp_path):
    spec = find_spec("aiter")
    jit = Path(next(iter(spec.submodule_search_locations)), "jit")
    so = jit / "module_mla_metadata.so"
    if not so.is_file():
        pytest.skip(f"no prebuilt {so}")
    if b"gfx1250" in set(re.findall(rb"amdhsa--(gfx[0-9a-z]+)", so.read_bytes())):
        pytest.skip(f"{so} holds gfx1250 code: aiter keeps it by itself")
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_bytes(CONFIG.read_bytes())
    (tmp_path / "d").mkdir()

    done = subprocess.run(
        [sys.executable, "-c", PROBE, str(model), str(TP), str(tmp_path / "d")],
        capture_output=True,
        text=True,
        timeout=900,
        cwd=TREE,
        env={**os.environ, "PYTHONPATH": TREE},
        check=False,
    )

    assert done.returncode == 0, done.stderr[-4000:]
    got = json.loads(done.stdout.splitlines()[-1])
    assert got["kept"]
    assert Path(got["module"]).resolve() == so.resolve()
    assert len(got["sizes"]) == 6
    assert "rebuilding for gfx1250" not in done.stderr
