# SPDX-License-Identifier: MIT
"""aiter's prebuilt JIT modules in a process that declares a device's arch
on a host with no driver (`driverless._prebuilt_kept`).

aiter's loader rebuilds a prebuilt module that holds no device code for the
running GPU, and keeps it where it reads no GPU; the declared arch answers that
read. On gfx1250 the image's compiler cannot build aiter's code for it, so a
simulated Kimi-K3 lost every rank at its MLA builder's first sizing
(`get_mla_metadata_info_v1`, which asks `module_mla_metadata`'s host
functions). With no driver no kernel runs, so the image's module is loaded, as
aiter's own GPU-free dry run loads it.

First the swap, on a stand-in aiter. Then aiter itself, each in a process of
its own under `on_arch`: ATOM's MLA sizing on a declared gfx1250 loads the
image's module, and answers as the gfx950 build answers the same call, in a
process where aiter loads that build for gfx950 itself; with a driver, aiter's
check is left to rebuild.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from compass.engines.atom.capture import driverless
from compass.engines.atom.drive.on_arch import TREE

MLA = "module_mla_metadata"


def _stub_aiter(monkeypatch, built: dict) -> types.SimpleNamespace:
    """A stand-in `aiter.jit.core` whose check would rebuild every module, whose
    prebuilt modules hold the device code `built` names by file, and a module
    that bound the check by name, as `aiter.ops.moe_nvfp4` does."""
    asked = []

    def rebuild(md_name):
        asked.append(md_name)
        return True

    core = types.ModuleType("aiter.jit.core")
    core._needs_arch_rebuild = rebuild
    core.get_user_jit_dir = lambda: "/jit"
    core.JIT_LIB_EXT = ".so"
    core._so_offload_archs = lambda so: built.get(so, set())
    jit = types.ModuleType("aiter.jit")
    jit.core = core
    aiter = types.ModuleType("aiter")
    aiter.jit = jit
    bound = types.ModuleType("stub_bound")
    bound._needs_arch_rebuild = rebuild
    own = types.ModuleType("stub_own")
    own._needs_arch_rebuild = lambda md_name: True
    for module in (aiter, jit, core, bound, own):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    logged = []
    monkeypatch.setattr(driverless.logger, "info", lambda *a: logged.append(a))
    return types.SimpleNamespace(
        core=core, bound=bound, own=own, asked=asked, logged=logged
    )


def test_a_declared_arch_keeps_each_prebuilt_module_and_names_it_once(
    monkeypatch,
):
    built = {f"/jit/{MLA}.so": {"gfx942", "gfx950"}, "/jit/m1250.so": {"gfx1250"}}
    aiter = _stub_aiter(monkeypatch, built)

    driverless._prebuilt_kept("gfx1250")

    check = aiter.core._needs_arch_rebuild
    names = (MLA, MLA, "m1250", "module_aiter_core")
    assert [check(name) for name in names] == [False] * 4
    # The module that bound the check by name asks the swapped one; one that
    # holds a check of its own keeps it.
    assert aiter.bound._needs_arch_rebuild is check
    assert aiter.own._needs_arch_rebuild("m") is True
    # aiter's own check, which warns that it rebuilds, is never asked.
    assert aiter.asked == []
    # Named once, and only a module with device code for other arches alone:
    # not one with gfx1250 code, nor a host-only one.
    assert [(a[1], a[2], a[3]) for a in aiter.logged] == [
        (MLA, "gfx942, gfx950", "gfx1250")
    ]


def test_a_second_declaration_swaps_nothing_more(monkeypatch):
    aiter = _stub_aiter(monkeypatch, {})
    driverless._prebuilt_kept("gfx1250")
    kept = aiter.core._needs_arch_rebuild

    driverless._prebuilt_kept("gfx1250")

    assert aiter.core._needs_arch_rebuild is kept


def test_an_aiter_without_the_check_is_left_as_it_is(monkeypatch):
    aiter = _stub_aiter(monkeypatch, {})
    del aiter.core._needs_arch_rebuild

    driverless._prebuilt_kept("gfx1250")

    assert not hasattr(aiter.core, "_needs_arch_rebuild")


#: Run under `on_arch`: ATOM's MLA sizing call over the shapes its builders
#: ask (batch, query length a draft sets, heads a rank, dtypes, sparse), and
#: `module_mla_metadata`'s host functions asked about gfx950 and gfx1250. With
#: an arch in argv[1], aiter's planner reads that arch, as it would on it.
PROBE = """
import itertools, json, os, sys
import torch
from aiter import dtypes
from aiter.jit import core
from aiter.ops import attention as A

so = os.path.join(core.get_user_jit_dir(), "module_mla_metadata" + core.JIT_LIB_EXT)
head = {
    "driver": torch.cuda.is_available(),
    "kept": getattr(core._needs_arch_rebuild, "keeps_prebuilt", False),
    "built": sorted(core._so_offload_archs(so)),
}
if core._needs_arch_rebuild("module_mla_metadata"):  # each call would rebuild
    print(json.dumps({**head, "rebuilds": True}))
    sys.exit(0)
if len(sys.argv) > 1:
    A._mla_cpp_gpu_arch = lambda device_index: sys.argv[1]
    A.get_gfx = lambda: sys.argv[1]
named = {"bf16": dtypes.bf16, "fp8": dtypes.fp8}
sizes = {}
for bs, heads, qo, dt, sparse in itertools.product(
    (1, 64, 256), (16, 32, 64, 96, 128), (1, 4, 5, 8), named, (False, True)
):
    got = A.get_mla_metadata_info_v1(
        bs, qo, heads, named[dt], named[dt], is_sparse=sparse, fast_mode=True
    )
    sizes[f"{bs} {heads} {qo} {dt} {sparse}"] = [[str(s), str(t)] for s, t in got]
ids = {k: A._mla_metadata_dtype_id(v) for k, v in named.items()}
host = {}
for arch, heads, qo, dt, exp in itertools.product(
    ("gfx950", "gfx1250"), (8, 16, 32, 64, 96, 128), (1, 2, 4, 5, 8), ids, (0, 1)
):
    d = ids[dt]
    plan = A.get_mla_decode_head_plan_v1(
        1, heads, qo, qo, d, d, True, False, arch, exp, 0, 512, 1, 1, False,
        False, False, False,
    )
    mult = A.mla_metadata_cluster_multiplier_v1(arch, exp, heads, qo, 1, d, d, d, d)
    host[f"{arch} {heads} {qo} {dt} {exp}"] = [list(plan), mult]
for heads, dim in itertools.product(range(1, 129), (128, 512, 576)):
    host[f"reduce {heads} {dim}"] = A.mla_reduce_v1_supports(heads, dim)
module = sys.modules["aiter.jit.module_mla_metadata"]
print(json.dumps({**head, "module": module.__file__, "sizes": sizes, "host": host}))
"""


def _image_module() -> Path:
    """The image's prebuilt `module_mla_metadata`, read without importing
    aiter, which would resolve its fp8 dtype in this process; skipped where
    the premise fails: a driver here, which declares nothing, no prebuilt
    module, or one that holds gfx1250 code, which aiter keeps by itself."""
    import torch

    if torch.cuda.is_available():
        pytest.skip("a driver here: on_arch declares no device answers")
    spec = importlib.util.find_spec("aiter")
    so = Path(next(iter(spec.submodule_search_locations)), "jit", f"{MLA}.so")
    if not so.is_file():
        pytest.skip(f"no prebuilt {so}")
    archs = set(re.findall(rb"amdhsa--(gfx[0-9a-z]+)", so.read_bytes()))
    if b"gfx1250" in archs or not archs:
        pytest.skip(f"{so} holds {sorted(archs)}: aiter keeps it by itself")
    return so


def _probe(root: Path, arch: str, *argv: str) -> tuple[dict, str]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "mla_probe.py").write_text(PROBE)
    done = subprocess.run(
        [sys.executable, "-m", "compass.engines.atom.drive.on_arch", arch, "-m"]
        + ["mla_probe", *argv],
        capture_output=True,
        check=False,
        text=True,
        timeout=900,
        cwd=root,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([TREE, str(root)])},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.splitlines()[-1]), done.stderr


def test_a_declared_gfx1250_sizes_its_mla_from_the_image_s_module(tmp_path):
    so = _image_module()

    got, err = _probe(tmp_path, "gfx1250")

    # Without the swap aiter would rebuild the module at each call.
    assert not got.get("rebuilds") and got["kept"] and not got["driver"]
    assert Path(got["module"]).resolve() == so.resolve()
    assert "gfx1250" not in got["built"]
    # aiter tried no rebuild, which this image's compiler could not finish.
    assert "rebuilding for gfx1250" not in err


def test_a_declared_gfx1250_reads_what_the_gfx950_build_answers_the_same_call(
    tmp_path,
):
    _image_module()

    kept, _ = _probe(tmp_path / "kept", "gfx1250")
    # The gfx950 build, which aiter's own check loads for gfx950 (it holds
    # gfx950 code), asked the same call: its planner reading gfx1250.
    built, _ = _probe(tmp_path / "built", "gfx950", "gfx1250")
    own, _ = _probe(tmp_path / "own", "gfx950")
    assert not any(p.get("rebuilds") for p in (kept, built, own))

    assert "gfx950" in built["built"] and "gfx1250" not in kept["built"]
    assert kept["module"] == built["module"]
    # Nothing substituted: every size and host answer is the build's own.
    assert kept["sizes"] == built["sizes"]
    assert kept["host"] == built["host"]
    # And gfx1250's: the declared arch reaches the planner, whose rules
    # differ from gfx950's.
    assert kept["sizes"] != own["sizes"]
    rows = [k for k in kept["host"] if k.startswith("gfx1250 ")]
    assert any(kept["host"][k] != kept["host"]["gfx950" + k[7:]] for k in rows)


#: A process that reads a driver declares the arch to aiter alone: it may run
#: a kernel, so aiter's check stays its own.
WITH_DRIVER = """
import torch
torch.cuda.is_available = lambda: True
from compass.engines.atom.drive.on_arch import declare
declare("gfx1250")
from aiter.jit import core
print(getattr(core._needs_arch_rebuild, "keeps_prebuilt", False))
"""


def test_a_process_with_a_driver_keeps_aiter_s_own_check(tmp_path):
    _image_module()
    done = subprocess.run(
        [sys.executable, "-c", WITH_DRIVER],
        capture_output=True,
        check=False,
        text=True,
        timeout=900,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": TREE},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    assert done.stdout.splitlines()[-1] == "False"
