# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""No file that stage 1 of `compass/RFC.md` takes upstream names an internal
host, path, account or repository, in its text or in its own name."""

import lzma
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = Path("tests/compass")

#: Stage 1 outside `TESTS`, whose files the RFC's appendix lists by name, and
#: outside ATOM's own source and tests, which hold upstream's text.
CODE = """
pyproject.toml .github/scripts/ci_gate/*.* .github/workflows/atom-test.yaml
tests/conftest.py
compass/*.* compass/core/**/*.* compass/cost/*.py compass/cost/spec/*.py
compass/cost/devices/mi3*.json compass/cost/devices/h100.json
compass/cost/memory/*.* compass/cost/artifacts/*.* compass/pricing/__init__.py
compass/pricing/roofline/*.* compass/pricing/step/__init__.py
compass/pricing/step/step_stub.py compass/pricing/step/ingress.py
compass/pricing/step/launch.py compass/engines/__init__.py compass/engines/atom/*.*
compass/engines/atom/run/**/*.* compass/engines/atom/runner/**/*.*
compass/engines/atom/admit_params/*.* compass/engines/atom/capture/__init__.py
compass/engines/atom/capture/driverless.py
compass/engines/atom/drive/__init__.py compass/engines/atom/drive/gpu.py
compass/engines/atom/drive/identity.py compass/engines/atom/drive/measure_memory.py
compass/engines/atom/drive/memory_runner.py compass/engines/atom/drive/on_arch.py
compass/engines/atom/drive/run.py compass/engines/atom/drive/runfile.py
compass/engines/atom/drive/serve.py compass/engines/atom/drive/shard_headers.py
compass/tools/*.py compass/tools/drive/__init__.py compass/tools/drive/device_probe.py
compass/tools/drive/gpu.py compass/tools/drive/measure_device.py
compass/tools/drive/pp_probe.py compass/tools/parity/__init__.py
compass/tools/parity/client_run.py
compass_harness/**/*.* scripts/compass/laws/platform_readings/*.*
scripts/compass/_lib.sh scripts/compass/cctraces_sim.sh scripts/compass/preflight.sh
scripts/compass/acceptance/roofline_nogpu.sh scripts/compass/acceptance/standalone.sh
scripts/compass/acceptance/roofline_nogpu/*.* tests/compass/machines/mi3*.json
""".split()
#: The shapes of an internal name, between characters that are no letter or digit.
SHAPES = {
    "a numbered host": r"[a-z]+\d*(-[a-z]\w*)+-\d{2,3}",
    "a rack position": r"[a-z]+\d-[a-z]\d\d-[a-z]\d\d",
    "a device and its host": r"mi\d{3}x?-([a-z]+-?)?\d{2,3}",
    "a node's tag": r"(node|gpu)[ -]?\d{2,3}|g\d\d|[a-z]{2,}0\d\d",
    "a home directory": r"/(home|users|md\d)/\w+",
    "a shared mount": r"/shared?(_\w+|/\w+)/\w+",
    "a checkout on a mount": r"/workspace/(?!ATOM/)(\w+/)+\w+",
    "an account's directory": r"(/var)?/tmp/[a-z]+[_-]\w+(?=/)",
    "an account's container": r"[a-z]{4,}(\d_vllm|_n\d\d)",
    "an account": r"agent for \w+\d",
    "an address": r"(10\.(?!0\.0\.)\d+|192\.168|172\.(1[6-9]|2\d|3[01]))\.\d+\.\d+",
    "a private repository": r"(?!ROCm/|vllm-project/)([\w-]+/)?(?!ATOM#)[\w.]*[A-Z][\w.]*-\w+#\d+",
}


def stage1() -> list[Path]:
    """The files of stage 1: `CODE`'s and those the RFC's appendix lists."""
    appendix = (ROOT / "compass/RFC.md").read_text().partition("## Appendix")[2]
    tests = " ".join(re.findall(r"```text\n(.*?)```", appendix, re.DOTALL)).split()
    assert tests
    files = {ROOT / TESTS / name for name in tests}
    for pattern in CODE:
        found = {p for p in ROOT.glob(pattern) if p.is_file() and p.suffix != ".pyc"}
        assert found, f"stage 1 lists {pattern}, which no file matches"
        files |= found
    return sorted(files)


def text(path: Path) -> str:
    raw = path.read_bytes()
    return (lzma.decompress(raw) if path.suffix == ".xz" else raw).decode()


def names(line: str) -> list[tuple[str, str]]:
    """What `line` names, each as its shape and its text."""
    return [
        (what, found.group())
        for what, shape in SHAPES.items()
        for found in re.finditer(rf"(?<![A-Za-z0-9])({shape})(?![A-Za-z0-9])", line)
    ]


def test_every_shape_finds_an_invented_name():
    line = (
        "ab-cd-10 ab1-c01-d02 mi300-10 node10 /home/a /share/a/b /workspace/a/b/c "
        "/tmp/a_b/c abcd_n10 agent for a1 192.168.0.1 Ab-c#1"
    )

    assert {what for what, _ in names(line)} == set(SHAPES)


def test_no_stage_1_file_names_an_internal_host_path_or_account():
    named = [
        f"{path.relative_to(ROOT)}:{n}: {what}: {name}"
        for path in stage1()
        for n, line in enumerate([path.name, *text(path).splitlines()])
        for what, name in names(line)
    ]

    assert named == []
