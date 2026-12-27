# SPDX-License-Identifier: MIT
"""Run a test or a test file again in a process that declares a device's arch
before aiter loads (`compass.engines.atom.drive.on_arch`), as Compass's runs do.

Upstream's blockscale quantization reads aiter's fp8 dtype at import (#4598),
and aiter resolves that dtype once, when it loads: `uint8` where no device is
declared. A test reaching that import in a process where aiter loaded first
fails there, whatever it tests.
"""

import functools
import os
import subprocess
import sys

#: Set in the process a test runs again in.
DECLARED = "COMPASS_ARCH_DECLARED"


@functools.cache
def handed_on(test, arch: str) -> bool:
    """True where this process ran `test`, the calling test's `request` or its
    file's path, again in a process of its own declaring `arch`, and saw it pass
    with no skip: the caller has nothing left to do. A file runs once for all
    its tests. False in that process, which runs the test."""
    if DECLARED in os.environ:
        return False
    target = test if isinstance(test, str) else f"{test.path}::{test.node.name}"
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "compass.engines.atom.drive.on_arch",
            arch,
            "-m",
            "pytest",
        ]
        + ["-q", "-rfEs", "-p", "no:cacheprovider", target],
        env={**os.environ, DECLARED: "1"},
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    said = f"exit {done.returncode}\n{done.stdout[-4000:]}{done.stderr[-4000:]}"
    assert done.returncode == 0 and "skipped" not in done.stdout, said
    return True
