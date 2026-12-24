# SPDX-License-Identifier: MIT
"""Run a test again in a process of its own that declares a device's arch
before aiter loads (`compass.engines.atom.drive.on_arch`), as Compass's runs do.

Upstream's blockscale quantization reads aiter's fp8 dtype at import (#4598),
and aiter resolves that dtype once, when it loads: `uint8` where no device is
declared. A test reaching that import in a process where aiter loaded first
fails there, whatever it tests.
"""

import os
import subprocess
import sys

#: Set in the process a test runs again in.
DECLARED = "COMPASS_ARCH_DECLARED"


def handed_on(request, arch: str) -> bool:
    """True where this process ran the calling test again in a process of its
    own declaring `arch`, and saw it pass: the caller has nothing left to do.
    False in that process, which runs the test."""
    if DECLARED in os.environ:
        return False
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "compass.engines.atom.drive.on_arch",
            arch,
            "-m",
            "pytest",
        ]
        + ["-q", "-p", "no:cacheprovider", f"{request.path}::{request.node.name}"],
        env={**os.environ, DECLARED: "1"},
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-4000:]
    return True
