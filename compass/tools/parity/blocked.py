# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Build the blocking-call tool, a rocprofiler-sdk tool library, from
`blocked.cpp`.

    python -m compass.tools.parity.blocked DIR

builds it into DIR and prints its path (`compass.engines.atom.parity.blocked`
says what it times and how a recording runner reads it)."""

import os
import subprocess
import sys
from pathlib import Path

from compass.cost.node import LIBRARY

SOURCE = Path(__file__).with_name("blocked.cpp")


def build(directory) -> Path:
    """Compile the tool into `directory` against ROCm's rocprofiler-sdk."""
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    out = Path(directory) / LIBRARY
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            *("g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-D__HIP_PLATFORM_AMD__"),
            *(f"-I{rocm}/include", str(SOURCE), f"-L{rocm}/lib", "-lrocprofiler-sdk"),
            *(f"-Wl,-soname,{LIBRARY},-rpath,{rocm}/lib", "-o", str(out)),
        ],
        check=True,
    )
    return out


if __name__ == "__main__":
    print(build(sys.argv[1]))
