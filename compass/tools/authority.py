# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Clock Authority of a simulated run whose engine hosts none, started
before the engine: L0's recording authority over the engine adapter's
topology, which writes the step table at the finish."""

import argparse
import os

import compass.engines
from compass.core import recording, runfile
from compass.core.clock_transport import decode


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m compass.tools.authority", description=__doc__
    )
    parser.add_argument("--compass-run", required=True, help="the run file")
    parser.add_argument(
        "--compass-clock-endpoint",
        required=True,
        help="where it listens, tcp://host:port",
    )
    args = parser.parse_args(argv)
    os.environ[runfile.ENV] = args.compass_run
    run = runfile.spec()
    topology = compass.engines.topology(run)
    header = runfile.configuration(run)
    authority = recording.RecordingAuthority(run, *topology, header)
    if recording.serve(authority, args.compass_clock_endpoint):
        _, _, reason, _ = decode(authority.refusal)
        raise SystemExit(f"the run ended before its finish: {reason}")


if __name__ == "__main__":
    main()
