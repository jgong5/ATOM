# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass.cost.extrapolation`'s tally of a simulated run, printed:
`python -m compass.tools.report.extrapolation OUT [T0 T1]`."""

import json
import sys

from compass.cost.extrapolation import of_run

USAGE = "usage: python -m compass.tools.report.extrapolation OUT [T0 T1]"


def main(argv: list[str]) -> None:
    if len(argv) not in (1, 3):
        sys.exit(USAGE)
    try:
        window = (float(argv[1]), float(argv[2])) if len(argv) == 3 else None
        print(json.dumps(of_run(argv[0], window), indent=1, sort_keys=True))
    except (OSError, ValueError) as refused:
        sys.exit(f"extrapolation: {argv[0]}: refused: {refused}")


if __name__ == "__main__":
    main(sys.argv[1:])
