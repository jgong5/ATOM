# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`recorded_platform` names the ``--device`` and ``--ptl`` a calibration's
records ran under, with which ``scripts/compass/calibrate.sh`` exports its
bundle.
"""

import json
from pathlib import Path

from compass.cost.spec.layers import ROOT, datasheet


def recorded_platform(runs) -> tuple[str, str] | None:
    """The ``--device`` and ``--ptl`` of the records whose run.json files are
    `runs`: the one datasheet under `compass/cost/devices/` stating the name
    and arch their GPUs state (`identity.identity`'s ``device``), by its name,
    and their PTL state; None where the records state other GPUs or PTL
    states, or no datasheet or several state their GPU."""
    stated = set()
    for path in runs:
        run = json.loads(Path(path).read_text())
        stated |= {(gpu["name"], gpu["arch"], run["ptl"]) for gpu in run["device"]}
    if len(stated) != 1:
        return None
    [(name, arch, ptl)] = sorted(stated)
    sheets = {p.stem: datasheet(p).values for p in (ROOT / "devices").glob("*.json")}
    named = [
        stem
        for stem, sheet in sheets.items()
        if (sheet["device.name"], sheet["device.arch"]) == (name, arch)
    ]
    return (named[0], ptl) if len(named) == 1 else None
