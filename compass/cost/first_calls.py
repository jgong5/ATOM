# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A table of kernels' first calls: the `KEY` form of a host entry's
`step_labels.STALLS` (#3720).

aiter picks some FlyDSL kernels by the token count, from its tuned tables, and
traces each in Python at its first call in a process: 0.1 to 0.3 s for those of
DeepSeek-V4.1's attention output projection and MoE gate (#3743). A server's
start calls the kernels of its warmup and of its graphs. Each other one a
prefill rank meets where its body runs eagerly (`PATH`), by its own new tokens,
once in its process, and its data-parallel group waits for it: a table states
the kernels, at which tokens a rank calls each, and what the group waits.

`step_labels.FLYDSL_KEY` states such calls too: it asks aiter which kernels a
forward builds, of two families, and adds a family's fitted seconds to the
building rank's own price. A table names the kernels, whatever their family,
and `runner.overrides.first_call_wait` adds its seconds after the group's
longest work: the rank that calls is one with few tokens, whose own price the
group's max drops.

A table is a JSON object of `FIELDS`, and optionally ``provenance``, anything
on how it was made. ``name`` is what a run file calls it, and `MEASURED_ON`
what it was measured on, which a run's host laws must match. A band of its
``bands`` is exactly ``from`` and ``to``, the new tokens of a rank it holds for,
both counted in; ``kernel``, what the rank calls there; and ``seconds``, what
its group waits at that kernel's first call. One kernel may have several bands,
and bands of two kernels may overlap, where a rank calls both.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

#: The key of a host entry's `step_labels.STALLS` that holds a table, and the
#: one launch path it stands at: a forward pays where its path names it.
KEY, PATH = "first_calls", "eager_body"
#: A table's format.
VERSION = 1
#: What a table was measured on, as the host laws' key states it: the device,
#: aiter's version, the digest of the model's config.json and the TP width; the
#: last two give the kernels' sizes, and aiter picks by all of them.
MEASURED_ON = ("device", "aiter", "model", "tensor_parallel_size")
FIELDS = {"version", "name", *MEASURED_ON, "bands"}


def read(path: str) -> dict:
    """The table in the file `path` as a run file's host entry states it: under
    `KEY`, with the file's ``sha256``; refused as `checked` refuses it, naming
    the file."""
    body = Path(path).read_bytes()
    try:
        table = checked(json.loads(body))
    except ValueError as refused:
        raise ValueError(f"{path}: {refused}") from None
    return {"key": KEY, "sha256": "sha256:" + hashlib.sha256(body).hexdigest(), **table}


def checked(table: object) -> dict:
    """`table`; refused, naming the field or the band and why, unless it is one
    as the module's docstring states it."""
    stated = set(table) if isinstance(table, dict) else None
    if stated is None or stated - {"provenance"} != FIELDS:
        raise ValueError(
            f"a table of first calls states {', '.join(sorted(FIELDS))}, and may "
            f"state provenance; this one states {sorted(stated or ()) or repr(table)}"
        )
    if table["version"] != VERSION:
        raise ValueError(
            f"its version is {table['version']!r}, and a run reads {VERSION}"
        )
    for field in ("name", "device", "aiter", "model"):
        if not (isinstance(table[field], str) and table[field]):
            raise ValueError(f"its {field} is {table[field]!r}, no name")
    if not _count(width := table["tensor_parallel_size"]):
        raise ValueError(f"its tensor_parallel_size is {width!r}, no width")
    if not (isinstance(table["bands"], list) and table["bands"]):
        raise ValueError(f"its bands is {table['bands']!r}, no list of bands")
    for i, band in enumerate(table["bands"]):
        if not _is_band(band):
            raise ValueError(
                f"its band {i} is {band!r}; a band is exactly from and to, whole "
                "tokens with 1 <= from <= to, kernel, a name, and seconds, a "
                "number above 0"
            )
    return table


def _count(value: object) -> bool:
    return type(value) is int and value >= 1


def _is_band(band: object) -> bool:
    if not isinstance(band, dict) or set(band) != {"from", "to", "kernel", "seconds"}:
        return False
    seconds = band["seconds"]
    return (
        _count(band["from"])
        and _count(band["to"])
        and band["from"] <= band["to"]
        and isinstance(band["kernel"], str)
        and band["kernel"] != ""
        and type(seconds) in (int, float)
        and math.isfinite(seconds)
        and seconds > 0
    )
