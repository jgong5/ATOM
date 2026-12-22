# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The memory readings a run file carries, matched to the key a run's readings
are at.

Each carried item holds ``key``, the `memory_readings` key its readings were
measured at, and may name where it came from in ``law``. An engine's run takes
the item at its key, or refuses naming the fields the nearest item differs in.
"""

import json

from compass.cost.artifacts import ArtifactRefusal, Key, Rule


def match(carried, key: Key, what: str, remedy: str) -> dict:
    """The item of `carried` whose ``key`` is `key`'s, or a refusal stating
    `what`, the nearest item (its ``law``, else its index) and the fields it
    differs in, with `remedy`."""
    ours, nearest = key.values, None
    for index, item in enumerate(carried):
        fields = differ(ours, item["key"])
        if not fields:
            return item
        if nearest is None or len(fields) < len(nearest[1]):
            nearest = item.get("law", f"item {index}"), fields
    if nearest is None:
        raise ArtifactRefusal(
            Rule.RESOLUTION, f"{what}, and the run file carries no readings", remedy
        )
    raise ArtifactRefusal(
        Rule.RESOLUTION,
        f"{what}, and the readings {nearest[0]} carries differ in "
        f"{', '.join(nearest[1])}",
        remedy,
    )


def differ(ours: dict, theirs: dict) -> list[str]:
    """The key fields `theirs` differs from `ours` in, the engine config's by
    name, as ``engine_config.<name>``."""
    fields = sorted(ours.keys() | theirs.keys())
    differ = [f for f in fields if theirs.get(f) != ours.get(f)]
    if "engine_config" not in differ:
        return differ
    mine, held = (json.loads(k.get("engine_config") or "{}") for k in (ours, theirs))
    names = [n for n in sorted(mine.keys() | held.keys()) if mine.get(n) != held.get(n)]
    return [f for f in differ if f != "engine_config"] + [
        f"engine_config.{n}" for n in names
    ]
