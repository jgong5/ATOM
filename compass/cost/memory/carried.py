# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The memory readings a run file carries, each item at the ``key`` they were
measured at, matched to the key a run's readings are at."""

from compass.cost.artifacts import ArtifactRefusal, Key, Rule, differ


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
    held = (
        f"the readings {nearest[0]} carries differ in {', '.join(nearest[1])}"
        if nearest
        else "the run file carries no readings"
    )
    raise ArtifactRefusal(Rule.RESOLUTION, f"{what}, and {held}", remedy)
