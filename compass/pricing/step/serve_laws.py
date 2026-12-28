# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What the step law and host law of a real serve share between engines: the kinds
of step and the segments the host law prices, when a step launches, and what a run
that prices by the two refuses of them. An engine gives its own kinds."""

from collections.abc import Mapping, Sequence

from compass.cost.json_file import finite

#: The kinds of step the host law prices, each by its own coefficients.
KINDS = ("decode", "prefill")
#: A step's host time before its launch, over it and from when its output is taken.
SEGMENTS = ("E", "W_launch", "W_post")
#: The engine core's loop around `W_post`, which a law may leave out: from a step's end
#: to when its output is taken, and from its hand-over to the next schedule.
LOOP = ("W_take", "W_loop")


def step_kind(tokens: list[int]) -> str:
    """The one of `KINDS` a step of requests of `tokens` tokens each is."""
    return "prefill" if max(tokens) > 1 else "decode"


def launch(now: float, E: float, launch_end_before: float) -> float:
    """When a step scheduled at `now` launches, which is when its KV reads start:
    the host launches one step at a time."""
    return max(now + E, launch_end_before)


def refuse_unfitted(
    node: Mapping, host: Mapping, kinds: Sequence[str], optional: Sequence[str] = ()
) -> None:
    """Raise unless `node`, a step law's, names the one node the host law `host` was
    fitted on too, and `host` prices steps of `kinds` alone, each segment whole; it may
    leave out the `optional` ones."""
    if not (node.get("host") and node.get("cards")) or node != host.get("node"):
        raise ValueError(
            f"step_linear.node is {node!r} and host.node {host.get('node')!r}: both "
            "laws state the one node they were measured on, its host and its cards"
        )
    for kind, segments in host["laws"].items():
        if (
            kind not in kinds
            or not isinstance(segments, dict)
            or set(segments) - set(optional) != set(SEGMENTS)
            or not all(
                isinstance(law, list)
                and len(law) == 3
                and all(finite(c) and c >= 0 for c in law)
                for law in segments.values()
            )
        ):
            raise ValueError(
                f"host.laws.{kind} is {segments!r}: state {' and '.join(kinds)}, "
                f"each {', '.join(SEGMENTS)} as three finite coefficients of at "
                "least 0, on the step, its tokens and its rows"
            )
