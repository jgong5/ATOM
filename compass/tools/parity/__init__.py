# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Two step records compared: per DP rank, the first step where a real and a
simulated run's decisions part, and how each routed its requests across DP
ranks (`compass.engines.atom.parity` says what a record holds)."""

import collections
import pathlib
from itertools import zip_longest

from compass.cost.json_file import read_jsonl
from compass.cost.records import ROUTES, read
from compass.pricing.step.step_labels import DRAFT_PASSES

#: Line keys that time a step rather than describe its decision.
TIMESTAMPS = (
    "t_enter_ns",
    "t_exit_ns",
    "t_gate_ns",
    "t_launch_ns",
    "t_launch_event_ns",
    "t_recv_ns",
    "t_read_ns",
    "t_mtp_ns",
    "t_draft_recv_ns",
    "t_draft_read_ns",
    "t_pp_recv_ns",
    "t_flush_ns",
    "d_busy_ns",
    "d_gap_ns",
    "d_target_ns",
    "d_recv_ns",
    "d_send_ns",
    "d_draft_kv_ns",
    "d_propose_ns",
    DRAFT_PASSES,
    "t_pull_ns",
    "t_put_ns",
    "blocked_ns",
)


def _request_ranks(name: str, record: dict[int, list[dict]]) -> dict[str, int]:
    ranks: dict[str, int] = {}
    for rank, steps in record.items():
        for step in steps:
            for key, _num, _context in step["batch"]:
                if ranks.setdefault(key, rank) != rank:
                    raise ValueError(
                        f"the {name} record schedules request {key} on DP ranks "
                        f"{ranks[key]} and {rank}; a request lives on one rank, "
                        "so the key joins two requests."
                    )
    return ranks


def compare_routes(real, simulated) -> dict | None:
    """Two record directories' `ROUTES`, None unless both hold it: requests
    per DP rank in each; of the requests both routed, keyed as `read` keys
    twins, how many took the same rank; and the first of those, in the real
    run's order, that did not, with each run's line for it."""
    runs = {}
    for name, directory in (("real", real), ("simulated", simulated)):
        if not (path := pathlib.Path(directory) / ROUTES).exists():
            return None
        runs[name], seen = read_jsonl(path), collections.Counter()
        for line in runs[name]:
            n = seen[line["key"]]
            seen[line["key"]] += 1
            line["key"] += f".{n}" if n else ""
    other = {line["key"]: line for line in runs["simulated"]}
    both = [(a, other[a["key"]]) for a in runs["real"] if a["key"] in other]
    unlike = [{"real": a, "simulated": b} for a, b in both if a["rank"] != b["rank"]]
    width = max((len(x["reqs"]) for lines in runs.values() for x in lines), default=0)
    return {
        "requests_per_rank": {
            name: [sum(line["rank"] == r for line in lines) for r in range(width)]
            for name, lines in runs.items()
        },
        "routed_by_both": len(both),
        "routed_alike": len(both) - len(unlike),
        "first_unlike": unlike[0] if unlike else None,
    }


UNCOMPARED = ("request_ids", "response_ids", "launch", "finishes_prompt")


def compare(real, simulated, stage: int = 0) -> dict:
    """Two record directories: per DP rank of pipeline `stage`, the first step
    whose decision differs.

    A rank's entry is None where its steps all agree, else the step index and
    both steps, None for a record that has already ended. A record with no
    steps is refused: two runs that scheduled nothing agree, and that means
    nothing. Steps are compared and reported without timestamps, request
    or response ids, a real line's `launch` or `finishes_prompt`, which an older
    record lacks. Under `steps`, each rank's count of step pairs compared
    and of identical ones. Where both hold `ROUTES`, `routes` holds
    `compare_routes`'s answer.
    """
    records = {"real": read(real, stage), "simulated": read(simulated, stage)}
    for name, record in records.items():
        if not any(record.values()):
            raise ValueError(f"the {name} record has no steps to compare.")
        for steps in record.values():
            for step in steps:
                for key in (*TIMESTAMPS, *UNCOMPARED):
                    step.pop(key, None)
    first, counts = {}, {}
    for rank in sorted(records["real"].keys() | records["simulated"].keys()):
        pairs = list(
            zip_longest(
                records["real"].get(rank, []), records["simulated"].get(rank, [])
            )
        )
        first[rank] = next(
            (
                {"step": i, "real": a, "simulated": b}
                for i, (a, b) in enumerate(pairs)
                if a != b
            ),
            None,
        )
        counts[rank] = {
            "compared": len(pairs),
            "identical": sum(a == b for a, b in pairs),
        }
    out = {
        "first_divergence": first,
        "steps": counts,
        "request_dp_rank": {
            name: _request_ranks(name, record) for name, record in records.items()
        },
    }
    if (routed := compare_routes(real, simulated)) is not None:
        out["routes"] = routed
    return out
