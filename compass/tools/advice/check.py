# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The lines `advice` prints of a reuse check's verdicts, states and
layouts, and `sized`, which gives a point sizing plans its pd point's
judgement (`compass.engines.atom.advice.check` judges them)."""

import functools
import json

from compass.cost.records import ROOFLINE

#: A layout's states, in the order its lines show them.
LAID_OUT = ("searchable", "lacking readings", "lacking a law", "refused", "the same as")
#: The run switches of a side pair's entry its client reads, which go into the
#: client's variables too.
CLIENT_SWITCHES = ("COMPASS_HARNESS_AIPERF_START",)


def layout_lines(listed: dict) -> list[str]:
    """`layouts`' `listed` as lines: the rule once, then each side's
    layouts by state, each refusal's reason with the layouts it refuses, and
    each pair's state once phase two has added them."""
    out = [listed["rule"]]
    for side, laid in listed["sides"].items():
        named = {
            state: [one for one in laid if one["state"] == state] for state in LAID_OUT
        }
        counts = ", ".join(f"{len(v)} {state}" for state, v in named.items() if v)
        out.append(f"{side}, {len(laid)} layouts: {counts}")
        label = functools.partial(_label, listed["speculative"])
        if named["searchable"]:
            out.append("  searchable: " + ", ".join(map(label, named["searchable"])))
        for state in ("lacking readings", "lacking a law"):
            out += [
                f"  {state}: {label(one)}: {c}"
                for one in named[state]
                for c in one["made_by"]
            ]
        refusing = {}
        for one in named["refused"]:
            refusing.setdefault("; ".join(one["why"]), []).append(label(one))
        out += [
            f"  refused: {why}: {', '.join(held)}" for why, held in refusing.items()
        ]
        same = [
            f"{label(one)} as {label(dict(zip(('name', 'mtp'), one['same_as'])))}"
            for one in named["the same as"]
        ]
        if same:
            out.append("  the same as another: " + ", ".join(same))
    for name, state in listed["pairs"].items():
        why = f": {'; '.join(state['why'])}" if state["why"] else ""
        out.append(f"pair {name}: {state['state']}{why}")
    return out


def _label(speculative: bool, one: dict) -> str:
    """A layout's name, with whether it takes the speculative words where
    the recipe states some."""
    return one["name"] + ((" mtp" if one["mtp"] else " nomtp") if speculative else "")


def lines(judged: dict) -> list[str]:
    """A candidate's `check` verdicts as lines: where it is looked up, and each
    distinct verdict per input and instance, naming its points where they
    differ."""
    out = [f"  looked up in {judged['store']}"]
    for what in ("law", ROOFLINE, "readings"):
        held = {}
        for point, verdicts in judged["points"].items():
            for side, v in verdicts.get(what, {}).items():
                held.setdefault((side, json.dumps(v)), []).append(point)
        for (side, v), points in held.items():
            v, every = json.loads(v), len(points) == len(judged["points"])
            at = "" if every else " at " + ", ".join(points)
            n = f", requirement {v['requirement']}" if v["requirement"] else ""
            out.append(f"  {what} {side}{at}: {v['verdict']}{n}: {v['reason']}")
    return out


def state_lines(state: dict) -> list[str]:
    """A candidate's `states` entry as lines: its state, then each reason and
    command, a calibrating one's as resuming it, a failed one's each start's
    line, then each point missing readings with its command."""
    searchable = [p for p, v in state["points"].items() if v["state"] == "searchable"]
    out = [f"  state: {state['state']}"]
    if state["points"]:
        out[0] += f", {len(searchable)} of {len(state['points'])} points searchable"
    if state["state"] in ("refused", "failed"):
        out += [f"    {state['state']}: {why}" for why in state["why"]]
    if "calibration" in state:
        out.append(f"    calibration: {state['calibration']}")
    out += [f"    made by: {command}" for command in state["made_by"]]
    out += [
        f"    resumed, once no calibrate.sh runs, by: {command}"
        for command in state.get("resumed_by", [])
    ]
    for point, held in state["points"].items():
        out += [f"    {point}: {held['state']}, made by: {c}" for c in held["made_by"]]
    return out


def sized(judged: dict, found: dict, point: dict, planned: dict) -> None:
    """Judge `planned`, a P/D point sizing plans for the pd `point`, as every
    P/D point is judged, one instance a side, in the verdicts `judged` and
    the states `found`: `point`'s verdicts and state, its instances, the
    same, started once."""
    for held in (judged["candidates"], found):
        points = held[point["candidate"]]["points"]
        points[planned["name"]] = points[point["name"]]
