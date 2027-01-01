# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What the step law and host law of a real serve share between engines: the kinds
of step and the segments the host law prices, when a step launches and ends, and what
a run that prices by the two refuses of them. An engine gives its own kinds."""

import logging
from collections.abc import Mapping, Sequence

from compass.cost.artifacts.keys import differ
from compass.cost.json_file import finite
from compass.cost.registry import priced_key
from compass.pricing.step.ingress import _number

#: The run-file key of the step law, which prices a run with the host laws.
STEP_LAW = "step_linear"

#: The kinds of step the host law prices, each by its own coefficients.
KINDS = ("decode", "prefill")
#: A step's host time before its launch, over it and from when its output is taken.
SEGMENTS = ("E", "W_launch", "W_post")
#: The rest of the engine core's loop, which a law may leave out: from a launch's end to
#: when an output is taken, and from its hand-over to the next schedule.
LOOP = "W_loop"
#: The part of `W_launch` before the step's first kernel, which a law may leave out.
GRAPH = "W_graph"
#: The host law that may price a launch by the engine's path for its tokens.
PATHED = ("decode", "W_launch")
#: The seconds an ``http_intake`` term states, as `loop.IntakeTerms` orders them.
INTAKE_SECONDS = ("fixed_s", "per_byte_s", "idle_s")


def step_kind(tokens: list[int]) -> str:
    """The one of `KINDS` a step of requests of `tokens` tokens each is."""
    return "prefill" if max(tokens) > 1 else "decode"


def launch(now: float, E: float, launch_end_before: float) -> float:
    """When a step scheduled at `now` launches, which is when its KV reads start:
    the host launches one step at a time."""
    return max(now + E, launch_end_before)


def charge(
    read_end: float,
    W_launch: float,
    D: float,
    end_before: float,
    W_graph: float = 0.0,
) -> tuple[float, float]:
    """A step's launch end and its end. Its KV reads end at `read_end`, its launch
    where it reads none; the device runs it for `D` once its first kernel is launched,
    `W_graph` later, and the step before ended, at `end_before`, and it cannot end
    before its last kernel is launched. Its `W_post` starts when the host takes its
    output, later than its end where the next step's launch holds the host."""
    launch_end = read_end + W_launch
    return launch_end, max(max(read_end + W_graph, end_before) + D, launch_end)


def seconds(
    host: Mapping, kind: str, tokens: int, rows: int, path: int = 0
) -> dict[str, float]:
    """Each segment the host laws `host` price a step of `kind` by, of `tokens` in
    `rows`, launched by the engine's `path`, which a law of three coefficients skips."""
    if kind not in host:
        raise ValueError(f"the run file's host laws price no {kind} step")
    x = (1, tokens, rows, path)
    return {s: sum(c * n for c, n in zip(law, x)) for s, law in host[kind].items()}


def tokenizer_alone(run: Mapping) -> dict:
    """The run file `run` less what its ``host`` entry states beside the ``key`` and the
    ``tokenizer`` term: the host laws, and the ``http_intake`` term, checked here."""
    _check_intake(run)
    host = run.get("host")
    if isinstance(host, dict):
        priced = ("laws", "node", "http_intake") if "laws" in host else ("http_intake",)
        host = {k: v for k, v in host.items() if k not in priced}
    return {**run, "host": host}


def pick_side(
    run: dict, engine: str, field: str, roles: Mapping[str, str], side: str | None
) -> None:
    """Replace each law `run` lists an entry a side of by the one fitted under this
    process's `side`, as ATOM picks a stage's; refused where not exactly one was. The
    step law's key is its entry's field `engine`; a key states its server's role, one of
    `roles` by side, in `field`."""
    for law, key in ((STEP_LAW, engine), ("host", "key")):
        listed = run.get(law)
        if not isinstance(listed, list):
            continue
        fitted = [(entry.get(key) or {}).get(field) for entry in listed]
        own = [e for e, role in zip(listed, fitted) if roles.get(role, "") == side]
        if len(own) != 1:
            raise ValueError(
                f"{law}: side {side} takes the one entry fitted under its own "
                f"{field}, and the run file's were fitted under {fitted}"
            )
        run[law] = own[0]


def _check_intake(run: Mapping) -> None:
    """Refuse an ``http_intake`` term stated otherwise than the engines' fits write it."""
    host = run.get("host")
    if not isinstance(host, dict) or "http_intake" not in host:
        return
    term = host["http_intake"]
    if not (
        isinstance(term, dict)
        and term.keys() == {*INTAKE_SECONDS, "bytes"}
        and all(_number(term[k]) for k in INTAKE_SECONDS)
        and isinstance(term["bytes"], list)
        and len(term["bytes"]) == 2
        and all(map(_number, term["bytes"]))
        and term["bytes"][0] <= term["bytes"][1]
    ):
        raise ValueError(
            f"the run file's host http_intake is {term!r}: state exactly "
            f"{', '.join(INTAKE_SECONDS)}, each a finite number of at least 0, and "
            "bytes, the [lo, hi] of the bodies it was fitted on"
        )


def intake_terms(run: Mapping):
    """What `loop.HttpChannel` charges: the ``http_intake`` term, if stated."""
    from compass.core import loop

    terms = dict.fromkeys(loop.IntakeTerms._fields)
    terms |= {"extrapolated": _outside_hull, "knot": False}
    if term := (run.get("host") or {}).get("http_intake"):
        fixed, per_byte, idle = (term[k] for k in INTAKE_SECONDS)
        terms |= {
            "intake": (fixed, per_byte, idle),
            "hull": tuple(term["bytes"]),
            "intake_bytes": lambda nbytes: per_byte * nbytes,
        }
    elif run.get("host"):
        logging.getLogger(__name__).warning(
            "the run file's host entry states no http_intake: the API server is "
            "charged 0 s to take in a request's body"
        )
    return loop.IntakeTerms(**terms)


def _outside_hull(lp, nbytes, hull, at, seconds) -> None:
    logging.getLogger(__name__).warning(
        "%s takes in a request body of %d B, outside the %d to %d B the run file's "
        "host http_intake was fitted on, for %.6f s",
        *(lp, nbytes, *hull, seconds),
    )


def priced_by_laws(run: Mapping, who: str, image: str) -> bool:
    """Whether the run file `run` prices its steps by the two laws. Raises where it
    states one of them alone, another price, the step roofline beside them, no digest
    under `image`, or a step law with no vector for the graphs its server replays, for
    the adapter's worker `who`."""
    priced = priced_key(run)
    if priced not in (None, STEP_LAW):
        raise ValueError(
            f"the run file prices its steps from {priced}; the {who} prices "
            f"them by the step roofline, or by {STEP_LAW} and the host laws"
        )
    if (priced is None) == bool((run.get("host") or {}).get("laws")):
        raise ValueError(
            f"the run file states one of {STEP_LAW} and host.laws without the "
            f"other; the {who} prices a step by both"
        )
    if priced and run.get("step_roofline"):
        raise ValueError(
            f"the run file states step_roofline beside {STEP_LAW}, and would price "
            "by it each step the law refuses; state one of them"
        )
    if priced and not run.get(image):
        raise ValueError(
            f"the run file states no {image}, the digest of this container's "
            "image, which its laws' keys are compared with"
        )
    key = run["host"].get("key") or {} if priced else {}
    graphs = key.get("decode_graph_backend", "disabled") != "disabled"
    if graphs and "graph" not in run[STEP_LAW].get("decode", {}):
        raise ValueError(
            f"{STEP_LAW}.decode has no graph vector, and host.key is of a server that "
            "replays graphs: fit both laws again with the engine's fit command"
        )
    return priced is not None


def refuse_key(name: str, theirs: Mapping, ours: Mapping) -> None:
    """Raise unless `theirs`, the key in the run file's field `name`, is `ours`."""
    if fields := differ(ours, theirs):
        raise ValueError(
            f"{name} is another engine's: "
            + ", ".join(
                f"{f} {theirs.get(f)!r}, this run's {ours.get(f)!r}" for f in fields
            )
        )


def refuse_unfitted(
    node: Mapping,
    host: Mapping,
    kinds: Sequence[str],
    passes: Sequence[str] = (),
    path: bool = False,
) -> None:
    """Raise unless `node`, a step law's, names the one node the host law `host` was
    fitted on too, and `host` prices steps of `kinds` alone, each segment whole, and
    `LOOP` and `GRAPH` or not; those of `passes`, which launch nothing, by `E` alone. A law
    of `PATHED` may have a fourth coefficient where the engine has a `path`."""
    if not (node.get("host") and node.get("cards")) or node != host.get("node"):
        raise ValueError(
            f"step_linear.node is {node!r} and host.node {host.get('node')!r}: both "
            "laws state the one node they were measured on, its host and its cards"
        )
    for kind, segments in host["laws"].items():
        if (
            kind not in kinds
            or not isinstance(segments, dict)
            or set(segments) - {LOOP, GRAPH}
            != set(SEGMENTS[: 1 if kind in passes else None])
            or not all(
                isinstance(law, list)
                and len(law) in ((3, 4) if path and (kind, segment) == PATHED else (3,))
                and all(finite(c) and c >= 0 for c in law)
                for segment, law in segments.items()
            )
        ):
            raise ValueError(
                f"host.laws.{kind} is {segments!r}: state {' and '.join(kinds)}, "
                f"each {', '.join(SEGMENTS)} as three finite coefficients of at "
                "least 0, on the step, its tokens and its rows"
                + (
                    f"; {' '.join(PATHED)} may have a fourth, on its path"
                    if path
                    else ""
                )
                + (f"; {' and '.join(passes)}, E alone" if passes else "")
            )
