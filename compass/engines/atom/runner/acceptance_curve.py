# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An acceptance curve: the forced acceptance of a simulated run, by the
context length of each verify row (`compass run --acceptance-curve FILE`).

ATOM's forced acceptance (`--spec-decode-acceptance-length`, `-rate` or
`-rates`) gives every verify row one per-position curve. Under real
verification the acceptance of some drafts moves with the context the row
attends: Kimi-K3's Inferact draft accepts 0.43 a draft at 96-104K and 0.05
past 176K (LLM-Booster#878). A curve file states the per-position
unconditional rates bin by bin of that context, for one draft width or
several, with the method that gave them and its sources. A simulated run whose
run file holds one (`run.ACCEPTANCE_CURVE`) draws each verify row's accepted
drafts from the rates of the bin its context falls in (`DeferredTokenStream`),
in place of the flag's one curve; the flag still marks the run forced, as ATOM
reads it, so the ATOM arguments state it as before. A run file without one
draws exactly as before.

The file, JSON::

    {"format": "compass.acceptance_curve/1",
     "name": "a name for reports",
     "method": "assumed" | "measured",
     "assumed": "the assumption, for an assumed curve",
     "record": "the record a measured curve was read off",
     "sources": ["where each number came from", ...],
     "axis": "context_tokens",
     "curves": [{"draft_tokens": K,
                 "expand": "geometric" | "min_variance",  # bins stating a length
                 "bins": [{"below": 131072, "rates": [r1, ..., rK]},
                          {"below": 196608, "length": 2.4},
                          {"below": null, "length": 1.6}]}]}

A bin covers the contexts from the previous bin's ``below`` up to its own,
exclusive; the last is open (``below`` null). ``rates`` are ATOM's
unconditional per-position rates, ``rates[i]`` the chance the first ``i + 1``
drafts are all accepted, in [0, 1] and non-increasing. A bin may state a mean
acceptance ``length`` in [1, K + 1] instead, which the curve's ``expand``
spreads over the positions: ``geometric``, one conditional rate ``p`` at every
position (``rates[i] = p ** (i + 1)``), the shape MI455X's measured
per-position acceptance has (LLM-Booster#866: 0.74, 0.70, 0.69, 0.70, 0.69,
0.68, 0.64 conditional at k=7); or ``min_variance``, ATOM's own
`acceptance_length_to_rates`. A bin may carry ``rows``, informational.

The context is the row's `ScheduledBatch.context_lens`, its prompt and the
tokens it has generated, as a step record's ``batch`` states it, so a curve
read off a record (`fitted`) and a curve drawn from bin the same rows.

`fitted` reads the accepted drafts of each verify row off a speculative
record's steps (``steps/dp<r>.jsonl``, a `compass record` or a simulated run
alike): the scheduler grows a decoding request's context once per verify row,
by the drafts row ``i - 2`` accepted plus one (jgong5/ATOM#2683), so the
growth between rows ``i + 1`` and ``i + 2`` gives row ``i``'s, binned by row
``i``'s context. A request a prefill row follows a verify row of (preempted)
is left out, as is each request's last two rows, whose growths never come.

    compass fit acceptance STEPS_DIR... --draft-tokens K --bins B1,B2,...
        [--name N] [--out FILE]
    compass fit acceptance --show FILE

The first prints each bin's rows, mean acceptance length and rates, and the
pooled rates beside each record's own histograms (``dp<r>.acceptance.json``,
where it holds them); with ``--out`` it writes a ``measured`` curve. The
second prints a curve file's bins.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

FORMAT = "compass.acceptance_curve/1"
METHODS = ("assumed", "measured")
AXIS = "context_tokens"
EXPANSIONS = ("geometric", "min_variance")


def geometric(length: float, k: int) -> list[float]:
    """The rates of one conditional rate ``p`` at each of `k` positions whose
    mean acceptance length, ``1 + p + ... + p ** k``, is `length`."""
    want, lo, hi = length - 1.0, 0.0, 1.0
    for _ in range(100):  # the sum rises with p, so bisection holds
        p = (lo + hi) / 2
        if sum(p ** (i + 1) for i in range(k)) < want:
            lo = p
        else:
            hi = p
    p = (lo + hi) / 2
    return [p ** (i + 1) for i in range(k)]


def _expanded(length: float, k: int, expand: str) -> list[float]:
    if expand == "geometric":
        return geometric(length, k)
    # ATOM's own schedule; imported here, as ATOM's config imports it, since the
    # module also loads its kernel's dependencies.
    from atom.model_ops.rejection_sampler import acceptance_length_to_rates

    return acceptance_length_to_rates(length, k)


def checked(doc: dict, where: str = "the acceptance curve") -> dict:
    """`doc`, a curve file's mapping, refused by what it gets wrong."""

    def refuse(why: str):
        raise ValueError(f"{where}: {why}")

    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        refuse(f"its format is not {FORMAT!r}")
    if doc.get("method") not in METHODS:
        refuse(f"its method is {doc.get('method')!r}, not one of {METHODS}")
    for key in ("name", {"assumed": "assumed", "measured": "record"}[doc["method"]]):
        if not isinstance(doc.get(key), str) or not doc[key]:
            refuse(f"its method is {doc['method']!r}, and it states no {key}")
    sources = doc.get("sources")
    if not sources or not all(isinstance(s, str) and s for s in sources):
        refuse("it names no sources")
    if doc.get("axis") != AXIS:
        refuse(f"its axis is {doc.get('axis')!r}; a curve bins by {AXIS!r}")
    curves = doc.get("curves")
    if not curves:
        refuse("it holds no curve")
    widths = [c.get("draft_tokens") for c in curves]
    if not all(type(k) is int and k > 0 for k in widths) or len(set(widths)) < len(
        widths
    ):
        refuse(f"its draft widths are {widths}; each a positive int, once")
    for curve in curves:
        k, bins = curve["draft_tokens"], curve.get("bins")
        at = f"draft_tokens {k}"
        if not bins:
            refuse(f"{at} holds no bin")
        if curve.get("expand") not in (None, *EXPANSIONS):
            refuse(f"{at} expands by {curve['expand']!r}, not one of {EXPANSIONS}")
        edges = [b.get("below") for b in bins]
        if edges[-1] is not None or not all(
            type(e) is int and e > 0 for e in edges[:-1]
        ):
            refuse(f"{at}: its bins end below {edges}; ints, the last null (open)")
        if any(b <= a for a, b in pairwise(edges[:-1])):
            refuse(f"{at}: its bins end below {edges}, not rising")
        for b in bins:
            if ("rates" in b) == ("length" in b):
                refuse(f"{at}: a bin states rates or a length, one: {b}")
            if "length" in b:
                if curve.get("expand") is None:
                    refuse(f"{at}: a bin states a length and the curve no expand")
                if not 1.0 <= b["length"] <= k + 1:
                    refuse(f"{at}: length {b['length']} is outside [1, {k + 1}]")
                continue
            rates = b["rates"]
            if len(rates) != k or not all(0.0 <= r <= 1.0 for r in rates):
                refuse(f"{at}: rates {rates} are not {k} values in [0, 1]")
            if any(y > x for x, y in pairwise(rates)):
                refuse(f"{at}: rates {rates} rise")
    return doc


def load(path) -> dict:
    """The checked curve file at `path`, with its ``digest``: the sha256 of
    its mapping, keys sorted, which names it in a run's configuration."""
    doc = checked(json.loads(Path(path).read_text()), str(path))
    return doc | {"digest": digest(doc)}


def digest(doc: dict) -> str:
    body = {k: v for k, v in doc.items() if k != "digest"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Curve:
    """One draft width's curve, resolved: each bin's rates, by the contexts
    below which each but the last bin ends."""

    name: str
    method: str
    below: np.ndarray  # one fewer than the bins
    rates: np.ndarray  # bins x draft_tokens

    def rates_at(self, contexts) -> np.ndarray:
        """The rates of each context's bin, one row a context."""
        at = np.searchsorted(self.below, np.asarray(contexts), side="right")
        return self.rates[at]

    def lengths(self) -> list[float]:
        return [1.0 + float(r.sum()) for r in self.rates]


def resolved(doc: dict, k: int) -> Curve:
    """The curve of `doc` for `k` drafts, its lengths spread by its ``expand``;
    a file with none for `k` refuses, naming the widths it holds."""
    curves = {c["draft_tokens"]: c for c in doc["curves"]}
    if k not in curves:
        raise ValueError(
            f"the acceptance curve {doc['name']!r} holds draft widths "
            f"{sorted(curves)}, and ATOM's arguments draft {k}"
        )
    curve = curves[k]
    rates = [
        b["rates"] if "rates" in b else _expanded(b["length"], k, curve["expand"])
        for b in curve["bins"]
    ]
    below = [b["below"] for b in curve["bins"][:-1]]
    return Curve(
        doc["name"], doc["method"], np.asarray(below, np.int64), np.asarray(rates)
    )


def for_run(run: dict | None, k: int) -> Curve | None:
    """The curve the run file `run` holds, resolved for `k` drafts; None when
    it holds none, the draws then ATOM's forced acceptance alone."""
    from compass.engines.atom.run import ACCEPTANCE_CURVE

    doc = (run or {}).get(ACCEPTANCE_CURVE)
    return None if doc is None else resolved(doc, k)


def stated(doc: dict) -> dict:
    """What a run summary names of the curve `doc`: its name, method, digest,
    sources and assumption or record, and each width's bins with their mean
    acceptance length."""
    said = {k: doc[k] for k in ("name", "method", "digest", "sources") if k in doc}
    said |= {k: doc[k] for k in ("assumed", "record") if k in doc}
    said["curves"] = {
        str(c["draft_tokens"]): [
            [b, round(n, 4)]
            for b, n in zip(
                [x["below"] for x in c["bins"]],
                resolved(doc, c["draft_tokens"]).lengths(),
            )
        ]
        for c in doc["curves"]
    }
    return said


def verify_rows(steps_dir) -> tuple[dict, dict]:
    """Each DP rank's step file in `steps_dir` (``dp<r>.jsonl``), read to
    ``{(rank file, request): [context of each verify row]}``, and the
    requests a prefill row follows a verify row of, by why left out."""
    rows, preempted = defaultdict(list), set()
    files = sorted(Path(steps_dir).glob("dp*[0-9].jsonl"))
    if not files:
        raise ValueError(f"{steps_dir} holds no dp<r>.jsonl step file")
    for path in files:
        with path.open() as lines:
            for line in map(json.loads, lines):
                if line.get("is_dummy_run"):
                    continue
                for (req, _, context), (_, _, decode) in zip(
                    line["batch"], line["rows"]
                ):
                    if decode:
                        rows[path.stem, req].append(context)
                    elif (path.stem, req) in rows:
                        preempted.add((path.stem, req))
    for key in sorted(preempted):
        rows.pop(key, None)
    return rows, {"preempted": len(preempted)}


def accepted(contexts: list[int], width: int) -> list[tuple[int, int]]:
    """``(context, accepted drafts)`` of each verify row of one request whose
    rows sat at `contexts`, but its last two: row ``i`` accepted the growth
    from row ``i + 1`` to row ``i + 2`` less one. A growth outside ``[1,
    width + 1]`` gives ``-1``, which `fitted` counts and leaves out."""
    out = []
    for i in range(len(contexts) - 2):
        a = contexts[i + 2] - contexts[i + 1] - 1
        out.append((contexts[i], a if 0 <= a <= width else -1))
    return out


def fitted(steps_dirs, width: int, edges: list[int]) -> dict:
    """The measured rates of the verify rows in `steps_dirs`, by the bins
    ending below each of `edges` and an open last: per bin its rows and rates,
    pooled, and the rows left out by why."""
    edges = sorted(edges)
    counts = np.zeros((len(edges) + 1, width + 1), np.int64)
    left = defaultdict(int)
    for steps_dir in steps_dirs:
        rows, out = verify_rows(steps_dir)
        for why, n in out.items():
            left[why] += n
        for contexts in rows.values():
            for context, a in accepted(contexts, width):
                if a < 0:
                    left["growth outside [1, width + 1]"] += 1
                    continue
                counts[np.searchsorted(edges, context, side="right"), a] += 1
    bins = []
    for i, row in enumerate(counts):
        n = int(row.sum())
        rates = [float(row[j + 1 :].sum() / n) if n else None for j in range(width)]
        bins.append(
            {"below": edges[i] if i < len(edges) else None, "rows": n}
            | ({"rates": rates} if n else {})
        )
    pooled = counts.sum(axis=0)
    n = int(pooled.sum())
    return {
        "bins": bins,
        "pooled": {
            "rows": n,
            "rates": (
                [float(pooled[j + 1 :].sum() / n) for j in range(width)] if n else None
            ),
        },
        "left_out": dict(left),
    }


def _measured_doc(fit: dict, width: int, name: str, record: str) -> dict:
    """A ``measured`` curve file of `fit`, its empty bins merged into the next
    bin that holds rows, or the last that does."""
    kept = [
        {"below": b["below"], "rates": b["rates"], "rows": b["rows"]}
        for b in fit["bins"]
        if b["rows"]
    ]
    if not kept:
        raise ValueError("no verify row holds a reading; nothing to write")
    kept[-1]["below"] = None  # the last bin holding rows takes the open end
    return checked(
        {
            "format": FORMAT,
            "name": name,
            "method": "measured",
            "record": record,
            "sources": [f"compass fit acceptance on {record}"],
            "axis": AXIS,
            "curves": [{"draft_tokens": width, "bins": kept}],
        }
    )


def _recorded(steps_dir) -> list[float] | None:
    """The pooled rates of the histograms ``dp<r>.acceptance.json`` in
    `steps_dir` holds, None when it holds none."""
    from collections import Counter

    counts, width = Counter(), None
    for path in sorted(Path(steps_dir).glob("dp*.acceptance.json")):
        held = json.loads(path.read_text())
        width = held["draft_tokens"]
        counts.update({int(a): n for a, n in held["distribution"].items()})
    rows = counts.total()
    if not rows:
        return None
    return [sum(n for a, n in counts.items() if a > i) / rows for i in range(width)]


def _show(doc: dict) -> str:
    lines = [f"{doc['name']} ({doc['method']}, {doc.get('digest') or digest(doc)})"]
    for c in doc["curves"]:
        curve = resolved(doc, c["draft_tokens"])
        lines.append(f"  draft_tokens {c['draft_tokens']}:")
        low = 0
        for b, rates, n in zip(c["bins"], curve.rates, curve.lengths()):
            high = "inf" if b["below"] is None else b["below"]
            shown = ", ".join(f"{r:.3f}" for r in rates)
            lines.append(f"    [{low}, {high}): AL {n:.3f}  rates [{shown}]")
            low = b["below"]
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(
        prog="compass fit acceptance", description=__doc__.split("\n\n")[0]
    )
    p.add_argument("steps", nargs="*", metavar="STEPS_DIR")
    p.add_argument("--show", metavar="FILE")
    p.add_argument("--draft-tokens", type=int)
    p.add_argument("--bins", help="the contexts each bin but the last ends below")
    p.add_argument("--name")
    p.add_argument("--out", metavar="FILE")
    args = p.parse_args(argv)
    if args.show:
        print(_show(load(args.show)))
        return
    if not args.steps or not args.draft_tokens or not args.bins:
        p.error("STEPS_DIR, --draft-tokens and --bins, or --show FILE")
    edges = [int(x) for x in args.bins.split(",") if x]
    fit = fitted(args.steps, args.draft_tokens, edges)
    low = 0
    for b in fit["bins"]:
        high = "inf" if b["below"] is None else b["below"]
        if b["rows"]:
            al = 1 + sum(b["rates"])
            shown = ", ".join(f"{r:.3f}" for r in b["rates"])
            print(f"[{low}, {high}): rows {b['rows']}  AL {al:.3f}  rates [{shown}]")
        else:
            print(f"[{low}, {high}): rows 0")
        low = b["below"]
    pooled = fit["pooled"]
    if pooled["rows"]:
        print(
            f"pooled: rows {pooled['rows']}  AL {1 + sum(pooled['rates']):.4f}  "
            f"rates {[round(r, 4) for r in pooled['rates']]}"
        )
    for steps_dir in args.steps:
        if (held := _recorded(steps_dir)) is not None:
            print(
                f"{steps_dir}: its histograms' rates {[round(r, 4) for r in held]}, "
                f"AL {1 + sum(held):.4f}"
            )
    print(f"left out: {fit['left_out'] or 'none'}")
    if args.out:
        record = ",".join(str(Path(s).resolve()) for s in args.steps)
        doc = _measured_doc(
            fit, args.draft_tokens, args.name or Path(args.out).stem, record
        )
        Path(args.out).write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {args.out} ({digest(doc)})")


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
