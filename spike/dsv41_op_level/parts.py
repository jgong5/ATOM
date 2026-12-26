# SPDX-License-Identifier: MIT
"""Record parts for the op-level spike: smaller record directories cut from a
`compass record` real, each a run.json and its ranks' step lines.

    python3 parts.py plan RECORD OUT
        OUT/r<rung>/ for each decode rung the record's steps ran at and
        OUT/prefill/: a step holding a rank's prefill is the prefill part's,
        any other step the part of the rung its ranks' decodes replayed (the
        group's, as DP pads every rank to it); each part holds all of its
        steps' rank lines, dummy runs included, as `measure ops --plan`
        reads a record (`population_steps`).
    python3 parts.py split PART K OUT
        OUT/<part>_<i>/ for i below K: PART's steps cut into K runs of about
        as many steps each by the most context a step's rows hold, so each
        measure-ops unit of one reads a context range of its own; a prefill
        part's by the most tokens a rank's rows hold, each run with the
        part's decode step of fewest rows at the least context; each holds all of its steps' rank lines, as
        PART does.
    python3 parts.py trace OUT K RECORD...
        OUT/t<k>/ for k below K (OUT/t<k>_<j>/ for the j-th RECORD a part
        holds lines of): each distinct shape key of a rank line (`line_key`),
        a DP dummy prefill view's included, held once, by its first line, for
        `compass trace ops --population` runs side by side that trace no
        shape twice. A prefill's key holds its DP group's batch, which its
        drafter runs at, and its written line states it (`restored`), since a
        part holds none of the group's other lines.

Stdlib only; prints what it wrote.
"""

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path


def ranks(record: Path) -> dict[str, list[dict]]:
    """Each rank file's lines, by file name (``dp<r>.jsonl``)."""
    files = sorted((record / "steps").glob("dp*[0-9].jsonl"))
    if not files or not (record / "run.json").is_file():
        raise SystemExit(f"{record} is not a record: no run.json or steps/dp*.jsonl")
    return {f.name: [json.loads(t) for t in f.read_text().splitlines()] for f in files}


def group_batches(record: Path, lines: dict[str, list[dict]]) -> dict[int, int]:
    """Per step of `record`'s rank `lines`, the batch a DSpark drafter's pass
    runs at on every rank of its DP group (`step_labels.group_draft_widths`,
    as `population_steps` reads it): the smallest rung of the ladder the
    engine file beside its first rank file states that holds the most rows a
    rank scheduled, a dummy none, at least one; past the ladder, that count.
    Empty for a group of one, or where that file states no DSpark drafter."""
    engine = (record / "steps" / next(iter(lines), "")).with_suffix(".engine.json")
    engine = json.loads(engine.read_text()) if engine.is_file() else {}
    if len(lines) < 2 or (engine.get("speculative") or (None,))[0] != "dspark":
        return {}
    widest: dict[int, int] = {}
    for held in lines.values():
        for s in held:
            rows = 0 if s["is_dummy_run"] else len(s["rows"])
            widest[s["step"]] = max(rows, widest.get(s["step"], 1))
    ladder = engine["ladder"]
    return {step: next((r for r in ladder if r >= n), n) for step, n in widest.items()}


def view(line: dict) -> dict | None:
    """The line a rank line's shapes are traced off (`population_steps`): a
    dummy run whose line holds a prefill row as the one-token sampling row
    `population_steps` lists it at, the view the op-level backend prices
    (`step_linear.dummy_view`); any other dummy run, or a line stating no
    rows, None."""
    if line["is_dummy_run"]:
        held = line.get("rows")
        if not held or held[0][2]:
            return None
        line = line | {"rows": [[1, 1, False]], "produces_output": True}
        return line | {"draft_bs": None, "target_bs": None}
    return line if "rows" in line else None


def line_key(line: dict, group: int | None = None) -> tuple | None:
    """What a rank line's traced shapes depend on (`population_steps`,
    `op_graph.step_shape`), off its `view`, None where it has none; last,
    for a prefill whose line states no `draft_bs`, `group`, its DP group's
    batch at its step (`group_batches`), which its drafter runs at, else
    None."""
    line = view(line)
    if line is None:
        return None
    rows = line["rows"]
    held = (
        line.get("moe_rows"),
        line.get("target_bs"),
        line.get("draft_bs"),
        line.get("draft_moe_rows"),
        bool(line.get("produces_output")),
    )
    if all(r[2] for r in rows):
        return (
            "decode",
            line["rung"],
            len(rows),
            tuple(sorted({r[0] for r in rows})),
            *held,
            None,
        )
    group = group if line.get("draft_bs") is None else None
    return ("prefill", sum(r[0] for r in rows), len(rows), *held, group)


def restored(line: dict, group: int | None) -> dict:
    """`line` as a part writes it, its key's `group` (`line_key`) restored:
    where it holds one, its `view` stating that batch as its `draft_bs`,
    which `population_steps` reads a drafter's width off before its group's,
    with `draft_moe_rows` its target's `moe_rows` where it states none, the
    G a drafter stating neither reads (`op_graph.drafter_g`); a dummy's view
    as a run's line, as `population_steps` reads a dummy's `draft_bs` as none.
    Each of its shapes is then the one its whole record lists it at."""
    if group is None:
        return line
    line = view(line) | {"is_dummy_run": False, "draft_bs": group}
    if line.get("draft_moe_rows") is None:
        line["draft_moe_rows"] = line.get("moe_rows")
    return line


def write(record: Path, into: Path, lines: dict[str, list[dict]], steps: set) -> int:
    """`into` as a record of `steps` alone; the number of rank lines."""
    (into / "steps").mkdir(parents=True)
    shutil.copy(record / "run.json", into / "run.json")
    for extra in (record / "steps").glob("dp*.*.json"):
        shutil.copy(extra, into / "steps" / extra.name)
    n = 0
    for name, held in lines.items():
        kept = [line for line in held if line["step"] in steps]
        (into / "steps" / name).write_text("".join(json.dumps(x) + "\n" for x in kept))
        n += len(kept)
    return n


def plan(record: Path, out: Path) -> None:
    lines = ranks(record)
    by_step = defaultdict(list)
    for held in lines.values():
        for line in held:
            by_step[line["step"]].append(line)
    part, contexts = defaultdict(set), {}
    for step, group in by_step.items():
        ran = [x for x in group if not x["is_dummy_run"] and "rows" in x]
        if not ran:
            continue
        if any(not all(r[2] for r in x["rows"]) for x in ran):
            part["prefill"].add(step)
        else:
            part[f"r{max(x['rung'] or len(x['rows']) for x in ran)}"].add(step)
            held = [r[1] for x in ran for r in x["rows"]]
            contexts[min(held), step] = contexts[max(held), step] = step
    # `measure ops --plan` reads decode contexts off its records' decode steps
    # and refuses a plan with none: the prefill part also holds the decode
    # steps of the least and the most row context
    if contexts and part["prefill"]:
        part["prefill"] |= {contexts[min(contexts)], contexts[max(contexts)]}
    for name in sorted(
        part, key=lambda p: (p == "prefill", int(p[1:]) if p != "prefill" else 0)
    ):
        n = write(record, out / name, lines, part[name])
        print(f"{out / name}: {len(part[name])} steps, {n} rank lines")


def split(part: Path, k: int, out: Path) -> None:
    lines = ranks(part)
    most, tokens = defaultdict(int), defaultdict(int)
    for held in lines.values():
        for line in held:
            if not line["is_dummy_run"] and "rows" in line:
                rows = line["rows"]
                most[line["step"]] = max(most[line["step"]], max(r[1] for r in rows))
                if not all(r[2] for r in rows):
                    tokens[line["step"]] = max(tokens[line["step"]], sum(r[0] for r in rows))
    # a prefill part is cut by its steps' tokens, each run holding one decode
    # step, the one of fewest rows at the least context, which `measure ops
    # --plan` reads contexts off: the decode parts measure the decode points
    by = tokens or most
    rows = defaultdict(int)
    for held in lines.values():
        for line in held:
            if not line["is_dummy_run"] and "rows" in line:
                rows[line["step"]] += len(line["rows"])
    decodes = set(most) - set(tokens)
    keep = {min(decodes, key=lambda s: (rows[s], most[s], s))} if tokens else set()
    order = sorted(by, key=lambda step: (by[step], step))
    for i in range(k):
        steps = set(order[i * len(order) // k : (i + 1) * len(order) // k])
        into = out / f"{part.name}_{i}"
        n = write(part, into, lines, steps | keep)
        held = [by[s] for s in steps]
        what = "tokens" if tokens else "context"
        print(f"{into}: {len(steps)} steps (+{len(keep)}), {n} rank lines, {what} {min(held)} to {max(held)}")


def trace(out: Path, k: int, records: list[Path]) -> None:
    """Each distinct `line_key` once, its first rank line (`restored`), dealt
    round-robin into K parts, each a record of those lines alone in their
    rank files: a shape is traced from its own line (`population_steps`), and
    the keys of one line at other group batches share a part, as they share
    its target's shape, so no part traces a shape another part does."""
    first = {}  # line_key -> (record, rank file, line)
    names = {}
    for record in records:
        held_ranks = ranks(record)
        names[record] = list(held_ranks)
        groups = group_batches(record, held_ranks)
        for name, held in held_ranks.items():
            for line in held:
                key = line_key(line, groups.get(line["step"]))
                if key is not None and key not in first:
                    first[key] = record, name, restored(line, key[-1])
    bases = {key[:-1]: None for key in first}  # a key but its group batch
    deal = {base: i % k for i, base in enumerate(bases)}
    picked = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for key, (record, name, line) in first.items():
        picked[deal[key[:-1]]][record][name].append(line)
    for i in range(k):
        for j, (record, files) in enumerate(sorted(picked[i].items())):
            into = out / (f"t{i}" if len(picked[i]) == 1 else f"t{i}_{j}")
            (into / "steps").mkdir(parents=True)
            shutil.copy(record / "run.json", into / "run.json")
            for name in names[record]:
                kept = sorted(files.get(name, []), key=lambda x: x["step"])
                (into / "steps" / name).write_text(
                    "".join(json.dumps(x) + "\n" for x in kept)
                )
            print(f"{into}: {sum(len(v) for v in files.values())} lines")
    print(f"{len(first)} distinct line keys in {k} parts")


if __name__ == "__main__":
    verb, *rest = sys.argv[1:] or [""]
    if verb == "plan" and len(rest) == 2:
        plan(Path(rest[0]), Path(rest[1]))
    elif verb == "split" and len(rest) == 3:
        split(Path(rest[0]), int(rest[1]), Path(rest[2]))
    elif verb == "trace" and len(rest) >= 3:
        trace(Path(rest[0]), int(rest[1]), [Path(r) for r in rest[2:]])
    else:
        raise SystemExit(__doc__)
