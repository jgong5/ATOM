# SPDX-License-Identifier: MIT
"""A side pair's designed segments, as the traces `client.sh --traces` sends, and their plans.

    PYTHONPATH=$T python3 scripts/compass/pair/design.py OUT CONFIG --prefill <ATOM args> --decode <ATOM args>

Each side's ATOM arguments are read by ATOM's own parser, so an option they omit
takes ATOM's default: its DP ranks (each TP rank under DP attention), its
`--max-num-seqs`, its capture sizes (`--cudagraph-capture-sizes`), the prefill
side's `--max-num-batched-tokens` and the decode side's
`--spec-decode-acceptance-length` (1 without a drafter). Everything else comes
from CONFIG's `design`, whose every key is read and no other is taken. Writes
OUT/<segment>.jsonl for each segment below, OUT/plan.json (each segment's
traces, its concurrency, which is its traces, so each is sent once, its
requests, prompt tokens and longest context, and how `sd` and `ldl` are paced)
and OUT/pbadd.plan.json, `pbadd`'s entry alone.

Every prompt is whole `trace_block`-token blocks with hash ids local to its
trace, so a lane's later turn extends its earlier one and no two lanes share a
block; traces are named `<id_prefix>-<segment>-...` and request
`trace_model`. A ladder ends a row at the decode step its pacing table
(`step_ms`, ms a step by rung) puts it at, so an output is
`1 + ceil(acceptance x steps)`. "A rank" is a DP rank of that side.

- `sd`, the decode ladder: `--max-num-seqs` groups of one lane a decode rank,
  each one request at the start, its prompt log-uniform over `sd.prompt` times
  the member's `sd.spread`. Every lane decodes `hold_s` at the top rung, then
  a group ends a row so each rank walks the capture sizes down, `dwell_s` a
  rung or `dwell_s_at` at the rungs it names, then the last group's lanes end
  one by one, `lone_s` apart.
- `sp`, the prefill sequences ladder: `--max-num-seqs` lanes a prefill rank,
  their first turns at the start (`sp.prompt`), each later turn its output
  and a `sp.delta` more, `gap_s` after its previous response; every turn
  outputs `sp.out`. Wave w holds the lanes a rank of `--max-num-seqs`, then
  of each capture size down, so prefill steps take each size.
- `b<N>` for each N of `bursts`, and `pb<S>`, S the prefill `--max-num-seqs`:
  N (twice S) requests a prefill rank at once, each a first turn of `sp`.
- `ldp`, `ldl`, `ldl2`, the long-context decode ladder: `ldl.groups` traces,
  group g's prefix at `ldl.levels[g % levels]`, spread 10% either way over its
  level's groups; `ldp` sends each prefix alone, and `ldl` and `ldl2` the same
  ids, so their prefixes are Store restores: each the prefix again, then
  `ldl.children` subagents of the prefix and an `ldl.suffix` more. A rank's
  children walk the capture sizes down from the rung they fill, `dwell_s` at
  rungs from `dense_from`, `dwell_low_s` below, after `hold_s`, the last row's
  one by one, `lone_s` apart; `ldl` ends the shortest level's children first,
  `ldl2` the longest's. `kv_bytes_a_token` sizes the plan's KV transfer.
- `pbadd`, short prefills behind a busy step, one trace a cell, sent one at a
  time: a one-block turn, a shield a prefill rank (the step budget less
  `shield_margin` fresh tokens) at `shield_s`, then k targets a rank at
  `target_s`, each a shield's first h tokens and n fresh, for n of `tokens`, h
  of `history`, k 1, `reps` times, then k of `fill_k`, n of `fill_tokens`, h
  of `fill_history`, `fill_reps` times; subagents last `duration_ms`.
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from atom.compass.calib.design import interleave
from atom.compass.drive.runfile import _dp_width, _engine_args
from atom.model_engine.arg_utils import parse_size_list

USAGE = "usage: design.py OUT CONFIG --prefill <ATOM args> --decode <ATOM args>"
K = 1024
#: The keys of CONFIG's `design` and of each of its sections.
KEYS = {
    "design": {"trace_model", "trace_block", "id_prefix", "lone_s", "sd", "sp"}
    | {"bursts", "ldl", "pbadd"},
    "sd": {"prompt", "spread", "hold_s", "dwell_s", "dwell_s_at", "step_ms"},
    "sp": {"prompt", "delta", "out", "gap_s"},
    "ldl": {"levels", "groups", "children", "suffix", "hold_s", "dwell_s"}
    | {"dwell_low_s", "dense_from", "kv_bytes_a_token", "step_ms"},
    "pbadd": {"tokens", "history", "reps", "fill_k", "fill_tokens", "fill_history"}
    | {"fill_reps", "shield_margin", "shield_s", "target_s", "duration_ms"},
}
#: When an `ldl` child is spawned, s after its trace starts, and how far apart
#: two children's fresh hash ids start, more than a suffix's blocks.
SPAWN_S, CHILD_IDS = 0.5, 64


def refuse(why: str):
    sys.exit(f"refused: {why}")


class Traces:
    """Trace documents in the config's trace model, block and id prefix."""

    def __init__(self, design: dict):
        self.model, self.block = design["trace_model"], design["trace_block"]
        self.prefix = design["id_prefix"]

    def whole(self, tokens: float) -> int:
        return self.block * round(tokens / self.block)

    def blocks(self, tokens: int) -> int:
        """`tokens` rounded up to whole blocks."""
        return self.block * -(-tokens // self.block)

    def cycled(self, span: list, i: int) -> int:
        """The i-th of the whole-block sizes from span[0] to span[1], cycled."""
        lo, hi = (n // self.block for n in span)
        return self.block * (lo + i % (hi - lo + 1))

    def request(self, t: float, tokens: int, out: int, hash_ids=None) -> dict:
        if hash_ids is None:
            hash_ids = list(range(tokens // self.block))
        return {
            "t": round(t, 3),
            "type": "s",
            "model": self.model,
            "in": tokens,
            "out": out,
            "hash_ids": hash_ids,
        }

    def subagent(self, agent: int, inner: dict, duration_ms: int) -> dict:
        return {
            "t": inner["t"],
            "type": "subagent",
            "agent_id": f"agent_{agent:03d}",
            "subagent_type": "Explore",
            "duration_ms": duration_ms,
            "total_tokens": inner["in"] + inner["out"],
            "tool_use_count": 0,
            "status": "completed",
            "requests": [inner],
            "models": [self.model],
        }

    def trace(self, name: str, requests: list) -> dict:
        return {
            "id": f"{self.prefix}-{name}",
            "models": [self.model],
            "block_size": self.block,
            "hash_id_scope": "local",
            "requests": requests,
        }


def side(argv: list) -> SimpleNamespace:
    """What the segments read of one side's ATOM arguments."""
    engine = _engine_args(argv)
    return SimpleNamespace(
        engine=engine,
        ranks=_dp_width(argv),
        seqs=engine.max_num_seqs,
        budget=engine.max_num_batched_tokens,
        rungs=sorted(parse_size_list(engine.cudagraph_capture_sizes), reverse=True),
    )


def acceptance(engine) -> float:
    """Tokens a decode step: ATOM's forced acceptance length, 1 without a drafter."""
    if not (engine.method and engine.num_speculative_tokens > 0):
        return 1.0
    if engine.spec_decode_acceptance_length is None:
        refuse(
            "the decode side drafts with no --spec-decode-acceptance-length, "
            "which sizes each ladder's outputs"
        )
    return engine.spec_decode_acceptance_length


def table(step_ms: dict) -> dict:
    return {int(r): float(ms) for r, ms in step_ms.items()}


def ladder(
    rows: int, rungs: list, dwell: dict, hold: float, step_ms: dict, whole: bool
):
    """When each of a decode rank's `rows` rows ends, in decode steps, top
    first: `hold` s at the rung `rows` fills, then `dwell[rung]` s a rung, spread
    over the row counts it holds. `whole` rounds the hold's and each rung's
    steps first. Returns the hold's steps, each held rung's steps and the ends."""
    if rows > rungs[0]:
        refuse(f"{rows} rows a decode rank pass its widest capture size {rungs[0]}")
    rung = {n: min(r for r in rungs if r >= n) for n in range(1, rows + 1)}
    held = Counter(rung.values())
    if missing := sorted(set(held) - set(step_ms)):
        refuse(f"no decode step time paces rungs {missing}")
    steps = {r: dwell[r] * 1000 / step_ms[r] for r in rungs if held[r]}
    at = hold * 1000 / step_ms[rung[rows]]
    if whole:
        steps, at = {r: round(s) for r, s in steps.items()}, round(at)
    hold_steps, ends = at, []
    for n in range(rows, 0, -1):
        at += steps[rung[n]] / held[rung[n]]
        ends.append(round(at))
    return hold_steps, steps, ends


def sd(t: Traces, cfg: dict, d, accept: float, lone_s: float):
    if len(cfg["spread"]) != d.ranks:
        refuse(
            f"sd.spread holds {len(cfg['spread'])} members, one a decode rank, "
            f"and the decode side runs {d.ranks}"
        )
    rows, step_ms = d.seqs, table(cfg["step_ms"])
    named = {int(r): float(s) for r, s in cfg["dwell_s_at"].items()}
    dwell = {r: named.get(r, cfg["dwell_s"]) for r in d.rungs}
    hold_steps, steps, ends = ladder(rows, d.rungs, dwell, cfg["hold_s"], step_ms, True)
    lone = round(lone_s * 1000 / step_ms[d.rungs[-1]])
    last = [ends[-1] + j * lone for j in range(d.ranks)]
    lo, hi = cfg["prompt"]
    prompts = interleave(
        [t.whole(lo * (hi / lo) ** ((i + 0.5) / rows)) for i in range(rows)]
    )
    lanes = []
    for g, (p, end) in enumerate(zip(prompts, ends)):
        for m, f in enumerate(cfg["spread"]):
            stop = last[m] if g == rows - 1 else end
            out = 1 + math.ceil(accept * stop)
            lanes.append(
                t.trace(f"sd-g{g:02d}-m{m}", [t.request(0.0, t.whole(p * f), out)])
            )
    plan = {
        "hold_steps": hold_steps,
        "rung_steps": steps,
        "group_end_steps": ends,
        "last_group_end_steps": last,
        "est_seconds": cfg["hold_s"]
        + sum(dwell[r] for r in steps)
        + (d.ranks - 1) * lone_s,
    }
    return lanes, plan


def sp(t: Traces, cfg: dict, p):
    waves = [min(p.seqs, w) for w in [p.seqs, *p.rungs]]
    lanes = []
    for i in range(p.ranks * p.seqs):
        n, at = t.cycled(cfg["prompt"], i), 0.0
        turns = [t.request(at, n, cfg["out"])]
        for j in range(1, sum(1 for w in waves if i // p.ranks < w)):
            at += cfg["gap_s"]
            n += t.blocks(cfg["out"]) + t.cycled(cfg["delta"], i + j)
            turns.append(t.request(at, n, cfg["out"]))
        lanes.append(t.trace(f"sp-{i:03d}", turns))
    return lanes, {"waves_lanes_a_rank": waves, "gap_s": cfg["gap_s"]}


def burst(t: Traces, name: str, a_rank: int, ranks: int, first: dict) -> list:
    return [
        t.trace(
            f"{name}-{i:03d}",
            [t.request(0.0, t.cycled(first["prompt"], i), first["out"])],
        )
        for i in range(ranks * a_rank)
    ]


def ldl(t: Traces, cfg: dict, d, accept: float, lone_s: float):
    levels, groups, children = cfg["levels"], cfg["groups"], cfg["children"]
    step_ms, total = table(cfg["step_ms"]), groups * children
    rows = total // d.ranks
    dwell = {
        r: cfg["dwell_s"] if r >= cfg["dense_from"] else cfg["dwell_low_s"]
        for r in d.rungs
    }
    _, steps, ends = ladder(rows, d.rungs, dwell, cfg["hold_s"], step_ms, False)
    lone = round(lone_s * 1000 / step_ms[d.rungs[-1]])
    last = [ends[-1] + j * lone for j in range(d.ranks)]
    per = max(1, groups // len(levels))
    prefix = [
        t.whole(
            levels[g % len(levels)] * (0.9 + 0.2 * (g // len(levels)) / max(1, per - 1))
        )
        for g in range(groups)
    ]
    kids = [(g, c) for g in range(groups) for c in range(children)]
    segments = {
        "ldp": [
            t.trace(f"ldl-g{g:02d}", [t.request(0.0, prefix[g], 1)])
            for g in range(groups)
        ]
    }
    for name, longest_last, base in (
        ("ldl", True, 10_000_000),
        ("ldl2", False, 20_000_000),
    ):
        # Children end level by level, the shortest first in ldl and the longest
        # in ldl2, so each rung holds both mixes; the i-th to end leaves at its
        # ranks' row i // ranks, the last row's one by one.
        sign = 1 if longest_last else -1
        order = sorted(kids, key=lambda k: (sign * (k[0] % len(levels)), k[1], k[0]))
        end_of = {
            k: last[i % d.ranks] if i // d.ranks >= rows - 1 else ends[i // d.ranks]
            for i, k in enumerate(order)
        }
        traces = []
        for g in range(groups):
            reqs = [t.request(0.0, prefix[g], 1)]
            for c in range(children):
                x, end = g * children + c, end_of[(g, c)]
                suffix, first = t.cycled(cfg["suffix"], x), base + x * CHILD_IDS
                ids = list(range(prefix[g] // t.block)) + list(
                    range(first, first + suffix // t.block)
                )
                inner = t.request(
                    SPAWN_S, prefix[g] + suffix, 1 + math.ceil(accept * end), ids
                )
                lasts = int(1000 * (SPAWN_S + end * step_ms[cfg["dense_from"]] / 1000))
                reqs.append(t.subagent(c, inner, lasts))
            traces.append(t.trace(f"ldl-g{g:02d}", reqs))
        segments[name] = traces
    by_level = {}
    for g in range(groups):
        by_level.setdefault(levels[g % len(levels)] // K, []).append(prefix[g])
    dense = sum(1 for r in steps if r >= cfg["dense_from"])
    kv = float(cfg["kv_bytes_a_token"])
    plan = {
        "groups": groups,
        "children": children,
        "rows_a_rank": rows,
        "row_end_steps": ends,
        "last_ends": last,
        "prefix_tokens_by_level_k": by_level,
        "prime_prefill_tokens": sum(prefix),
        "child_suffix_tokens": sum(t.cycled(cfg["suffix"], i) for i in range(total)),
        "child_context_tokens": sum(prefix[g] for g, _ in kids),
        "kv_bytes_a_token_fp8": kv,
        "est_seconds_a_ladder": round(
            cfg["hold_s"]
            + cfg["dwell_s"] * dense
            + cfg["dwell_low_s"] * (len(steps) - dense)
            + (d.ranks - 1) * lone_s
        ),
    }
    plan["kv_transfer_bytes_a_ladder"] = round(plan["child_context_tokens"] * kv)
    plan["step_ms"] = step_ms
    return segments, plan


def pbadd(t: Traces, cfg: dict, p):
    shield = p.budget - cfg["shield_margin"]

    def ids(start: int, tokens: int) -> list:
        return list(range(start, start + tokens // t.block))

    def cell(n: int, h: int, k: int, r: int) -> dict:
        shields = [ids(1_000_000 * (j + 1), shield) for j in range(p.ranks)]
        reqs = [t.request(0.0, t.block, 1)]
        for j, sh in enumerate(shields):
            reqs.append(
                t.subagent(
                    j, t.request(cfg["shield_s"], shield, 1, sh), cfg["duration_ms"]
                )
            )
        for i in range(p.ranks * k):
            own = shields[i % p.ranks][: h // t.block] + ids(
                1_000_000 * (p.ranks + 1 + i), n
            )
            target = t.request(cfg["target_s"], h + n, 1, own)
            reqs.append(t.subagent(p.ranks + i, target, cfg["duration_ms"]))
        return t.trace(f"pbadd-n{n}-h{h // K}k-k{k}-r{r}", reqs)

    # Repetitions outermost: an early stop still holds every cell.
    grid = [
        (n, h, 1, r)
        for r in range(cfg["reps"])
        for h in cfg["history"]
        for n in cfg["tokens"]
    ]
    grid += [
        (n, h, k, r)
        for r in range(cfg["fill_reps"])
        for k in cfg["fill_k"]
        for h in cfg["fill_history"]
        for n in cfg["fill_tokens"]
    ]
    cells = [cell(*at) for at in grid]
    prompts = [q["in"] for q in flat(cells)]
    entry = {
        "traces": len(cells),
        "concurrency": 1,
        "requests": len(prompts),
        "prompt_tokens": sum(prompts),
        "max_context": max(prompts),
        "targets": p.ranks * sum(k for _, _, k, _ in grid),
        "shield_tokens": shield,
        "history": cfg["history"],
        "design": "design_pbadd.py",  # its first generator, kept as `options` keeps
    }
    return cells, entry


def flat(traces: list) -> list:
    """Every request of `traces`, a subagent's in its place."""
    return [
        q
        for x in traces
        for r in x["requests"]
        for q in (r["requests"] if r["type"] == "subagent" else [r])
    ]


def options(out: Path, design: dict, p, d) -> dict:
    """The plan's `args`: the options of the generator that first wrote these
    segments, each as text, kept so a plan written here compares with its plans
    byte for byte. It held the pacing tables itself, an option overriding them
    None when not given; here the tables are the config's, whole."""
    sd, ldl = design["sd"], design["ldl"]
    given = {
        "out": out,
        "d_rows": d.seqs,
        "d_rungs": ",".join(map(str, d.rungs)),
        "d_prompt": ",".join(map(str, sd["prompt"])),
        "dwell": sd["dwell_s"],
        "dwell_map": sd["dwell_s_at"],
        "hold": sd["hold_s"],
        "d_step_ms": None,
        "p_lanes": p.ranks * p.seqs,
        "p_gap": design["sp"]["gap_s"],
        "bursts": ",".join(map(str, design["bursts"])),
        "ldl": True,
        "ldl_groups": ldl["groups"],
        "ldl_children": ldl["children"],
        "ldl_dwell": ldl["dwell_s"],
        "ldl_dwell_low": ldl["dwell_low_s"],
        "ldl_hold": ldl["hold_s"],
        "ldl_step_ms": None,
    }
    return {k: str(v) for k, v in given.items()}


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 3 or argv[2] != "--prefill" or "--decode" not in argv:
        sys.exit(USAGE)
    out, config, cut = Path(argv[0]), Path(argv[1]), argv.index("--decode")
    p, d = side(argv[3:cut]), side(argv[cut + 1 :])
    design = json.loads(config.read_text()).get("design")
    if not isinstance(design, dict):
        refuse(f"{config} holds no design")
    for name, keys in KEYS.items():
        part = design if name == "design" else design.get(name)
        if not isinstance(part, dict) or set(part) != keys:
            got = set(part) if isinstance(part, dict) else set()
            refuse(
                f"{config}'s {name} lacks {sorted(keys - got)} and holds "
                f"{sorted(got - keys)}, which design.py does not read"
            )
    t, accept, lone_s = Traces(design), acceptance(d.engine), design["lone_s"]
    sd_lanes, sd_plan = sd(t, design["sd"], d, accept, lone_s)
    sp_lanes, sp_plan = sp(t, design["sp"], p)
    segments = {"sd": sd_lanes, "sp": sp_lanes}
    for n in design["bursts"]:
        segments[f"b{n}"] = burst(t, f"b{n}", n, p.ranks, design["sp"])
    ldl_segments, ldl_plan = ldl(t, design["ldl"], d, accept, lone_s)
    segments |= ldl_segments
    segments[f"pb{p.seqs}"] = burst(t, f"pb{p.seqs}", 2 * p.seqs, p.ranks, design["sp"])
    cells, entry = pbadd(t, design["pbadd"], p)
    plan = {
        "sd": sd_plan,
        "sp": sp_plan,
        "d_step_ms": table(design["sd"]["step_ms"]),
        "args": options(out, design, p, d),
        "segments": {},
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, traces in (*segments.items(), ("pbadd", cells)):
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in traces)
        )
    for name, traces in segments.items():
        requests = flat(traces)
        plan["segments"][name] = {
            "traces": len(traces),
            "concurrency": len(traces),
            "requests": len(requests),
            "prompt_tokens": sum(r["in"] for r in requests),
            "max_context": max(r["in"] + r["out"] for r in requests),
        }
    plan["segments"]["pbadd"], plan["ldl"] = entry, ldl_plan
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    (out / "pbadd.plan.json").write_text(json.dumps(entry, indent=1) + "\n")


if __name__ == "__main__":
    main()
