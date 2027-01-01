# SPDX-License-Identifier: MIT
"""`compass trace prewarm`: earlier simulated runs' step shapes that their store
holds no op graph at, traced ahead of the next run.

    compass trace prewarm RUN_DIR... [--jobs N] [--store S]

Each RUN_DIR is the `--out` of an op-graph `compass run` that ended, so it
holds its run file, its `run.json` and its step records; every RUN_DIR names
one store, one set of ATOM arguments and one device, and anything else
refuses. The graphs go into that store, or into `--store`'s, for a run on
another store. Its shapes are its steps', as the op-level backend prices them
(`capture.population_shapes`). A shape the store holds a graph at, by the key
a run's lookup reads (`forward.structure`, `capture.lookup`), is held; each
other is traced as a run's lookup traces it lazily (`run._trace`): alone, in
a spawned process that declares the runs' device and keeps its tracer for
its later shapes, its graphs published in the store; `--jobs` processes at
once, one by default. A graph is keyed by the performance environment it was
traced under, so this process's must be the one the runs' engine files
state. A run after the pre-warm still traces lazily each shape the store
does not hold.

Refused besides: a tree with uncommitted files, whose traces would publish
nothing (`run.uncommitted`); and a DP run with no drafter, which reads its
prefills from graphs that hold G (`run._op_graphs`), as `compass trace ops
--population --symbolic` traces them.

Prints the shapes, how many the store held and how many were traced, and the
wall seconds; exits 1, naming each, when a trace failed.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

#: What each entry a pre-warm publishes states as its command.
COMMAND = "compass trace prewarm: a trace of {}"


def _run_file(dirs: list[str]) -> dict:
    """The run file every directory of `dirs` names its store, ATOM arguments
    and device by, refusing directories that name two."""
    from compass.cost.records import RUN_FILE
    from compass.cost.spec import MachineSpec
    from compass.engines.atom.run import ATOM_ARGS

    named = {}
    for d in dirs:
        run = json.loads((Path(d) / RUN_FILE).read_text())
        if ATOM_ARGS not in run:
            raise ValueError(f"{d}'s run file states no ATOM arguments to trace by")
        arch = MachineSpec.from_mapping(run["machine"]).value("device.arch")
        named[d] = run["store"], tuple(run[ATOM_ARGS]), arch
    if len(set(named.values())) > 1:
        raise ValueError(
            "the runs name more than one store, ATOM arguments or device: "
            + "; ".join(f"{d}: {v[0]} on {v[2]}" for d, v in named.items())
        )
    return dict(zip(("store", "atom_args", "arch"), named[dirs[0]]))


def _env_refusal(dirs: list[str]) -> str | None:
    """Why this process's performance environment is not the one each run's
    engine file states (`step_grid.keyed_env`), or None."""
    from compass.cost.records import stated_engine
    from compass.engines.atom.run.step_grid import keyed_env

    for d in dirs:
        stated = stated_engine(min((Path(d) / "steps").glob("dp*[0-9].jsonl")))
        here = keyed_env(stated)
        if (env := stated.get("env")) is not None and env != here:
            moved = [k for k in sorted({*env, *here}) if env.get(k) != here.get(k)]
            return f"{d}'s engine ran under another performance environment: {moved}"
    return None


def missing(dirs: list[str], store: str, atom_args, arch: str) -> tuple[list, int]:
    """The shapes the runs `dirs` stepped at that `store` holds no graph at, in
    their first step's order, and how many shapes they stepped at; held where
    the store holds the graph a run's lookup reads at the shape for a step's
    target or for its drafter, under the config the server resolves on `arch`
    (`drive.run._config`)."""
    from compass.cost.artifacts import ArtifactStore
    from compass.engines.atom.capture.forward import structure
    from compass.engines.atom.drive.run import _config
    from compass.engines.atom.run import traced_source
    from compass.pricing.op.capture import lookup, population_shapes

    config = _config(list(atom_args), arch)
    spec = getattr(config, "speculative_config", None)
    drafts = spec.num_speculative_tokens if spec else 0
    if config.parallel_config.data_parallel_size > 1 and not drafts:
        raise ValueError(
            "a DP run with no drafter reads its prefills from graphs that hold "
            "G, which a pre-warm does not trace: `compass trace ops --population "
            "--symbolic` traces them"
        )
    ran = population_shapes(dirs, config.enable_tbo, drafts, config.enable_tbo_decode)
    shapes = list(dict.fromkeys(ran))
    held, source = ArtifactStore(store), traced_source()

    def key(shape, draft: bool) -> str:
        return structure(
            config, shape.phase, True, arch, True, draft, None, shape.micro_batch
        )

    def holds(shape) -> bool:
        # held under either key: one trace of a shape publishes its target's
        # graph and its drafter's, and a run asks a drafter's shape under the
        # drafter's key
        text = str(shape)
        keys = (key(shape, draft) for draft in (False, True))
        return any(lookup(held, at, text, source) is not None for at in keys)

    return [s for s in shapes if not holds(s)], len(shapes)


def _traced(job: tuple) -> str | None:
    """Trace one shape as a run's lookup does (`run._trace`); why it failed, or
    None."""
    from compass.engines.atom.run import _trace

    store, atom_args, arch, shape = job
    try:
        _trace(store, list(atom_args), arch, shape, command=COMMAND.format(shape))
    except Exception as failed:  # noqa: BLE001 -- each failure is named
        return f"{shape}: {type(failed).__name__}: {failed}"
    return None


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="compass trace prewarm", description=__doc__)
    p.add_argument("runs", nargs="+", help="an ended op-graph `compass run --out`")
    p.add_argument("--jobs", type=int, default=1, help="processes tracing at once")
    p.add_argument("--store", help="the store to fill, by default the runs' own")
    args = p.parse_args(argv)
    if args.jobs < 1:
        p.error("--jobs: at least 1")
    from compass.engines.atom.run import uncommitted

    run = _run_file(args.runs)
    run["store"] = args.store or run["store"]
    if why := _env_refusal(args.runs):
        raise ValueError(why)
    if uncommitted():
        raise ValueError(
            "this tree holds uncommitted files, so its traces would publish "
            "nothing: commit them, or pre-warm from a snapshot"
        )
    began = time.monotonic()
    shapes, total = missing(args.runs, **run)
    print(
        f"{total} shapes, {total - len(shapes)} held, {len(shapes)} to trace",
        flush=True,
    )
    jobs = [(run["store"], run["atom_args"], run["arch"], s) for s in shapes]
    from compass.engines.atom.drive.on_arch import declare

    # Each process declares the runs' device before aiter loads, as a run's
    # lazy trace process does: this one has loaded it.
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        args.jobs, mp_context=spawn, initializer=declare, initargs=(run["arch"],)
    ) as pool:
        failed = [why for why in pool.map(_traced, jobs) if why]
    print(
        f"traced {len(shapes) - len(failed)} in {time.monotonic() - began:.0f} s, "
        f"{len(failed)} failed",
        flush=True,
    )
    for why in failed:
        print(f"failed: {why}", file=sys.stderr)
    if failed:
        raise SystemExit(1)
