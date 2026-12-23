# SPDX-License-Identifier: MIT
"""`compass record`: one instance's real server, with its step record, serving
whatever client runs reach it until it is stopped.

    compass record --gpu G [--host H] [--grpc-port [P]] [--store S] [--sweep] [--trace] --out DIR -- <ATOM args>

`serve` starts the server on the GPUs `--gpu` names with the step record on,
bound to `--host`, 127.0.0.1 unless named, an address a router on another node
reaches, and at its stop writes run.json's identity, unprofiled and with no
workload.
Then each DP rank's record, ``steps/dp<r>.jsonl``, gets its cost lines beside
it (``dp<r>.cost.jsonl``, `step_labels.write_table`; a rank that ran only DP's
dummy forwards gets the version line alone), and run.json its
``engine`` entry: the engine's bounds as the record's engine files state them,
the fields `TARGET` names, at the smallest KV block count any rank states, since
each rank sizes its pool from its own free memory. DP ranks whose engine files
state different bounds otherwise refuse the entry, naming each. A speculative
engine's stop writes ``steps/dp<r>.acceptance.json``, which `compass run
--acceptance-record` reads.
Beside them the frontend writes ``steps/tokenizer.jsonl``, each call of the
served tokenizer with its tokens and its start and end, under a line naming
the tokenizer's backend and fingerprint, ``steps/intake.stamps``, each HTTP
request's intake stamps with its body's bytes
(`compass.engines.atom.run.tokenizer`), and, serving gRPC, ``steps/grpc.stamps``,
each stage of its Session calls (`run.grpc_stamps`).
Until the server stops, their lines are in files in its temp directory, which
``steps/<name>.local`` names; the stop, the server's exit or the SIGTERM a stop
sends, moves them into ``steps/``. A temp directory on NFS or CIFS refuses. A
server that died first leaves the ``.local`` file, naming a path inside the
server's container, and `compass fit host` refuses the record: while that
container runs, ``podman cp <container>:<path> <out>/steps/<name>``, then delete
the ``.local`` file. A container whose ``/tmp`` is a tmpfs, as the quickstart's
is, loses the file at its stop, and the record is taken again.
One record spans the server's lifetime, every
client run it served included; `records.served` splits it per client run.

`--trace` makes it a trace run, a second run of a record's recipe and client
that labels its prefill passes: the server runs ATOM's profiler on every rank
from before the first request to its stop (`serve`), and the record gets its
busy lines (`parity.busy`) before its cost lines, each pipeline stage's beside
its own record. A run under DP refuses it before its server starts.

The server's environment holds `AUTOTUNE_CACHE` as the command's does, 1 when
the command's has none, and ``TRITON_CACHE_DIR`` as the command's does, or the
directory Triton resolves when it has none, and `parity.WRITE_THROUGH` at 0,
or 1 under `--sweep`, whatever the command's says; run.json's ``env`` states
all three, and `parity.torch_cap.ENV` where the command's environment sets it,
which no key takes.
Naming the directory keeps Inductor from putting its own there mid-run. With
the switch on, Triton loads an autotuned kernel's choice for a shape an earlier
server of the same directory tuned; a shape the cache lacks still tunes on its
first launch, inside the record.

run.json's ``aiter_jit_builds`` names each aiter JIT module or kernel built, or begun,
since serve wrote ``server.json``, when ``/health`` first answered
(`aiter_jit`), ``jit_compiles`` times each compile, and ``clock_ns`` copies
``server.json``'s pair of clocks, which places them among the steps: a step
may have waited on a build, so `compass fit steps`, `compass fit host`,
`step_linear_fit` and `validate.cost` cut each step that overlaps one, and
refuse the record when they cut too many (`step_labels.cut_refusal`), and
grading refuses it (`step_labels.refusal`). A server that built none leaves no
entry.
Its ``ptl_changes`` names each change of its cards' PTL state from then until
the stop (`identity.ptl_changes`), which the fits refuse; ``ptl`` is the
state at the stop.

With `--store`, the server's start merges the store's JIT cache library for
this stack into the container's caches, and its stop writes back each artifact
it finished compiling (`jit_cache`); without it no library is touched.

With `--sweep` the server also holds the pacing variables a JIT sweep's steps
need (`sweep.pacing`), which `client.sh --sweep` checks it has, and
`parity.WRITE_THROUGH` at 1: nothing grades a sweep's record, so each rank
writes its lines as they finish, and a rank that dies mid-sweep leaves `sweep
cover` the steps it ran. At 0, a timing record's lines wait for its exit.

`--profile-ops` and `--profile-steps A:B`, the op-level half's profiled pass,
refuse; so does ATOM's ``--load_dummy``: a record times real weights, and MoE
routing follows them; and an ``--api-server-count`` above 1, whose front-end
workers record no response ids, tokenizer lines or intake stamps.

`--grpc-port` has the server also serve ATOM's gRPC service on `--host`, on
port P or, without one, on a port the driver draws, which ``server.json`` names
as ``grpc_url``; ATOM's own ``--grpc-port`` refuses, as its other ports do.
``ATOM_GRPC_DECODE_KV_OUTPUT=1`` refuses: a decode instance's Completions items
then carry its block tables, which a simulated Session does not send.
"""

import argparse
import json
import os
from pathlib import Path

from triton import knobs

from atom.utils import envs
from atom.utils.arg_parser import FlexibleArgumentParser
from compass.core.recording import write_whole
from compass.cost.node import add_gpu_flag
from compass.cost.records import PTL_CHANGES, READY_FILE, RUN_JSON, STEPS
from compass.engines.atom.drive import runfile, serve
from compass.engines.atom.drive.identity import ptl_changes
from compass.engines.atom.drive.sweep import pacing
from compass.engines.atom.parity import WRITE_THROUGH, busy, torch_cap
from compass.pricing.step.step_grid_plan import TARGET
from compass.pricing.step.step_labels import (
    CLOCK,
    builds_since,
    cut_spans,
    label_run,
    write_table,
)

PROG = "compass record"
#: Why a record profiles no ops.
OPS = "the op-level half of the toolchain is not built yet"
#: ATOM's dummy weights flag; its parser reads `_` in a flag as `-`.
LOAD_DUMMY = "--load-dummy"
#: Triton's switch for keeping autotune choices on disk, as `cctraces_sim.sh`
#: sets it for a real cell.
AUTOTUNE_CACHE = "TRITON_CACHE_AUTOTUNING"


def main(argv: list[str]) -> None:
    cut = argv.index("--") if "--" in argv else len(argv)
    args = _parser().parse_args(argv[:cut])
    atom_args = argv[cut + 1 :]
    if args.profile_ops or args.profile_steps:
        raise ValueError(f"--profile-ops and --profile-steps profile ops, and {OPS}")
    for arg in atom_args:
        flag = arg.split("=", 1)[0].replace("_", "-")
        if len(flag) > 2 and flag.startswith("--") and LOAD_DUMMY.startswith(flag):
            raise ValueError(
                f"{arg} is among ATOM's arguments; a record times real weights, "
                "and MoE routing follows them"
            )
    # Parsed as ATOM's server parses it: `_` or `-`, `=N` or `N`, abbreviated.
    frontends = FlexibleArgumentParser(add_help=False)
    frontends.add_argument("--api-server-count", type=int, default=1)
    if (count := frontends.parse_known_args(atom_args)[0].api_server_count) > 1:
        raise ValueError(
            f"--api-server-count {count} is among ATOM's arguments; its front-end "
            "workers record no response ids, tokenizer lines or intake stamps"
        )
    if args.trace:
        refuse_trace(atom_args)
    if envs.ATOM_GRPC_DECODE_KV_OUTPUT:
        raise ValueError(
            "ATOM_GRPC_DECODE_KV_OUTPUT=1 is set; a decode instance's gRPC "
            "Completions items would carry its block tables, which a simulated "
            "Session does not send"
        )
    env = {
        AUTOTUNE_CACHE: os.environ.get(AUTOTUNE_CACHE, "1"),
        "TRITON_CACHE_DIR": knobs.cache.dir,
        # Set either way, so a timing record never inherits the command's 1.
        WRITE_THROUGH: "1" if args.sweep else "0",
    }
    if args.sweep:
        env |= pacing(atom_args)
    if (cap := os.environ.get(torch_cap.ENV)) is not None:
        env[torch_cap.ENV] = cap
    # serve writes server.json when /health first answers, so its mtime is
    # when serving began; a server that never answered served nothing.
    ready = Path(args.out) / READY_FILE
    with ptl_changes(args.gpu, ready) as changes:
        serve.serve(
            atom_args,
            args.out,
            args.gpu,
            extra_env=env,
            host=args.host,
            store=args.store,
            trace=args.trace,
            grpc=args.grpc_port,
        )
    run_json = Path(args.out) / RUN_JSON
    builds = builds_since(ready.stat().st_mtime_ns) if ready.exists() else {}
    if builds:  # the clocks that place its compiles among its steps
        builds[CLOCK] = json.loads(ready.read_text())[CLOCK]
    run = {**json.loads(run_json.read_text()), "env": env, **builds}
    if changes:
        run[PTL_CHANGES] = changes
    write_whole(run_json, json.dumps(run))
    if args.trace:
        busy.reduce(args.out)
    write_engine_and_costs(args.out)


def refuse_trace(atom_args) -> None:
    """Refuse a trace run of ATOM's arguments `atom_args` that runs DP ranks:
    its busy time is reduced per TP rank of each pipeline stage."""
    if runfile._dp_width(atom_args) > 1:
        raise ValueError(
            "--trace reduces each TP rank's busy time per pipeline stage, and "
            "ATOM's arguments run DP ranks"
        )


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n\n")[0])
    add_gpu_flag(p)
    p.add_argument("--host", default=serve.HOST, help="the address the server binds")
    p.add_argument(
        "--grpc-port",
        nargs="?",
        const=serve.GRPC_PORT_ANY,
        type=int,
        metavar="P",
        help="also serve ATOM's gRPC service on --host, on port P or on one the "
        "driver draws; server.json names it as grpc_url",
    )
    p.add_argument(
        "--store", help="the artifact store whose JIT cache library the server uses"
    )
    p.add_argument(
        "--sweep",
        action="store_true",
        help="start the server with the pacing variables client.sh --sweep needs, "
        "its record written as its lines finish",
    )
    p.add_argument(
        "--out", required=True, help="an empty directory for the record and logs"
    )
    p.add_argument(
        "--trace",
        action="store_true",
        help="a trace run: profile the ranks and reduce its prefill busy time",
    )
    p.add_argument("--profile-ops", action="store_true", help="refused: ops half")
    p.add_argument("--profile-steps", metavar="A:B", help="refused: ops half")
    return p


def write_engine_and_costs(out) -> None:
    """Write each DP rank's cost lines, cut by the compiles its run.json times
    (`step_labels.cut_spans`), and run.json's ``engine`` entry into `out`, a
    stopped server's directory."""
    out = Path(out)
    records = sorted(
        (out / STEPS).glob("dp*[0-9].jsonl"), key=lambda p: int(p.stem[2:])
    )
    run = json.loads((out / RUN_JSON).read_text())
    for record, (_, table) in zip(records, label_run(records, spans=cut_spans(run))):
        write_table(record, table)
    engines = {}
    for record in records:
        engine = json.loads(record.with_suffix(".engine.json").read_text())
        engines[record.stem] = {k: engine[k] for k in TARGET}
    differ = [
        f"{k}: " + "; ".join(f"{json.dumps(e[k])} in {r}" for r, e in engines.items())
        for k in TARGET
        if k != "num_kvcache_blocks"
        and len({json.dumps(e[k]) for e in engines.values()}) > 1
    ]
    if differ:
        raise ValueError(
            "the DP ranks resolved different engines, so run.json states none:\n"
            + "\n".join(differ)
        )
    blocks = min(e["num_kvcache_blocks"] for e in engines.values())
    run["engine"] = {**engines[records[0].stem], "num_kvcache_blocks": blocks}
    write_whole(out / RUN_JSON, json.dumps(run))
