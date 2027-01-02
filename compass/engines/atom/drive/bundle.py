# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass run --export B`: the bundle of one `compass run` command, which
carries its calibration to a machine with no GPU; `compass run --bundle B`:
its check and replay there. `deploy.sh B export` and `deploy.sh D run --bundle
B`: a `scripts/compass/deploy.sh` deployment's (`deploy`).

    compass run <run flags> --store S --export B -- <ATOM args>

    compass run --bundle B (--out D | --check) [per-run flags] [what-if flags]
        -- --model DIR [ATOM args]

    deploy.sh B export <run flags> --prefill ... --decode ... --router -- ...

    deploy.sh D run --bundle B [per-run flags] [what-if flags]
        -- --model DIR [ATOM args] [(--prefill|--decode|--router) -- ARGS]...

`export` resolves the command as `--check` does (`lacking.lacking`), refusing
each lacking input with the command that makes it, as `--check` prints it, but
a step linear law's scheduled decode rungs with no vector, which a run refuses
step by step: it prints those as `--check` does and carries them. It needs no
GPU and starts no server. B, absent or empty, then holds:

- ``store/``, an artifact store holding a byte-for-byte copy of each entry the
  resolution reads (`artifacts.store.recording`), at its place: per engine
  config its step linear law or step grid bundle and its host laws, the memory
  readings, and the platform readings when a store held them;
- ``inputs/``, a copy of each file the command names outside the tree, each
  under a name unique in B: the files of ``--step-stub``, ``--lmcache``,
  ``--lmcache-offload`` and ``--mooncake-store``, a law file ``--step-linear``
  or ``--host-laws`` names, ``--device`` or ``--network`` given as a path, the
  acceptance files of ``--acceptance-record`` under ``<name>/steps/``, and the
  file of each variable of `FILED`;
- ``manifest.json``: ``made``, the export's time, host, tree commit, ATOM
  digest and stack (`identity._stack`); ``command``; ``run``, the run flags
  less ``--store``, ``--export`` and the per-run ones (`PER_RUN`), each
  path written ``{tree}/`` and its place in the tree, or as its copy's place in
  B; ``args``, ATOM's arguments, ``{model}`` for ``--model``'s value; ``env``,
  the exporting process's variables (`_process_env`) as ``process``;
  ``entries``, each copied entry's kind, token and document digest; ``inputs``,
  each copied file's name in ``inputs/`` and sha256; and ``configuration``
  (`configuration_digests`).

Refused by name, B left as it was: ``--op-graph``, whose entries a run reads by
step shape as it meets them; ``--coverage``, which names record directories;
``--check``; ``--bundle``, whose replay would run that bundle's command; a run
switch set (`run.RUN_SWITCHES`), whose value no artifact records; and a B that
holds anything. A prefill or decode instance refuses as its run would.

`replay` replays the manifest's command: ``run``, each path into B or this
tree, with ``--store B/store``, and ``args`` with DIR for ``{model}``, each
ATOM argument the user gives after ``--model DIR`` in place of the bundle's
(`_changed`). It takes the place of every other flag, each refused beside it
naming both values, but the user's own and the what-if flags (`USERS`). A
``deploy.sh`` bundle beside ``--out`` refuses, naming the command that replays
it. Before any server, refused by name, in order:

- the tree: this one's ATOM digest other than ``made.tree.atom``, naming both
  and the export's commit, before any entry is read;
- the seal: a listed entry missing, unread at its token, or at another
  document or member digest; a listed file missing or at another sha256; and
  any file in ``store/`` or ``inputs/`` the manifest does not list;
- the environment: each variable export records (`_recorded`) leaves this
  process and the manifest's are set, a file at its copy in B; then a run
  switch set refuses, as export refuses one;
- the resolution: what `lacking.lacking` finds on ``B/store``, as export
  refuses it, a decode rung with no vector printed and passing;
- the configuration: each key of the replayed run file's
  `configuration_digests`, which leave its what-if keys out, other than the
  manifest's, or in one of them only.

``--check`` stops there, exit 0; ``--check prefill`` or ``--check decode``
beside ``--bundle`` refuses.

A deployment's bundle (`deploy`) holds ``sides`` in place of ``args``, each
side's ``args`` and its ``instances``' own words; in ``env``, beside
``process``, each of `DEPLOYED` as set, the router log copied into
``inputs/``; and ``router``, ``{model}`` for ``--model-path``'s value. Each
`FILED` word of a side's variables goes first among each of its instances' own
too, as ``--env``; the file an instance's word names goes into ``inputs/``, the
word naming the copy. A side's ``NCCL_CONF_FILE`` refuses, since the replay sets
this variable itself. Its export and check resolve each instance as ``--check
prefill|decode`` resolves its side, under its own ``--env`` too (`_deployed`),
into `runfile.deployment`'s run file; its replay refuses ``--prefill``,
``--decode`` and ``--router`` beside ``--bundle``, and takes each after the
model, its ``--`` and the arguments it changes of that side's or the router's
(`_changes`).
"""

import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from compass.core.runfile import PER_RUN
from compass.cost import node
from compass.cost.artifacts import ArtifactRefusal, ArtifactStore, Kind
from compass.cost.artifacts.provenance import _run, _stamp
from compass.cost.artifacts.store import recording
from compass.cost.measure import CHOOSING, SIZING, rccl_env
from compass.cost.records import MARKERS
from compass.cost.spec import SpecRefusal
from compass.cost.spec.layers import _locate
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import lacking, runfile, serve
from compass.engines.atom.run.step_grid import (
    COLLECTIVES,
    RCCL,
    TABLES,
    account_home,
    keyed_env,
)

SCHEMA_VERSION = 1
MANIFEST, STORE, INPUTS = "manifest.json", "store", "inputs"
#: The tree this module is in, and how the manifest writes a path inside it.
TREE, IN_TREE = Path(__file__).resolve().parents[4], "{tree}/"
#: How the manifest writes the model directory.
MODEL = "{model}"
#: The exporting process's variables the manifest holds beside ATOM's registry
#: and those `keyed_env` reads: by prefix, and by name.
PREFIXES = ("ATOM_", "OFFLOAD_", "LMCACHE_", *COLLECTIVES)
NAMES = ("VLLM_PP_LAYER_PARTITION", "AITER_REUSE_IDENTICAL_COMM_GROUPS", *RCCL)
#: Those that name a file a key states by its content, by prefix.
FILED = (TABLES, "NCCL_TOPO_FILE", "NCCL_GRAPH_FILE")
#: Those it leaves out: this machine's address, and the image's own name for
#: its base, which nothing under atom/ reads.
UNCARRIED = ("ATOM_HOST_IP", "ATOM_BASE_IMAGE")
#: The run flags, by dest, that name a file; a law file or a token; and a
#: datasheet or network file, by path or by name.
FILES = (compass_run.STEP_STUB, "lmcache", "lmcache_offload", "mooncake_store")
LAWS, NAMED = (compass_run.STEP_LINEAR, "host_laws"), ("device", "network")
#: The flags export refuses, by dest: each flag and why.
REFUSED = {
    compass_run.OP_GRAPH: (
        "--op-graph",
        "a run reads the op graph's entries by step shape as it meets them",
    ),
    "coverage": ("--coverage", "it names record directories"),
    "check": ("--check", "a check writes nothing"),
    "bundle": ("--bundle", "its replay would run that bundle's command, not this one"),
}
#: The flags, by dest, the manifest's ``run`` leaves out.
LEFT_OUT = (*PER_RUN, "export", "out", "check", "help")
#: The command a `compass run` bundle holds, and a deployment's.
COMMAND, DEPLOY = "compass run", "deploy.sh"
#: The script that replays a deployment's bundle.
SCRIPT = TREE / "scripts/compass/deploy.sh"
#: The run flags, by dest, that set the what-if keys (`run.WHAT_IF`): each is
#: named as its key, a ``.`` read as ``_``.
WHAT_IFS = tuple(key.replace(".", "_") for key in compass_run.WHAT_IF)
#: The flags, by dest, a replay takes beside ``--bundle``: the per-run ones but
#: ``--store``, which is the bundle's, the what-if flags, which move no key of
#: its configuration, and, on `compass run`, the user's own.
DEPLOY_USERS = ("bundle", *(k for k in PER_RUN if k != "store"), *WHAT_IFS)
USERS = ("out", "check", *DEPLOY_USERS)
#: A word that starts an argument, as ``-tp`` or ``--max-num-seqs`` do, and
#: no negative number does.
FLAG = re.compile(r"--?[A-Za-z]")
#: A deployment's variables its manifest's ``env`` holds beside ``process``,
#: as set, each side's KV setting among them, which `deploy.sh` reads from its
#: own environment alone; the last names the router log, which it carries in
#: ``inputs/``.
DEPLOYED = (
    "PREFILL_ENV",
    "DECODE_ENV",
    "PREFILL_KV_EXTRA",
    "DECODE_KV_EXTRA",
    "SEED",
    "COMPASS_SIM_ROUTER_LOG",
)
#: Why a replay's ``machine`` moves where its entries all resolve.
MOVED = (
    "; machine moves with a datasheet, network file or committed platform "
    "readings copy this tree holds apart from the export's"
)


def export(parser, args, atom_args) -> None:
    """Write the bundle of the `compass run` command `args`, parsed by `parser`,
    and ATOM's arguments `atom_args` into ``args.export``."""
    b = Path(args.export)
    _refuse(args, b, f"--export {b}")
    with recording() as read:
        run = _resolved(args, atom_args, f"--export {b}")
    ranks = run["data_parallel_size"]

    def held(inputs) -> dict:
        return {
            "command": COMMAND,
            "run": _run_flags(parser, args, lambda d, v: _placed(d, v, inputs, ranks)),
            "args": _model_free(atom_args),
            "env": {"process": _process_env(inputs)},
        }

    _written(b, read, run, held)


def export_deployment(b: Path, flags, sides: dict, router) -> None:
    """Write into `b` the bundle of the `deploy.sh run` deployment of the run
    flags `flags`, ``--kv-over-network`` among them when given; its `sides`,
    ``prefill`` and ``decode``, each its ATOM arguments and its instances' own
    words; and its router's arguments `router`."""
    from compass.engines.atom.drive import run as drive_run

    refuser = f"deploy.sh {b} export"
    parser = _deploy_parser()
    args = parser.parse_args(flags)
    _refuse(args, b, refuser)
    words = {s: os.environ.get(n, "").split() for s, n in drive_run.SIDE_WORDS.items()}
    owned = (own for _, owns in sides.values() for own in owns)
    given = itertools.chain(*words.values(), *owned)
    if named := [w for w in given if w.startswith("NCCL_CONF_FILE=")]:
        raise ValueError(
            f"{refuser} refuses {' '.join(named)}: a bundle carries the settings of "
            "the deployment's own RCCL file, not of a side's; give each one the "
            "file sets in PREFILL_ENV, DECODE_ENV or an instance's --env, and drop "
            "the word where it names no file"
        )
    with recording() as read:
        run = _deployed(args, sides, router, refuser)
    ranks = run[compass_run.DP_WIDTHS["D"]]

    def held(inputs) -> dict:
        env = {k: os.environ[k] for k in DEPLOYED if os.environ.get(k)}
        if log := env.get(DEPLOYED[-1]):
            env[DEPLOYED[-1]] = inputs.place(log)
        # To go before each instance's own words, which win: a side's variables are
        # split on whitespace, which the path of a copy may hold.
        filed = {
            side: [w for word in of if word.startswith(FILED) for w in ("--env", word)]
            for side, of in words.items()
        }
        return {
            "command": DEPLOY,
            "run": _run_flags(parser, args, lambda d, v: _placed(d, v, inputs, ranks)),
            "sides": {
                side: {
                    "args": _model_free(atom_args),
                    "instances": [
                        _filed([*filed[side], *own], inputs.place_value) for own in owns
                    ],
                }
                for side, (atom_args, owns) in sides.items()
            },
            "env": {"process": _process_env(inputs), **env},
            "router": _model_free(router, "--model-path"),
        }

    _written(b, read, run, held)


def _written(b: Path, read, run: dict, held) -> None:
    """Write into `b`, through a staging directory beside it, the bundle of
    the run file `run`, whose resolution read the entries `read`: a copy of
    each in ``store/``, and the manifest, `held(inputs)` with each entry,
    each file `held` placed in `inputs` and the configuration."""
    b.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=b.parent, prefix=f".{b.name}."))
    try:
        inputs = _Inputs(staging / INPUTS)
        body = held(inputs)
        entries = {entry.key: entry for entry in read}
        for key, entry in entries.items():
            at = ArtifactStore(staging / STORE).directory_for(key)
            shutil.copytree(entry.directory, at)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "made": _made(),
            **body,
            "entries": [
                {"kind": k.kind.value, "token": k.token(), "digest": e.digest}
                for k, e in entries.items()
            ],
            "inputs": inputs.digests,
            "configuration": configuration_digests(run),
        }
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
        if b.exists():
            b.rmdir()
        os.rename(staging, b)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def configuration_digests(run: dict) -> dict:
    """Each top-level key of the run file `run`'s `run.configuration`, its
    what-if keys left out (`run.less_what_if`), to ``sha256:`` and the first 16
    hex digits of the digest of its value's JSON, keys sorted and with no
    whitespace."""
    held = compass_run.configuration(compass_run.less_what_if(run))
    return {
        key: "sha256:"
        + hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]
        for key, value in held.items()
    }


def replay(parser_of, words, atom_args) -> tuple | None:
    """The `compass run` command the bundle ``--bundle B`` among the run flags
    `words` holds, once B passes the check, as ``(args, atom_args, run)``: its
    flags with the user's `words` beside them, parsed by a parser
    `parser_of` makes; its ATOM arguments with the model the user's
    `atom_args` name; and its run file. None under ``--check``, which stops
    after the check, a `deploy.sh` bundle's (`_deployment`) included."""
    given = _given(parser_of(), words)
    b = Path(given["bundle"]).resolve()
    manifest = json.loads((b / MANIFEST).read_text())
    if given.get("check", True) is not True:
        raise ValueError(
            f"--check {given['check']} beside --bundle {b}: a bundle is checked "
            "by --check alone, each side of a deployment's included"
        )
    if manifest["command"] != COMMAND:
        if "out" in given or "check" not in given:
            raise ValueError(
                f"--bundle {b} holds a {manifest['command']} deployment, which "
                f"deploy.sh replays: deploy.sh {given.get('out', 'D')} run --bundle {b}"
            )
        _deployment(b, manifest, [w for w in words if w != "--check"], atom_args)
        return None
    run_words = [_at(word, b) for word in manifest["run"]]
    run_words += ["--store", str(b / STORE)]
    _beside(parser_of, b, words, run_words, USERS)
    model, change = _model(b, atom_args)
    atom_args = _changed(_modelled(manifest["args"], model), change)
    parser = parser_of()
    args = parser.parse_args([*run_words, *words])
    if not (args.out or args.check):
        parser.error("the following arguments are required: --out, or --check")
    _held(b, manifest)
    _environment(b, manifest)
    run = _resolved(args, atom_args, f"--bundle {b}")
    _compared(b, run, manifest)
    return None if args.check else (args, atom_args, run)


def deploy(argv) -> None:
    """`deploy.sh`'s bundle commands, from the words the script hands them:
    ``export B KV`` and its words, counted, as `_handed` takes them, KV 1 for
    ``--kv-over-network``; or ``replay D`` and the words after its ``run``,
    which, once the bundle passes its check (`_deployment`), runs ``deploy.sh
    D run`` with the words and variables it replays, in place of this process.
    A refusal exits 1, naming it."""
    command, out, *words = argv
    try:
        if command == "export":
            over, *words = words
            flags, sides, router = _handed(words)
            flags += ["--kv-over-network"] * int(over)
            return export_deployment(Path(out), flags, sides, router)
        cut = words.index("--") if "--" in words else len(words)
        flags, atom_args = words[:cut], words[cut + 1 :]
        if marked := [w for w in flags if w in MARKERS]:
            raise ValueError(
                f"run --bundle replays its bundle's instances and router, and "
                f"{' '.join(marked)} stands beside it; a side's or the router's "
                "change follows -- --model DIR"
            )
        b = Path(_given(_deploy_parser(), flags)["bundle"]).resolve()
        manifest = json.loads((b / MANIFEST).read_text())
        if manifest["command"] != DEPLOY:
            raise ValueError(
                f"--bundle {b} holds a {manifest['command']} command, which "
                f"compass run replays: compass run --bundle {b} --out D -- --model DIR"
            )
        replayed = _deployment(b, manifest, flags, atom_args)
    except (ValueError, OSError, ArtifactRefusal, SpecRefusal) as refused:
        sys.exit(f"deploy: {refused}")
    sys.stdout.flush()
    os.execvp("bash", ["bash", str(SCRIPT), out, "run", *replayed])


def _handed(words) -> tuple:
    """The run flags, sides and router's arguments of the words `deploy.sh`
    hands `deploy`: its run flags, the prefill side's ATOM arguments, the
    decode side's and the router's, each counted; then each instance's side and
    its own words, counted."""
    words = list(words)

    def counted() -> list[str]:
        n = int(words.pop(0))
        taken = words[:n]
        del words[:n]
        return taken

    flags, prefill, decode, router = counted(), counted(), counted(), counted()
    sides = {"prefill": (prefill, []), "decode": (decode, [])}
    while words:
        sides[words.pop(0)][1].append(counted())
    return flags, sides, router


def _deployment(b: Path, manifest: dict, words, atom_args) -> list[str]:
    """The `deploy.sh run` words that replay the deployment the bundle `b`'s
    `manifest` holds, once `b` passes the check, its variables set in this
    process: its run flags, the per-run and what-if ones among `words` beside
    them and its store `b`'s; each instance; and the router; the model the
    user's `atom_args` name in each ``{model}``, and the arguments they change
    (`_changes`) in place of the bundle's."""
    run_words = [_at(word, b) for word in manifest["run"]]
    run_words += ["--store", str(b / STORE)]
    _beside(_deploy_parser, b, words, run_words, DEPLOY_USERS)
    head, changes = _changes(atom_args)
    model, both = _model(b, head)
    sides = {
        side: (
            _changed(_modelled(held["args"], model), [*both, *changes.get(side, [])]),
            [_filed(own, lambda v: _at(v, b)) for own in held["instances"]],
        )
        for side, held in manifest["sides"].items()
    }
    router = _changed(_modelled(manifest["router"], model), changes.get("router", []))
    users = _less_bundle(words)
    args = _deploy_parser().parse_args([*run_words, *users])
    _held(b, manifest)
    _environment(b, manifest)
    _compared(b, _deployed(args, sides, router, f"--bundle {b}"), manifest)
    replayed = [*run_words, *users]
    for side, (side_args, owns) in sides.items():
        for own in owns:
            replayed += [f"--{side}", *own, "--", *side_args]
    return [*replayed, "--router", "--", *router]


def _deployed(args, sides: dict, router, refuser: str) -> dict:
    """`runfile.deployment`'s run file of the deployment of the run flags
    `args`, each side's ATOM arguments and instances' own words in `sides`,
    and the router's arguments `router`, each instance resolved as ``--check
    prefill`` or ``--check decode`` resolves its side, under its own ``--env``
    too, those alike once, and printed as ``--check`` prints it; refused as
    `refuser` where one lacks what `_lacking` refuses. Chunked where the
    prefill side's KV setting turns the chunked transfer on (`_chunked`), its
    ids inline unless ``--ids-by-ref`` asks, and answering early where its
    prefill does (`runfile.answers_early`), as `deploy.sh`'s run file is, so
    a replay whose variables lose either setting compares unlike its export."""
    from compass.engines.atom.drive import run as drive_run

    checked = argparse.Namespace(**vars(args), out=None, coverage=None)
    instances = {}
    for side, (atom_args, owns) in sides.items():
        serve._refuse(atom_args)
        named = [side if len(owns) == 1 else f"{side}{k}" for k in range(len(owns))]
        envs = [drive_run.side_vars(side, os.environ) | _own_env(o) for o in owns]
        alike = {}
        for name, env in zip(named, envs):
            alike.setdefault(tuple(sorted(env.items())), []).append(name)
        connectors = (drive_run.SIMULATED, drive_run.REAL)
        each = [drive_run.side_args(side, atom_args, c) for c in connectors]
        for env, names in alike.items():
            with patch.dict(os.environ, env):
                found = _lacking(
                    refuser, " and ".join(names), checked, *each, dict(env)
                )
            print(f"{', '.join(names)}:\n{found}")
        instances[side] = [
            (name, lambda env=env: {**os.environ, **env})
            for name, env in zip(named, envs)
        ]
    over = "inter_node" if args.kv_over_network else "intra_node"
    prefill, decode = sides["prefill"][0], sides["decode"][0]
    run = runfile.deployment(args, prefill, decode, over, instances, router)
    if _chunked(os.environ):
        run[compass_run.KV_CHUNKED] = True
        if args.ids_by_ref is None:
            run[compass_run.IDS_BY_REF] = False
    if runfile.answers_early(instances, _chunked(os.environ)):
        run[compass_run.KV_EARLY_HANDOFF] = True
    return run


def _chunked(env) -> bool:
    """Whether the prefill side's KV setting in `env`, PREFILL_KV_EXTRA, turns
    Mooncake's chunked transfer on, as `deploy.sh` reads it for ``kv_chunked``."""
    extra = env.get("PREFILL_KV_EXTRA")
    return bool(extra) and json.loads(extra).get("enable_chunked_transfer") is True


def _own_env(words) -> dict:
    """The variables an instance's own `words` set, each by ``--env NAME=VALUE``."""
    return dict(v.split("=", 1) for w, v in itertools.pairwise(words) if w == "--env")


def _deploy_parser() -> argparse.ArgumentParser:
    """`deploy.sh run`'s parser of its run flags (`runfile.deployment_parser`),
    with ``--kv-over-network``, which the script takes itself, and
    ``--bundle``."""
    parser = runfile.deployment_parser()
    parser.add_argument("--kv-over-network", action="store_true")
    parser.add_argument("--bundle", metavar="B")
    return parser


def _less_bundle(words) -> list[str]:
    """The run flags `words` less their ``--bundle B``."""
    kept, given = [], iter(words)
    for word in given:
        if word == "--bundle":
            next(given, None)
        elif not word.startswith("--bundle="):
            kept.append(word)
    return kept


def _beside(parser_of, b: Path, words, run_words, users) -> None:
    """Refuse each flag of the run flags `words` but `users`, by dest, beside
    ``--bundle b``, which replays `run_words`, naming its value here and the
    bundle's, as parsers `parser_of` makes take them."""
    given, bundled = _given(parser_of(), words), _given(parser_of(), run_words)
    parser = parser_of()
    if beside := sorted(given.keys() - set(users)):
        named = (
            f"{_said(parser, d, given[d])} here, "
            + (_said(parser, d, bundled[d]) if d in bundled else "none")
            + " in the bundle"
            for d in beside
        )
        raise ValueError(f"--bundle {b} replays its flags: " + "; ".join(named))


def _held(b: Path, manifest: dict) -> None:
    """Refuse the bundle `b` on a tree at another ATOM digest than its
    `manifest`'s, before any entry is read; then what in it is not as
    `manifest` lists it (`_unsealed`)."""
    made = manifest["made"]["tree"]
    if (digest := compass_run.atom_digest()) != made["atom"]:
        raise ValueError(
            f"--bundle {b} was exported at ATOM digest {made['atom']}, commit "
            f"{made['commit']}, and this tree is at {digest}: replay it on a tree "
            "at that commit, or at that digest"
        )
    if faults := _unsealed(b, manifest):
        raise ValueError(
            f"--bundle {b} is not as its export wrote it:\n  " + "\n  ".join(faults)
        )


def _environment(b: Path, manifest: dict) -> None:
    """This process's variables as the bundle `b`'s replay takes them: each one
    export records (`_recorded`) leaves, each of `DEPLOYED` too on a
    deployment's, and `manifest`'s are set, a file or router log at its place
    in `b` or this tree; then a run switch set refuses."""
    deployed = DEPLOYED if manifest["command"] == DEPLOY else ()
    for name in [*_recorded(), *deployed]:
        os.environ.pop(name, None)
    held = manifest["env"]["process"] | {
        k: v for k, v in manifest["env"].items() if k != "process"
    }
    places = (*FILED, DEPLOYED[-1])
    os.environ.update(
        {k: _at(v, b) if k.startswith(places) else v for k, v in held.items()}
    )
    # A directory on every machine, since `lacking` prints it in a command: RCCL then
    # reads no user's file, and so not this account's.
    os.environ["NCCL_CONF_FILE"] = "/"
    _refuse_switches(f"--bundle {b}")


def _compared(b: Path, run: dict, manifest: dict) -> None:
    """Refuse the replay's run file `run` where its configuration differs, key
    by key, from the bundle `b`'s `manifest`'s, naming each key."""
    here, there = configuration_digests(run), manifest["configuration"]
    keys = sorted(here.keys() | there.keys())
    differ = [k for k in keys if here.get(k) != there.get(k)]
    if differ:
        raise ValueError(
            f"--bundle {b}: the replay's configuration differs from its "
            f"export's at {', '.join(differ)}" + (MOVED if "machine" in differ else "")
        )


def _given(parser, words) -> dict:
    """Each flag of `parser` the run flags `words` give, by dest, to its value."""
    for action in parser._actions:
        action.default, action.required = argparse.SUPPRESS, False
    for group in parser._mutually_exclusive_groups:
        group.required = False
    return vars(parser.parse_args(words))


def _said(parser, dest: str, value) -> str:
    """The words that give `parser`'s flag `dest` `value`."""
    flag = next(a.option_strings[0] for a in parser._actions if a.dest == dest)
    values = value if isinstance(value, list) else [value]
    return " ".join(flag if v is True else f"{flag} {v}" for v in values)


def _at(word: str, b: Path) -> str:
    """The manifest's `word` as the replay of the bundle `b` takes it: a path in
    the tree at its place in this one, a copy at its place in `b`."""
    if word.startswith(IN_TREE):
        return str(TREE / word.removeprefix(IN_TREE))
    return str(b / word) if word.startswith(f"{INPUTS}/") else word


def _filed(words, place) -> list[str]:
    """`words`, each NAME=VALUE among them whose NAME is of `FILED` with
    `place(VALUE)` for its VALUE."""
    return [
        f"{name}={place(value)}" if name.startswith(FILED) else word
        for word in words
        for name, _, value in [word.partition("=")]
    ]


def _model(b: Path, atom_args) -> tuple[str, list[str]]:
    """The model directory the user's `atom_args` name beside the bundle `b`,
    and the rest of them, the ATOM arguments they change."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--model")
    given, rest = parser.parse_known_args(atom_args)
    if not given.model:
        raise ValueError(
            f"-- {' '.join(atom_args)} beside --bundle {b} names no model: give "
            "-- --model DIR, then any ATOM arguments it changes"
        )
    return given.model, rest


def _changes(words) -> tuple[list[str], dict]:
    """A deployment replay's `words` after its ``--``: those before any of
    `MARKERS`, the model and both sides' changes; and each marker's, after
    its own ``--``, by ``prefill``, ``decode`` or ``router``. A marker given
    twice, or with an instance's own words before its ``--``, refuses."""
    head, parts, part = [], {}, None
    given = iter(words)
    for word in given:
        if word in MARKERS:
            part = word.removeprefix("--")
            if part in parts or next(given, None) != "--":
                raise ValueError(
                    f"{word} beside --bundle takes -- and the arguments it "
                    "changes, once: the bundle's instances are its own"
                )
            parts[part] = []
        else:
            (parts[part] if part else head).append(word)
    return head, parts


def _changed(words, change) -> list[str]:
    """A bundle's arguments `words` with the user's `change`: each argument
    `change` gives left out of `words` with its values, the words up to the
    next argument, and `change` after them, so each is given once, as the
    router's parser requires."""
    named = {w.split("=", 1)[0] for w in change if FLAG.match(w)}
    kept, dropped = [], False
    for word in words:
        if FLAG.match(word):
            dropped = word.split("=", 1)[0] in named
        if not dropped:
            kept.append(word)
    return [*kept, *change]


def _modelled(words, model: str) -> list[str]:
    """A bundle's `words` with `model` for its `MODEL`, as a value alone or a
    flag's after ``=``."""
    return [
        w.replace(MODEL, model) if w == MODEL or w.endswith(f"={MODEL}") else w
        for w in words
    ]


def _unsealed(b: Path, manifest: dict) -> list[str]:
    """What in the bundle `b` is not as its `manifest` lists it: an entry not
    read at its token or at another document or member digest, a file missing
    or at another sha256, and a file in ``store/`` or ``inputs/`` unlisted."""
    store, faults, kept = ArtifactStore(b / STORE), [], set()
    for listed in manifest["entries"]:
        named = f"{STORE}: the {listed['kind']} entry {listed['token']}"
        try:
            key = store.key_from_token(Kind(listed["kind"]), listed["token"])
            kept.update(store.directory_for(key).iterdir())
            entry = store.read(key)
        except ArtifactRefusal as refused:
            faults.append(f"{named}: {refused}")
            continue
        members = [
            name
            for name, digest in entry.members.items()
            if _sha256((entry.directory / name).read_bytes()) != digest
        ]
        if entry.digest != listed["digest"] or members:
            faults.append(
                f"{named} changed: its document digests {entry.digest}, listed "
                f"{listed['digest']}" + "".join(f"; its {m} changed" for m in members)
            )
    for name, digest in manifest["inputs"].items():
        path = b / INPUTS / name
        kept.add(path)
        if not path.is_file():
            faults.append(f"{INPUTS}/{name}: missing")
        elif _sha256(path.read_bytes()) != digest:
            faults.append(f"{INPUTS}/{name} changed: listed {digest}")
    for root in (b / STORE, b / INPUTS):
        faults += [
            f"{path.relative_to(b)}: unlisted"
            for path in sorted(root.rglob("*"))
            if path.is_file() and path not in kept
        ]
    return faults


def _resolved(args, atom_args, refuser: str) -> dict:
    """The run file of `args` and ATOM's arguments `atom_args`, its acceptance
    record as `compass run` names it, once `_lacking` finds what the run
    lacks passes, printed as ``--check`` prints it."""
    lacks = _lacking(refuser, "the run", args, atom_args)
    run = runfile.build(args, atom_args)
    if record := args.acceptance_record:
        run[compass_run.ACCEPTANCE_RECORD] = str(Path(record).resolve())
    print(lacks)
    return run


def _lacking(refuser: str, what: str, *given) -> str:
    """What `lacking.lacking(*given)` finds `what` lacks, printed as ``--check``
    prints it, when that is nothing but a decode rung with no vector; else
    refused as `refuser`, naming what lacks."""
    lacks, apart = lacking.lacking(*given)
    if [lack for lack in lacks if lack[1] != lacking.COVERAGE]:
        refused = f"{refuser} refuses what {what} lacks:\n"
        raise ValueError(refused + lacking.printed(lacks, []))
    return lacking.printed(lacks, apart)


def _refuse_switches(refuser: str) -> None:
    """Refuse, as `refuser`, a run switch this process sets."""
    if switches := [k for k in compass_run.RUN_SWITCHES if os.environ.get(k)]:
        raise ValueError(
            f"{refuser} refuses the run switch {', '.join(switches)} set: no "
            "artifact records its value, so no bundle carries it"
        )


def _refuse(args, b: Path, refuser: str) -> None:
    """Refuse, as `refuser`, what no bundle carries, naming it, before anything
    is read."""
    for dest, (flag, why) in REFUSED.items():
        if getattr(args, dest, None):
            raise ValueError(f"{refuser} refuses {flag}: {why}")
    _refuse_switches(refuser)
    if b.exists() and not (b.is_dir() and not any(b.iterdir())):
        raise ValueError(f"{refuser}: it holds something; name an absent or empty B")


def _run_flags(parser, args, placed) -> list[str]:
    """The run flags `args` gives, as `parser` takes them, but `LEFT_OUT` and
    those at their default, each value as `placed(dest, value)` writes it."""
    words = []
    for action in parser._actions:
        value = getattr(args, action.dest, None)
        if action.dest in LEFT_OUT or value in (None, False, action.default):
            continue
        flag = action.option_strings[0]
        if value is True:
            words.append(flag)
            continue
        for each in value if isinstance(value, list) else [value]:
            words += [flag, placed(action.dest, each)]
    return words


def _placed(dest: str, value: str, inputs: "_Inputs", ranks: int) -> str:
    """The run flag `dest`'s `value` as the manifest writes it: a path it names
    as `_Inputs.place` writes it, the acceptance record's the files a run over
    DP ranks ``0..ranks-1`` reads in it; a token, SKU or other value as it is."""
    if dest == compass_run.ACCEPTANCE_RECORD:
        record = Path(value).resolve()
        return inputs.place(record, compass_run.acceptance_files(record, ranks))
    if dest in NAMED and _locate(Path(), value) != Path(value):
        return value  # a datasheet or network file named by its name: the tree's
    if dest in FILES or dest in NAMED or (dest in LAWS and Path(value).is_file()):
        return inputs.place(value)
    return value


class _Inputs:
    """The files a bundle carries in its `INPUTS` directory `root`, each under a
    name unique there, by name its sha256 in `digests`."""

    def __init__(self, root: Path) -> None:
        self.root, self.names, self.digests = root, {}, {}

    def place(self, path, files=None) -> str:
        """`path` as the manifest writes it: inside the tree, `IN_TREE` and its
        place there; else ``inputs/<name>``, the file `path` copied there once,
        or, for a directory, each of `files` in it at its own place under it."""
        source = Path(path).resolve()
        if source.is_relative_to(TREE):
            return IN_TREE + str(source.relative_to(TREE))
        if source not in self.names:
            name, k = source.name, 0
            while name in self.names.values():
                k += 1
                name = f"{source.stem}-{k}{source.suffix}"
            self.names[source] = name
            for file in files or [source]:
                kept = Path(name, Path(file).relative_to(source) if files else "")
                body = Path(file).read_bytes()
                (self.root / kept).parent.mkdir(parents=True, exist_ok=True)
                (self.root / kept).write_bytes(body)
                self.digests[str(kept)] = _sha256(body)
        return f"{INPUTS}/{self.names[source]}"

    def place_value(self, value: str) -> str:
        """A `FILED` variable's `value` as the manifest writes it: a file it names
        as `place` does, any other as it is."""
        return self.place(value) if Path(value).is_file() else value


def _sha256(body: bytes) -> str:
    return "sha256:" + hashlib.sha256(body).hexdigest()


def _recorded() -> dict:
    """Each variable of this process ATOM's registry names, `keyed_env` reads,
    `PREFIXES` or `NAMES` take, less `UNCARRIED`, and each of them in `SIZING` or
    `CHOOSING` that RCCL's configuration files alone set: those export records."""
    from atom.utils.envs import environment_variables

    named = {*environment_variables, *keyed_env(), *NAMES}
    env = rccl_env(account_home())
    filed = {k: env[k] for k in (*SIZING, *CHOOSING) if k in env}
    return {
        k: v
        for k, v in sorted((filed | os.environ).items())
        if (k in named or k.startswith(PREFIXES)) and k not in UNCARRIED
    }


def _process_env(inputs: _Inputs) -> dict:
    """The variables export records (`_recorded`), a `FILED` variable naming a
    file as `inputs` places its copy."""
    return {
        k: inputs.place_value(v) if k.startswith(FILED) else v
        for k, v in _recorded().items()
    }


def _model_free(atom_args, flag: str = "--model") -> list[str]:
    """The arguments `atom_args`, `MODEL` in place of `flag`'s value."""
    words, given = [], iter(atom_args)
    for word in given:
        if word == flag:
            words += [word, MODEL]
            next(given, None)
        else:
            words.append(f"{flag}={MODEL}" if word.startswith(f"{flag}=") else word)
    return words


def _made() -> dict:
    """When and where this export ran: the UTC time, the host, the tree's
    commit, its snapshot's where git names none, its ATOM digest, and the stack
    this process runs."""
    code, commit, _ = _run(["git", "-C", str(TREE), "rev-parse", "HEAD"])
    return {
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(),
        "tree": {
            "commit": commit if not code and commit else _stamp(str(TREE)),
            "atom": compass_run.atom_digest(),
        },
        "stack": node._stack(),
    }
