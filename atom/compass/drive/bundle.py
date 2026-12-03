# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass run --export B`: the bundle of one `compass run` command, which
carries its calibration to a machine with no GPU; `compass run --bundle B`:
its check and replay there.

    compass run <run flags> --store S --export B -- <ATOM args>

    compass run --bundle B (--out D | --check) [per-run flags] -- --model DIR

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
  table of each ``AITER_CONFIG_*`` variable;
- ``manifest.json``: ``made``, the export's time, host, tree commit, ATOM
  digest and stack (`identity._stack`); ``command``; ``run``, the run flags
  less ``--store``, ``--export`` and the per-run ones (`run.PER_RUN`), each
  path written ``{tree}/`` and its place in the tree, or as its copy's place in
  B; ``args``, ATOM's arguments, ``{model}`` for ``--model``'s value; ``env``,
  the exporting process's variables (`_process_env`) as ``process``;
  ``entries``, each copied entry's kind, token and document digest; ``inputs``,
  each copied file's name in ``inputs/`` and sha256; and ``configuration``
  (`configuration_digests`).

Refused by name, B left as it was: ``--op-graph``, whose entries a run reads by
step shape as it meets them; ``--coverage``, which names record directories;
``--check``; a run switch set (`run.RUN_SWITCHES`), whose value no artifact
records; and a B that holds anything. A prefill or decode instance refuses as
its run would.

`replay` replays the manifest's command: ``run``, each path into B or this
tree, with ``--store B/store``, and ``args`` with DIR for ``{model}``. It
takes the place of every other flag and ATOM argument, each refused beside it
naming both values, but the user's own (`USERS`). A ``deploy.sh`` bundle
refuses, naming the command that replays it. Before any server, refused by
name, in order:

- the tree: this one's ATOM digest other than ``made.tree.atom``, naming both
  and the export's commit, before any entry is read;
- the seal: a listed entry missing, unread at its token, or at another
  document or member digest; a listed file missing or at another sha256; and
  any file in ``store/`` or ``inputs/`` the manifest does not list;
- the environment: each variable export records (`_recorded`) leaves this
  process and the manifest's are set, a table at its copy in B; then a run
  switch set refuses, as export refuses one;
- the resolution: what `lacking.lacking` finds on ``B/store``, as export
  refuses it, a decode rung with no vector printed and passing;
- the configuration: each key of the replayed run file's
  `configuration_digests` other than the manifest's, or in one of them only.

``--check`` stops there, exit 0.
"""

import argparse
import hashlib
import json
import os
import shutil
import socket
import tempfile
import time
from pathlib import Path

from atom.compass import run as compass_run
from atom.compass.artifacts import ArtifactRefusal, ArtifactStore, Kind
from atom.compass.artifacts.provenance import _run, _stamp
from atom.compass.artifacts.store import recording
from atom.compass.drive import identity, lacking, runfile
from atom.compass.run.step_grid import TABLES, keyed_env
from atom.compass.spec.layers import _locate

SCHEMA_VERSION = 1
MANIFEST, STORE, INPUTS = "manifest.json", "store", "inputs"
#: The tree this module is in, and how the manifest writes a path inside it.
TREE, IN_TREE = Path(__file__).resolve().parents[3], "{tree}/"
#: How the manifest writes the model directory.
MODEL = "{model}"
#: The exporting process's variables the manifest holds beside ATOM's registry
#: and those `keyed_env` reads: by prefix, and by name.
PREFIXES, NAMES = ("ATOM_", "OFFLOAD_", "LMCACHE_"), ("VLLM_PP_LAYER_PARTITION",)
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
}
#: The flags, by dest, the manifest's ``run`` leaves out.
LEFT_OUT = (*compass_run.PER_RUN, "export", "out", "check", "help")
#: The command a `compass run` bundle holds; another's replays elsewhere.
COMMAND = "compass run"
#: The flags, by dest, a replay takes beside ``--bundle``: the user's own and
#: the per-run ones but ``--store``, which is the bundle's.
USERS = ("bundle", "out", "check", *(k for k in compass_run.PER_RUN if k != "store"))
#: Why a replay's ``machine`` moves where its entries all resolve.
MOVED = (
    "; machine moves with a datasheet, network file or committed platform "
    "readings copy this tree holds apart from the export's"
)


def export(parser, args, atom_args) -> None:
    """Write the bundle of the `compass run` command `args`, parsed by `parser`,
    and ATOM's arguments `atom_args` into ``args.export``."""
    b = Path(args.export)
    _refuse(args, b)
    with recording() as read:
        run = _resolved(args, atom_args, f"--export {b}")
    b.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=b.parent, prefix=f".{b.name}."))
    try:
        inputs = _Inputs(staging / INPUTS)
        ranks = run["data_parallel_size"]
        flags = _run_flags(parser, args, lambda d, v: _placed(d, v, inputs, ranks))
        env = _process_env(inputs)
        entries = {entry.key: entry for entry in read}
        for key, entry in entries.items():
            at = ArtifactStore(staging / STORE).directory_for(key)
            shutil.copytree(entry.directory, at)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "made": _made(),
            "command": "compass run",
            "run": flags,
            "args": _model_free(atom_args),
            "env": {"process": env},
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
    """Each top-level key of the run file `run`'s `run.configuration`, to
    ``sha256:`` and the first 16 hex digits of the digest of its value's JSON,
    keys sorted and with no whitespace."""
    return {
        key: "sha256:"
        + hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]
        for key, value in compass_run.configuration(run).items()
    }


def replay(parser_of, words, atom_args) -> tuple:
    """The `compass run` command the bundle ``--bundle B`` among the run flags
    `words` holds, once B passes the check, as ``(args, atom_args, run)``: its
    flags with the user's `words` beside them, parsed by a parser
    `parser_of` makes; its ATOM arguments with the model the user's
    `atom_args` name; and its run file."""
    given = _given(parser_of(), words)
    b = Path(given["bundle"]).resolve()
    manifest = json.loads((b / MANIFEST).read_text())
    if manifest["command"] != COMMAND:
        raise ValueError(
            f"--bundle {b} holds a {manifest['command']} deployment, which "
            f"deploy.sh replays: deploy.sh {given.get('out', 'D')} run --bundle {b}"
        )
    run_words = [_at(word, b) for word in manifest["run"]]
    run_words += ["--store", str(b / STORE)]
    parser, bundled = parser_of(), _given(parser_of(), run_words)
    if beside := sorted(given.keys() - set(USERS)):
        named = (
            f"{_said(parser, d, given[d])} here, "
            + (_said(parser, d, bundled[d]) if d in bundled else "none")
            + " in the bundle"
            for d in beside
        )
        raise ValueError(f"--bundle {b} replays its flags: " + "; ".join(named))
    atom_args = _atom_args(b, manifest["args"], atom_args)
    args = parser.parse_args([*run_words, *words])
    if not (args.out or args.check):
        parser.error("the following arguments are required: --out, or --check")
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
    for name in _recorded():
        del os.environ[name]
    process = manifest["env"]["process"].items()
    os.environ.update({k: _at(v, b) if k.startswith(TABLES) else v for k, v in process})
    _refuse_switches(f"--bundle {b}")
    run = _resolved(args, atom_args, f"--bundle {b}")
    here, there = configuration_digests(run), manifest["configuration"]
    keys = sorted(here.keys() | there.keys())
    differ = [k for k in keys if here.get(k) != there.get(k)]
    if differ:
        raise ValueError(
            f"--bundle {b}: the replay's configuration differs from its "
            f"export's at {', '.join(differ)}" + (MOVED if "machine" in differ else "")
        )
    return args, atom_args, run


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


def _atom_args(b: Path, bundled, atom_args) -> list[str]:
    """The bundle `b`'s ATOM arguments `bundled`, with the model ``--model``
    names in the user's `atom_args`, which name nothing else."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--model")
    given, rest = parser.parse_known_args(atom_args)
    if rest or not given.model:
        raise ValueError(
            f"-- {' '.join(atom_args)} beside --bundle {b}, which replays ATOM's "
            f"arguments {' '.join(bundled)}: give -- --model DIR alone"
        )
    model = (MODEL, f"--model={MODEL}")
    return [w.replace(MODEL, given.model) if w in model else w for w in bundled]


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
    record as `compass run` names it, once `lacking.lacking` finds nothing
    lacking but a decode rung with no vector, printed as ``--check`` prints
    it; else refused as `refuser`, naming what lacks."""
    lacks, apart = lacking.lacking(args, atom_args)
    if [lack for lack in lacks if lack[1] != lacking.COVERAGE]:
        refused = f"{refuser} refuses what the run lacks:\n"
        raise ValueError(refused + lacking.printed(lacks, []))
    run = runfile.build(args, atom_args)
    if record := args.acceptance_record:
        run[compass_run.ACCEPTANCE_RECORD] = str(Path(record).resolve())
    print(lacking.printed(lacks, apart))
    return run


def _refuse_switches(refuser: str) -> None:
    """Refuse, as `refuser`, a run switch this process sets."""
    if switches := [k for k in compass_run.RUN_SWITCHES if os.environ.get(k)]:
        raise ValueError(
            f"{refuser} refuses the run switch {', '.join(switches)} set: no "
            "artifact records its value, so no bundle carries it"
        )


def _refuse(args, b: Path) -> None:
    """Refuse what no bundle carries, naming it, before anything is read."""
    for dest, (flag, why) in REFUSED.items():
        if getattr(args, dest):
            raise ValueError(f"--export {b} refuses {flag}: {why}")
    _refuse_switches(f"--export {b}")
    if b.exists() and not (b.is_dir() and not any(b.iterdir())):
        raise ValueError(f"--export {b}: it holds something; name an absent or empty B")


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


def _sha256(body: bytes) -> str:
    return "sha256:" + hashlib.sha256(body).hexdigest()


def _recorded() -> dict:
    """Each variable of this process ATOM's registry names, `keyed_env` reads,
    `PREFIXES` or `NAMES` take, less `UNCARRIED`: those export records."""
    from atom.utils.envs import environment_variables

    named = {*environment_variables, *keyed_env(), *NAMES}
    return {
        k: v
        for k, v in sorted(os.environ.items())
        if (k in named or k.startswith(PREFIXES)) and k not in UNCARRIED
    }


def _process_env(inputs: _Inputs) -> dict:
    """The variables export records (`_recorded`), a `TABLES` variable naming a
    file as `inputs` places its copy."""
    return {
        k: inputs.place(v) if k.startswith(TABLES) and Path(v).is_file() else v
        for k, v in _recorded().items()
    }


def _model_free(atom_args) -> list[str]:
    """ATOM's arguments `atom_args`, `MODEL` in place of ``--model``'s value."""
    words, given = [], iter(atom_args)
    for word in given:
        if word == "--model":
            words += [word, MODEL]
            next(given, None)
        else:
            words.append(f"--model={MODEL}" if word.startswith("--model=") else word)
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
        "stack": identity._stack(),
    }
