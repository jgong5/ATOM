# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass run --export B`: the bundle of one `compass run` command, which
carries its calibration to a machine with no GPU.

    compass run <run flags> --store S --export B -- <ATOM args>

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
"""

import hashlib
import json
import os
import shutil
import socket
import tempfile
import time
from pathlib import Path

from atom.compass import run as compass_run
from atom.compass.artifacts import ArtifactStore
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


def export(parser, args, atom_args) -> None:
    """Write the bundle of the `compass run` command `args`, parsed by `parser`,
    and ATOM's arguments `atom_args` into ``args.export``."""
    b = Path(args.export)
    _refuse(args, b)
    with recording() as read:
        lacks, apart = lacking.lacking(args, atom_args)
        if [lack for lack in lacks if lack[1] != lacking.COVERAGE]:
            refused = f"--export {b} refuses what the run lacks:\n"
            raise ValueError(refused + lacking.printed(lacks, []))
        run = runfile.build(args, atom_args)
    if record := args.acceptance_record:
        run[compass_run.ACCEPTANCE_RECORD] = str(Path(record).resolve())
    print(lacking.printed(lacks, apart))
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


def _refuse(args, b: Path) -> None:
    """Refuse what no bundle carries, naming it, before anything is read."""
    for dest, (flag, why) in REFUSED.items():
        if getattr(args, dest):
            raise ValueError(f"--export {b} refuses {flag}: {why}")
    if switches := [k for k in compass_run.RUN_SWITCHES if os.environ.get(k)]:
        raise ValueError(
            f"--export {b} refuses the run switch {', '.join(switches)} set: no "
            "artifact records its value, so no bundle carries it"
        )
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
                self.digests[str(kept)] = "sha256:" + hashlib.sha256(body).hexdigest()
        return f"{INPUTS}/{self.names[source]}"


def _process_env(inputs: _Inputs) -> dict:
    """Each variable of this process ATOM's registry names, `keyed_env` reads,
    `PREFIXES` or `NAMES` take, less `UNCARRIED`; a `TABLES` variable naming a
    file as `inputs` places its copy."""
    from atom.utils.envs import environment_variables

    named = {*environment_variables, *keyed_env(), *NAMES}
    held = {
        k: v
        for k, v in sorted(os.environ.items())
        if (k in named or k.startswith(PREFIXES)) and k not in UNCARRIED
    }
    return {
        k: inputs.place(v) if k.startswith(TABLES) and Path(v).is_file() else v
        for k, v in held.items()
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
