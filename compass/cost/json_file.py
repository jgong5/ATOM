# SPDX-License-Identifier: MIT
"""JSON and JSON-lines files read whole, a malformed one refused naming its path.

A file whose name ends in `XZ` holds its text xz-compressed, as `write_json`
writes it; the checked-in law files are stored so. `copy_token` reads the
token a command's readable copy of a store entry states. `finite` checks a
number a document states, and `as_float` converts one."""

import json
import lzma
import math
import sys
from pathlib import Path

#: The name suffix of a file whose text is xz-compressed.
XZ = ".xz"


def finite(v: float) -> bool:
    """Whether `v` is a number a float can hold, neither infinite nor nan.
    `math.isfinite` raises on an int too large for one, which JSON can state."""
    return abs(v) <= sys.float_info.max


def as_float(v) -> float:
    """`float(v)`, or an infinity for an int too large for one, on which `float`
    raises, so that a caller's check for a finite value refuses it."""
    if isinstance(v, int) and not finite(v):
        return math.inf if v > 0 else -math.inf
    return float(v)


def read_json(path):
    """The JSON document in the file at `path`."""
    return _parsed(_text(path), path)


def copy_token(value: str, kind, named: str) -> str | None:
    """The token stated by the copy of a `kind` entry that `value` names: the
    ``<kind>.json`` holding the entry's top-level ``key`` and ``token``, which
    a command writes in its --out beside the entry it published, given that
    directory or the file. None where `value` names neither: a token, or a
    file holding no top-level ``key`` and ``token``, which the caller takes or
    refuses. A directory holding no such copy, and a copy named for another
    kind than the `kind` the argument `named` names, refuse naming the path."""
    given = Path(value)
    path = given / f"{kind}.json" if given.is_dir() else given
    stated = read_json(path) if path.is_file() else {}
    if not (isinstance(stated, dict) and {"key", "token"} <= stated.keys()):
        if given.is_dir():
            raise ValueError(
                f"{given} holds no {path.name}, the copy of a {kind} entry its "
                "command writes there"
            )
        return None
    if path.name != f"{kind}.json":
        raise ValueError(
            f"{path} is a copy of a {path.stem} entry; {named} names a {kind} entry"
        )
    return stated["token"]


def read_jsonl(path) -> list:
    """The JSON document on each line of the file at `path`."""
    # Bytes end a line at \n or \r only, which JSON escapes inside strings;
    # str.splitlines would also cut a string holding a raw U+2028.
    lines = _text(path).encode().splitlines()
    return [_parsed(text.decode(), path, n) for n, text in enumerate(lines)]


def write_json(document, path) -> None:
    """Write `document` to `path` as one line of JSON, xz-compressed when the
    name ends in `XZ`: at preset 9, whose 64 MiB dictionary spans a whole law,
    with no timestamp, and its top-level values in order of their JSON's
    length, longest first, then of key. An edit of the short ones, as a law's
    re-key makes, then changes only the stream's end, which git stores as a
    small delta; the same document always gives the same bytes."""
    if _xz(path):
        size = {k: len(json.dumps(v)) for k, v in document.items()}
        document = {k: document[k] for k in sorted(size, key=lambda k: (-size[k], k))}
    text = (json.dumps(document) + "\n").encode()
    Path(path).write_bytes(lzma.compress(text, preset=9) if _xz(path) else text)


def _xz(path) -> bool:
    return str(path).endswith(XZ)


def _text(path) -> str:
    """The file at `path` decoded, refused naming it when its bytes do not decode."""
    try:
        if _xz(path):
            return lzma.decompress(Path(path).read_bytes()).decode()
        return Path(path).read_text()
    except (UnicodeDecodeError, lzma.LZMAError) as error:
        raise ValueError(f"{path} is not JSON: {error}") from error


def _parsed(text: str, path, before: int = 0):
    """`text`, the file at `path` after its first `before` lines, parsed."""
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        at = f"line {before + error.lineno} column {error.colno}"
        raise ValueError(f"{path} is not JSON: {error.msg}: {at}") from error
