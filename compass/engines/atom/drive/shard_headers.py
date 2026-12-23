# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Each shard's safetensors header, alone, in a model directory without weights.

ATOM's quantization config reads the header of each shard the checkpoint's
index names (`weight_utils.unquantized_layer_keys`), so a simulated start
fails on a directory that holds the index without the shards. `missing` names
each shard lacking its header, `refuse` refuses such a model, and the command
writes each header, by HTTP range requests on the checkpoint's Hugging Face
repository or from a local copy of the checkpoint:

    PYTHONPATH=<tree> python3 -m compass.engines.atom.drive.shard_headers DIR
        (--repo REPO [--revision REVISION] | --from CHECKPOINT)

DIR holds the index, as `hf download --exclude '*.safetensors'` leaves it.
Each shard is written whole under a temporary name, then renamed, so a rerun
resumes. It holds the header alone, not the shard's full size: safetensors
refuses it as it refuses an absent shard, so a probe that opens a shard
answers as on a directory without weights, and a GPU start fails on it rather
than load zeros.

`--repo` reads `<HF_ENDPOINT, else https://huggingface.co>/<REPO>/resolve/
<REVISION>/<shard>` through `urllib`, which honours the proxy variables, with
the token `huggingface_hub.get_token` gives (`HF_TOKEN`, else the one
`hf auth login` saved); an answer other than 206 refuses before its body is
read.
"""

import argparse
import json
import os
import shlex
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path

from huggingface_hub import get_token

from atom.model_loader.weight_utils import local_model_dir

#: The checkpoint's index, which names each shard.
INDEX = "model.safetensors.index.json"
#: safetensors' bound on a header's length, in bytes.
HEADER_BOUND = 100_000_000
#: This tree, which the command runs from.
TREE = Path(__file__).resolve().parents[4]


def missing(model) -> list[str]:
    """Each shard the index in the directory of `model` names whose header is
    not there whole, read as `unquantized_layer_keys` reads it: absent, or
    shorter than its first 8 bytes and the header length they state. None
    without a local directory (`local_model_dir`) or an index."""
    directory = local_model_dir(model)
    if not directory or not os.path.isfile(index := os.path.join(directory, INDEX)):
        return []
    with open(index) as f:
        shards = sorted(set(json.load(f)["weight_map"].values()))
    return [s for s in shards if not _headed(os.path.join(directory, s))]


def _headed(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(8)
            size = os.fstat(f.fileno()).st_size
    except FileNotFoundError:
        return False
    return len(head) == 8 and size >= 8 + struct.unpack("<Q", head)[0]


def refuse(model) -> None:
    """Refuse `model` when `missing` names a shard, naming each and the
    command that writes them."""
    if shards := missing(model):
        raise ValueError(f"{refusal(model, shards)}; made by: {made_by(model)}")


def refusal(model, shards) -> str:
    """Why a start of `model` refuses for want of the headers of `shards`."""
    return (
        f"--model {model}: no safetensors header of {', '.join(shards)}, which "
        "ATOM's quantization config reads"
    )


def made_by(model) -> str:
    """The command that writes the headers of `model`, a local directory."""
    directory = shlex.quote(str(Path(local_model_dir(model)).resolve()))
    return (
        f"PYTHONPATH={shlex.quote(str(TREE))} python3 -m "
        f"compass.engines.atom.drive.shard_headers {directory} "
        "(--repo REPO [--revision REVISION] | --from CHECKPOINT)"
    )


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="shard_headers")
    parser.add_argument("dir", help=f"the model directory, holding {INDEX}")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", help="the checkpoint's Hugging Face repository")
    source.add_argument("--from", dest="checkpoint", help="a local checkpoint")
    parser.add_argument("--revision", help="--repo's revision, by default main")
    args = parser.parse_args(argv)
    if args.checkpoint and args.revision:
        parser.error("--revision is --repo's")
    if not os.path.isfile(os.path.join(args.dir, INDEX)):
        raise ValueError(f"{args.dir} holds no {INDEX}, which names each shard")
    if args.repo:
        read = _fetched(args.repo, args.revision or "main")
    else:
        read = _cut(args.checkpoint)
    shards, written = missing(args.dir), 0
    for shard in shards:
        header = _header(shard, read)
        part = os.path.join(args.dir, shard + ".part")
        with open(part, "wb") as f:
            f.write(header)
        os.replace(part, os.path.join(args.dir, shard))
        written += len(header)
    headers = f"{len(shards)} shard header{'s' * (len(shards) != 1)}"
    print(f"{headers}, {written} bytes, written in {args.dir}")


def _header(shard: str, read) -> bytes:
    """`shard`'s first 8 bytes and the header whose length they state, each
    range read by `read(shard, first, last)`; a length past `HEADER_BOUND`, or a
    header that is not JSON, refuses."""
    head = read(shard, 0, 7)
    size = struct.unpack("<Q", head)[0] if len(head) == 8 else HEADER_BOUND + 1
    if size > HEADER_BOUND:
        raise ValueError(
            f"{shard}: its first 8 bytes, {head.hex()}, state no safetensors "
            f"header length up to {HEADER_BOUND} bytes"
        )
    body = read(shard, 8, 7 + size)
    try:
        json.loads(body)
    except ValueError as unread:
        raise ValueError(f"{shard}: its header is not JSON: {unread}") from unread
    return head + body


def _cut(checkpoint: str):
    """`_header`'s reader of the shards in the local directory `checkpoint`."""

    def read(shard: str, first: int, last: int) -> bytes:
        with open(os.path.join(checkpoint, shard), "rb") as f:
            f.seek(first)
            return f.read(last + 1 - first)

    return read


def _fetched(repo: str, revision: str):
    """`_header`'s reader of the shards at `revision` of the Hugging Face
    repository `repo`, by range requests."""
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    token = get_token()

    def read(shard: str, first: int, last: int) -> bytes:
        url = f"{endpoint}/{repo}/resolve/{revision}/{shard}"
        request = urllib.request.Request(
            url, headers={"Range": f"bytes={first}-{last}"}
        )
        if token:
            # The CDN a resolve URL redirects to never gets it; Range follows.
            request.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            answer = urllib.request.urlopen(request, timeout=60)
        except urllib.error.HTTPError as refused:
            raise ValueError(f"{url}: {refused}") from refused
        with answer:
            if answer.status != 206:
                raise ValueError(
                    f"{url} answered {answer.status} to a range request, not 206"
                )
            return answer.read(last + 1 - first)

    return read


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError) as refused:
        sys.exit(f"shard_headers: {refused}")
