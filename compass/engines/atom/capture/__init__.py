# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass trace ops` on ATOM: each shape traced under ATOM's forward
(`forward.capture`) and published under ATOM's source here
(`capture.publish`)."""

import argparse
import tempfile
import time

from compass.pricing.op import capture


def _width(text: str) -> tuple[int, int | None]:
    """A `--width`'s B and, past a colon, V, else None."""
    b, _, v = text.partition(":")
    return int(b), int(v) if v else None


def main(argv: list[str]) -> None:
    split = argv.index("--") if "--" in argv else len(argv)
    atom_args = argv[split + 1 :]
    p = argparse.ArgumentParser(prog="compass trace ops", description=capture.__doc__)
    p.add_argument("--model", required=True, help="a model name or directory")
    p.add_argument("--tp", type=int, default=1, help="tensor-parallel width")
    p.add_argument(
        "--width",
        type=_width,
        action="append",
        default=[],
        metavar="B[:V]",
        help="a decode width; with V, its rows verify V drafts, fewer than the drafter's",
    )
    p.add_argument(
        "--prefill",
        type=int,
        nargs=2,
        action="append",
        default=[],
        metavar=("T", "B"),
        help="a prefill of T tokens over B sequences",
    )
    p.add_argument(
        "--whole",
        action="store_true",
        help="trace each --width and --prefill as one forward where ATOM would split it",
    )
    p.add_argument(
        "--population",
        action="append",
        default=[],
        help="a record directory; every shape its steps hold",
    )
    p.add_argument(
        "--symbolic",
        action="store_true",
        help="under DP, also trace each prefill's (T, B) with G a symbol",
    )
    p.add_argument("--arch", help="the declared device's arch, gfx942 by default")
    p.add_argument("--gpu", type=int, help="declare this card as it reads")
    p.add_argument("--store", required=True, help="the artifact store")
    args = p.parse_args(argv[:split])

    from compass.cost import artifacts as a
    from compass.engines.atom.capture import driverless
    from compass.engines.atom.capture.forward import capture as traced
    from compass.engines.atom.run import traced_source
    from compass.pricing.op.capture import decode, prefill

    read = None if args.gpu is None else driverless.card(args.gpu)
    if read and args.arch not in (None, read["arch"]):
        raise ValueError(f"card {args.gpu} reads as {read['arch']}, not {args.arch}")
    arch = read["arch"] if read else args.arch or "gfx942"

    store = a.ArtifactStore(args.store)
    shapes = [decode(b)._replace(verifies=v) for b, v in args.width]
    shapes += [prefill(*s) for s in args.prefill]
    if not shapes and not args.population:
        p.error("name a shape: --width, --prefill or --population")
    command = " ".join(["compass", "trace", "ops", *argv])
    with tempfile.TemporaryDirectory(prefix="compass-capture-") as tmpdir:
        began = time.perf_counter()  # the first shape's seconds include the build
        # A card's reading, `--whole` and `--symbolic` only when given: any
        # other call is as before.
        on = {"read": read} if read else {}
        if args.whole:
            on["whole"] = True
        if args.symbolic:
            on["symbolic"] = True
        captured = traced(
            args.model, args.tp, shapes, tmpdir, atom_args, arch, args.population, **on
        )
        for graph, model, declared in captured:
            seconds = time.perf_counter() - began
            key = capture.publish(
                store,
                graph,
                model,
                declared,
                args.tp,
                atom_args,
                command,
                traced_source(),
            )
            print(f"captured {graph.applicability.shape} in {seconds:.1f} s")
            print(f"published {key} as {key.token()}")
            began = time.perf_counter()
