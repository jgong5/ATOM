# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A refusal a command raises, and `refusing`, which runs a command's `main`
and exits with the refusal's message rather than a traceback."""

import json


class Refusal(Exception):
    """A declined answer a command exits with: each layer's own refusals
    subclass it."""


def refusing(prog: str, main, argv: list[str]) -> None:
    """`main(argv)`, a refusal it raises (`ValueError`, `OSError`, `Refusal`)
    exiting with `prog` and its message; a `json.JSONDecodeError` names no
    file, so it keeps its traceback."""
    try:
        main(argv)
    except json.JSONDecodeError:
        raise
    except (ValueError, OSError, Refusal) as refused:
        raise SystemExit(f"{prog}: {refused}") from refused


class SizeRefusal(ValueError):
    """An input a start, its recipe or its network cannot give."""
