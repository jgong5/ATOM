# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What a simulated server cannot choose: each turn's output length.

The dataset itself is the client's (``AgenticInferenceDataset``, read and
checked by its own code). This module keeps, for each client turn, the
recorded assistant row that follows it (`replies`), the stand-in for the
output a simulated server cannot choose, and `OslPolicy`, which turns those
into the ``max_tokens`` each request asks with ``ignore_eos``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

CLIENT_ROLES = ("user", "tool")


def sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _present(value) -> bool:
    """What the client's pandas frame holds as a value, not NaN: a row's key
    that is there and not null."""
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def replies(conversations) -> list[tuple[str, list[tuple[int, dict | None]]]]:
    """Each conversation's client turns, in turn order, with the recorded row
    that follows each when it is an assistant's: `conversations` is the
    client's grouped frame (``AgenticInferenceDataset._conv_groups``), in the
    file's order."""
    out = []
    for cid, group in conversations.items():
        rows = group.sort_values("turn").to_dict(orient="records")
        turns = []
        for i, row in enumerate(rows):
            if row.get("role") in CLIENT_ROLES:
                nxt = rows[i + 1] if i + 1 < len(rows) else None
                reply = (
                    nxt if nxt is not None and nxt.get("role") == "assistant" else None
                )
                turns.append((int(row["turn"]), reply))
        out.append((str(cid), turns))
    return out


def reply_text(reply: dict | None) -> str:
    """The text of a recorded assistant row a tokenizer counts as its output:
    its reasoning, its content and its tool calls as JSON."""
    if not reply:
        return ""
    parts = [reply.get("reasoning_content"), reply.get("content")]
    text = "".join(p for p in parts if isinstance(p, str))
    if _present(reply.get("tool_calls")):
        text += json.dumps(reply["tool_calls"], ensure_ascii=False)
    return text


@dataclass
class OslPolicy:
    """A simulated server's output length for each turn, which a real one's
    model chooses: the recorded reply's tokens (`count`, a tokenizer's or
    4 characters a token); a `cap_fraction` of the turns, picked by a digest
    of the conversation, repeat and turn, at `max_new_tokens`; the rest
    scaled, when `mean` is given, so that the mean over every client turn of
    a repeat, after clamping, is `mean` (`_solve`); a turn with no recorded reply takes the
    conversation's mean reply. Every length lies in 1 to `max_new_tokens`.
    With `fixed`, every turn's is that."""

    max_new_tokens: int = 8192
    mean: float | None = None
    cap_fraction: float = 0.0
    fixed: int | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.cap_fraction < 1.0:
            raise ValueError(f"cap fraction {self.cap_fraction} is not in [0, 1)")
        if self.fixed is not None and not 1 <= self.fixed <= self.max_new_tokens:
            raise ValueError(
                f"fixed OSL {self.fixed} is not in 1..{self.max_new_tokens}"
            )
        self._base: dict[tuple[str, int], float] = {}
        self._scale = 1.0

    def prepare(self, conversations, count=None) -> None:
        """Count every turn's recorded reply and fix the scale; `conversations`
        as `replies` gives them."""
        count = count or (lambda text: math.ceil(len(text) / 4))
        lengths = []
        for cid, turns in conversations:
            own = {turn: count(reply_text(reply)) for turn, reply in turns if reply}
            fill = sum(own.values()) / len(own) if own else 1.0
            for turn, _ in turns:
                n = max(1.0, float(own.get(turn, fill)))
                self._base[cid, turn] = n
                lengths.append(n)
        if self.mean is not None and lengths:
            self._scale = self._solve()

    def _solve(self) -> float:
        """The scale at which the mean over every client turn of repeat 1,
        its capped picks at `max_new_tokens` and every length clamped to 1 to
        `max_new_tokens`, is `mean`: bisection, the mean rising with the scale.
        A recorded reply can exceed the cap, so a closed form would miss it."""
        top = self.max_new_tokens
        picked = [self.capped(c, 1, t) for c, t in self._base]
        free = [b for b, p in zip(self._base.values(), picked) if not p]
        n, fixed = len(picked), top * (len(picked) - len(free))

        def mean(scale: float) -> float:
            return (fixed + sum(min(top, max(1, round(b * scale))) for b in free)) / n

        if not mean(0.0) <= self.mean <= mean(float(top)):
            raise ValueError(
                f"no scale gives a mean OSL of {self.mean}: a cap fraction "
                f"{self.cap_fraction} at {top} tokens spans {mean(0.0):.0f} to "
                f"{mean(float(top)):.0f}"
            )
        lo, hi = 0.0, float(top)
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if mean(mid) < self.mean else (lo, mid)
        return hi

    def mean_osl(self, repeats: int = 1) -> float:
        """The mean length over every client turn of the dataset, its first
        `repeats` repeats; 0.0 before `prepare`."""
        lengths = [
            self.osl(c, r, t) for c, t in self._base for r in range(1, repeats + 1)
        ]
        return sum(lengths) / len(lengths) if lengths else 0.0

    def capped(self, conversation_id: str, repeat: int, turn: int) -> bool:
        if not self.cap_fraction:
            return False
        key = f"{conversation_id}\0{repeat}\0{turn}".encode()
        draw = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
        return draw / 2**64 < self.cap_fraction

    def osl(self, conversation_id: str, repeat: int, turn: int) -> int:
        if self.fixed is not None:
            return self.fixed
        if self.capped(conversation_id, repeat, turn):
            return self.max_new_tokens
        n = round(self._base[conversation_id, turn] * self._scale)
        return min(self.max_new_tokens, max(1, n))

    @classmethod
    def parse(cls, spec: str, max_new_tokens: int = 8192) -> OslPolicy:
        """``recorded``, ``recorded:MEAN``, ``recorded:MEAN:CAP_FRACTION`` or ``fixed:N``."""
        kind, *args = spec.split(":")
        if kind == "fixed" and len(args) == 1:
            return cls(max_new_tokens, fixed=int(args[0]))
        if kind == "recorded" and len(args) <= 2:
            mean = float(args[0]) if args and args[0] else None
            cap = float(args[1]) if len(args) > 1 else 0.0
            return cls(max_new_tokens, mean=mean, cap_fraction=cap)
        raise ValueError(
            f"OSL {spec!r} is none of recorded, recorded:MEAN, recorded:MEAN:CAP_FRACTION, fixed:N"
        )
