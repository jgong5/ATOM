# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step plugin's launch features read off a step's view alone, and a
step's launch path.

The engine's feature provider (`compass.cost.features`, `ENGINE`'s) states
what a record names of a step's launch; these features no record states. A
label adds them to its sample's launch features, and a run's provider
predicts them, so a host law may take them as columns.

Under `SHORT_ENV` set to ``1``, an opt-in read by the labels, the host fit and
the simulated host alike, every provider the engine's `stated` gives also
declares `SHORT`: log2 of `SHORT_REF` over an output prefill's tokens
(`short_value`), 0 at or past it and on any other forward. The host fit
offers it to no held-out choice: the laws `SHORT_LAWS` name take it as a
column, and no other law, nor `dummy`'s, does. Qwen3.8-Flash-Next's launch
(TP1, eager prefill) runs longer the fewer tokens a prefill forward computes:
on its step B calibration record (g40, 11-26) an output prefill's `W_launch`
label is 84.6 ms (p50) at 64 tokens or fewer on one row, 76-77 ms from 257 to
2,048 tokens and 68 ms at 8k-16k, alike on its G0 smoke (g52), its JIT sweep
(g53) and its c=1 and c=8 targets (g27). The law on ``(1, tokens, seqs)`` came
out 69.6 ms flat, fitted by the 1,330 8k+ output prefills, and
`step_linear_fit._jit` cut 26 of the 30 one-row ones of 64 tokens or fewer,
and 41 of the 383 of 512 or fewer, as first-use JIT compiles. On the targets
nearly every request's last chunk is such a one-row remainder past its
64-token prefix anchor, so each simulated TTFT came out about 15 ms short.
Unset or ``0``, no provider, record, key or law changes.

Under `LONG_ENV` set to a token count, a host fit prices a forward whose
longest prefill row reaches that much context with `LONG_CONTEXT`: on #752's
Kimi-K3.1 (TP8 DCP8) a prefill's or middle chunk's pre-launch host time
(`W_pre`) steps from 2-4 ms to 45-55 ms where its context passes about 128k
tokens (16384 a DCP rank), on the calibration record and on the c=1 and c=8
targets alike, which ``(1, tokens, seqs)`` cannot state.
"""

import dataclasses
import math
import os

from compass.cost.shape import sum_tokens

#: The engine whose records, host keys and laws the step plugin reads.
ENGINE = "atom"
#: The variable that, set to ``1``, gives every provider the engine's `stated`
#: gives the derived feature `SHORT`; unset or ``0`` none, any other value
#: refused.
SHORT_ENV = "COMPASS_HOST_SHORT_LAUNCH"
#: The derived feature (`short_value`).
SHORT = "short_log2"
#: The tokens `SHORT` counts down from, ATOM's default prefill chunk
#: (`max_num_batched_tokens` 16384): an output prefill of this many tokens or
#: more reads 0.
SHORT_REF = 16384
#: The host laws, ``(kind, segment)``, that take `SHORT` as a column under
#: `SHORT_ENV`; no other law is offered it.
SHORT_LAWS = (("prefill", "W_launch"),)


def short_on() -> bool:
    """Whether `SHORT_ENV` is on: ``1`` on, ``0`` or unset off, any other
    refused."""
    value = os.environ.get(SHORT_ENV) or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{SHORT_ENV}={value!r} is not 0 or 1")
    return value == "1"


def short_value(view) -> float:
    """`SHORT` of a step of the `BatchView` `view`: log2 of `SHORT_REF` over
    its tokens (`sum_tokens`, at least 1) on an output prefill, a step that
    produces output and holds a prefill row, not a DP dummy; 0 at or past
    `SHORT_REF` and on any other step."""
    if not view.produces_output or not view.prefill or view.dp_dummy:
        return 0.0
    return max(0.0, math.log2(SHORT_REF / max(sum_tokens(view.requests), 1)))


def with_short(launch: dict, view) -> dict:
    """A record line's launch features `launch` for a sample of the view
    `view`: under `SHORT_ENV` with `SHORT` added, its `short_value`; else as
    they are."""
    return {**launch, SHORT: short_value(view)} if short_on() else launch


#: The variable that, set to a token count, has a host fit price a forward whose
#: longest prefill row reaches that much context with the `LONG_CONTEXT` feature,
#: a launch column its laws may adopt; unset or ``0``, no feature is added, and a
#: fit is as before.
LONG_ENV = "COMPASS_FIT_HOST_LONG_CONTEXT"
#: The feature: 1 on a forward whose longest prefill row's context reaches the
#: bound, else 0.
LONG_CONTEXT = "long_context"
#: A host entry's bound for `LONG_CONTEXT`, in tokens, which a run's provider
#: then predicts it at (the engine's `stated`).
LONG_TOKENS = "long_context_tokens"


def long_tokens_fit() -> int | None:
    """`LONG_ENV`'s bound, None unset or ``0``; anything not a whole number of
    tokens is refused."""
    value = os.environ.get(LONG_ENV) or "0"
    if not value.isdigit():
        raise ValueError(f"{LONG_ENV}={value!r} is not a whole number of tokens")
    return int(value) or None


def long_context(view, tokens: int) -> float:
    """`LONG_CONTEXT` of a step of the `BatchView` `view` at the bound `tokens`."""
    return float(any(r.context_tokens >= tokens for r in view.prefill))


def long_samples(samples: list, tokens: int) -> list:
    """`samples` (`step_labels.Sample`), each one's recorded launch features
    with its `LONG_CONTEXT` at the bound `tokens`, as a run's provider
    predicts it."""
    return [
        dataclasses.replace(
            s, launch={**s.launch, LONG_CONTEXT: long_context(s.view, tokens)}
        )
        for s in samples
    ]


#: The host entry's key holding launch-path constants: per kind and segment,
#: the constant a forward on each launch path (`path`) takes in place of its
#: law's own, which prices every path it does not name
#: (`fit.host_blocks.refit` fits them).
PATHS = "paths"


def path(view, launch: dict) -> str:
    """The launch path of a forward of the `BatchView` `view` whose launch
    ran `launch`, its launch features (a provider's `predict`): a decode's
    CUDA-graph rung, ``rung<r>``, or ``eager`` where it captured none; any
    other forward's ``replay``; then each feature `launch` states true,
    sorted, all joined by ``+``, a feature replacing ``replay``. A fit reads
    it on a sample's view and recorded features, a run on the view it prices
    and the features its provider predicts. DeepSeek-V4.1: a decode
    ``rung16``; a prefill ``replay``, ``eager_body``, ``eager_tail`` or
    ``eager_body+eager_tail``. `SHORT`, a count read off the view, names no
    path."""
    flags = sorted(f for f, v in launch.items() if v and f != SHORT)
    if view.produces_output and not view.prefill:
        head = ["eager" if view.capture_rung is None else f"rung{view.capture_rung}"]
    else:
        head = [] if flags else ["replay"]
    return "+".join(head + flags)
