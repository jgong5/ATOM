# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Fit vLLM's step law and host law from recorded serves.

    python -m compass.engines.vllm.fit RECORD [RECORD ...] --out LAWS \\
        --operators FILE

RECORD is a directory `compass.engines.vllm.record` wrote. FILE is what
`compass.engines.vllm.operators` wrote on the same card and start: the seconds of
the matrix products alone, which the step law adds to a price of the batch's rows.
LAWS is a new directory, given two files, each the run file's entry of its name:

  step_linear.json   the law `StepLinearLaw` loads, of the mixed form, fitted on
                     the held steps' device seconds less the operators', with its
                     `vllm_key`, its `node`, the records' `settings` and `host_state`,
                     `host_fit`, the host law's own report, and `operators_run`, the
                     rest of FILE. `decode` holds a vector for each request count with
                     more held steps than columns, and `eager`, fitted on every
                     decode, for the others
  host.json          `key`, `node` and `laws[kind][segment]`, the coefficients
                     over `HOST_FEATURES` of `E`, `W_launch` and `W_post`, fitted
                     on the free steps; a step with a prefill row is `prefill`,
                     and a kind lacking a segment is left out. A decode's
                     `W_launch` has a constant and a fourth coefficient, on
                     `laws.path`, in place of its tokens and rows. `W_loop` is
                     there too where the record times it on enough of them

Records under two keys, or of two nodes or cards, are refused. A kind or segment
with too few steps is named under `unfitted` and gets no price. No step is dropped
for its time but one whose launch takes over 5 times its kind's median, by a kernel's
first use: the host law leaves it out. It is printed with its tokens and seconds, and so
is one of a vector with too few steps. So is a step near a stop of the queues, which
neither law is fitted on, a free one by its `W_launch` and any other by its elapsed time,
and each fitted vector's step furthest from the law, where a bad reading shows. A free
step that met a burst of the host's CPUs is in no host law, by the CPUs' readings, and is
only counted.

`slots` in the step law states how uneven a batch's rows are read, `slot`'s `k`, the
query tokens that fill the card, `at_once`, and the error held out at each candidate: a
RECORD is priced by the steps of the others, so one alone gives `k` = 1 and `at_once` = 0.

It prints both laws, their errors held out by span and the free steps' elapsed time less
what the recurrence of `laws.launch` and `laws.charge` gives for them. That check
starts at a held step, whose kernels run a little longer than a free step's; no
law corrects it, so the difference holds it.
"""

from compass.cost.shape import BatchView
from compass.engines.vllm import laws
from compass.pricing.step import serve_fit, step_linear_fit
from compass.pricing.step.step_linear import BY_TOKENS

FORM = {"form": step_linear_fit.MIXED_FORM, "order": BY_TOKENS, "by_rows": True}


def _kind(view: BatchView) -> str:
    return laws.step_kind([r.query_tokens for r in view.requests])


def main(argv=None) -> None:
    serve_fit.main(
        argv, __doc__, FORM, "vllm_key", laws.KINDS, _kind, laws.charge, path=laws.path
    )


if __name__ == "__main__":
    main()
