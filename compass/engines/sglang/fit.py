# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Fit SGLang's step law and host law from recorded serves.

    python -m compass.engines.sglang.fit RECORD [RECORD ...] --out LAWS \\
        --operators FILE

It is `compass.engines.vllm.fit` for the records of `compass.engines.sglang.record`
and the FILE of `compass.engines.sglang.operators`, and writes and prints the same.
SGLang's differ in this: the step law's key is its `sglang_key`; a prompt step's columns
are plain sums, `k` = 1, with `longest_excess` beside `longest_cached`, and one vector
prices them all; the `graph` vector prices a graph's step at the graph's rows, and is
fitted on every one, held or not, and `eager` a decode in none; the host law's kinds
are `laws.KINDS`, of which `idle`, a pass that launches nothing, has `E` alone, and a
step has `W_graph` too where the records time its first kernel on an idle card; and
`host.json` gets the API server's ``http_intake`` term beside its laws, where the
records' stamps give one.

RECORDs may be of both schedules, which run the same kernels: the step law is fitted on
all of them, the host law and ``http_intake`` on those of the first one's schedule. A
server of `--disable-overlap-schedule` needs its own first and an overlap one behind it,
since each of its graph's steps starts on an idle card and gives no device seconds.
"""

from compass.engines.sglang import laws
from compass.pricing.step import serve_fit, step_linear_fit
from compass.pricing.step.serve_laws import charge
from compass.pricing.step.step_linear import SCHEDULED

PLAIN = {
    "k": 1,
    "why": "stated, not picked: one row weighs the same at any k and uneven rows more "
    "above 1, so one coefficient for both would price a lone prompt low",
}
FORM = {
    "form": step_linear_fit.MIXED_FORM,
    "order": SCHEDULED,
    "slots": {"prefill": PLAIN},
}


def _kind(view) -> str:
    return laws.step_kind(view.requests, view.graph_rows) if view else "idle"


def main(argv=None) -> None:
    apart = "disable_overlap_schedule"
    serve_fit.main(argv, __doc__, FORM, "sglang_key", laws.KINDS, _kind, charge, apart)


if __name__ == "__main__":
    main()
