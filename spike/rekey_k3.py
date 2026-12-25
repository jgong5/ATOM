# SPDX-License-Identifier: MIT
"""rekey_k3.py: the measured tree's scripts/compass/pair/rekey.py, same argv and environment, but a STEP_TERMS value
may be a nested object, merged into the params' object of that name, so a step law can take a term under its prefill
vector, e.g. STEP_TERMS='{"27a7cbf43f57": {"prefill": {"buckets": [256, 512]}}}'. A leaf holding another value refuses,
as rekey.py refuses a top-level term; everything else, fit_src and the new token included, is rekey.py's own.
#4957: the head refuses a step law whose prefill vector states no token-graph buckets (refuse_other_buckets)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/compass/pair"))
import rekey  # noqa: E402


def merge(d, params: dict, terms: dict, at: str = "") -> None:
    for term, value in terms.items():
        if isinstance(value, dict) and isinstance(params.get(term), dict):
            merge(d, params[term], value, f"{at}{term}.")
        elif params.get(term, value) != value:
            raise SystemExit(f"{d}: {at}{term} is {params[term]}, not {value}")
        else:
            params[term] = value


def add_terms(d, params: dict, terms: dict, moved: list, what: str) -> None:
    merge(d, params, terms)
    if terms:
        moved.append(f"{what} {terms}")


rekey.add_terms = add_terms
rekey.main(sys.argv[1:])
