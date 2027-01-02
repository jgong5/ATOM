# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A host entry's ``tokenizer`` term, checked against the tokenizer a served
frontend loaded, whichever engine serves it."""

import warnings

from compass.cost.records import _file_digest
from compass.cost.spec.rules import FingerprintMismatch
from compass.pricing.step.ingress import _number, stated

#: The ``tokenizer`` term's kinds that price a prompt's encode, which a server
#: behind an encoding ingress does not do (`served`).
PROMPT_ENCODE_TERMS = ("encode", "encode_batch", "segment")


#: The kinds that state exactly these fields, each with what it is.
KIND_FIELDS = {
    "decode_stream": {"fixed_s": "the seconds per output token decoded"},
    "decode_batch": {
        "fixed_s": "the seconds per call",
        "row_s": "the seconds per row",
        "tokens_per_s": "the ids decoded per second",
    },
}


def stated_term(run: dict, kinds: tuple[str, ...], engine: str) -> dict | None:
    """The ``tokenizer`` term of the run file `run`'s ``host`` entry, None when
    it states none, for the adapter of `engine`, which charges its `kinds`. A
    run file stating what that adapter would not charge is refused: a ``host``
    entry per engine config, a ``host`` key other than ``key`` and
    ``tokenizer``, a term kind not of `kinds`, one of `KIND_FIELDS` with other
    fields than its own, and a kind with no ``fixed_s`` or whose price is no
    duration: a number not finite or under 0, or a ``tokens_per_s`` or
    ``chars_per_s`` of 0. Only vLLM's ``encode`` may state ``chars_per_s``. A kind
    a stated term lacks is charged nothing, and warned of."""
    host = run.get("host")
    if host is None:
        return None
    if isinstance(host, list):
        raise TypeError(
            f"the run file holds a host entry per engine config; the {engine} "
            "adapter's API server serves one, so state one host entry"
        )
    if extra := sorted(set(host) - {"key", "tokenizer"}):
        raise ValueError(
            f"the run file's host entry states {', '.join(extra)}, which the "
            f"{engine} adapter does not charge: state only key and tokenizer"
        )
    term = host.get("tokenizer")
    if term is None:
        return None
    terms = {"backend", "fingerprint", *kinds}
    if extra := sorted(set(term) - terms):
        raise ValueError(
            f"the run file's host tokenizer term states {', '.join(extra)}, which "
            f"the {engine} adapter does not charge: state only "
            f"{', '.join(sorted(terms))}"
        )
    for kind in (k for k in kinds if k in term):
        rate, own = term[kind], KIND_FIELDS.get(kind)
        if not (
            isinstance(rate, dict)
            and "fixed_s" in rate
            and (own is None or rate.keys() == own.keys())
            and all(_number(v) for k, v in rate.items() if k != "tokens")
            and rate.get("tokens_per_s", 1) > 0
            and rate.get("chars_per_s", 1) > 0
            and ("chars_per_s" not in rate or (engine, kind) == ("vLLM", "encode"))
        ):
            fields = own or {"fixed_s": "the seconds per call"}
            raise ValueError(
                f"the run file's host tokenizer.{kind} is {rate!r}: state "
                + ("exactly " if own else "")
                + "; ".join(f"{name}, {what}" for name, what in fields.items())
                + ", each a finite number of at least 0, tokens_per_s above 0"
                + " and chars_per_s above 0, on vLLM's encode alone"
            )
    if absent := [f"tokenizer.{k}" for k in kinds if k not in term]:
        warnings.warn(
            f"the run file's host entry states no {', '.join(absent)}: the "
            f"{engine} server is charged 0 s for each",
            stacklevel=2,
        )
    return term


def fingerprint(tok) -> str | None:
    """``sha256:<hex>`` of the ``tokenizer.json`` a fast tokenizer was loaded
    from, resolved from its ``name_or_path`` as loading did; None without one."""
    name = getattr(tok, "name_or_path", None)
    if not (tok.is_fast and name):
        return None
    return _file_digest(name, "tokenizer.json")


def served(run: dict, term: dict | None, tok) -> dict | None:
    """The ``tokenizer`` term `term` of the run file `run`'s host entry as the
    server that loaded `tok` charges it, None when it states none. A term
    fitted on another backend than `tok` runs on is refused, and one fitted on
    another ``tokenizer.json`` warns (`FingerprintMismatch`). In a run file
    that states an encoding ingress, the term's encode kinds
    (`PROMPT_ENCODE_TERMS`) are dropped: the ingress encoded the prompt,
    priced on the traffic LP, and the server took its ids."""
    if term is None:
        return None
    backend = "fast" if tok.is_fast else "slow"
    if term["backend"] != backend:
        raise ValueError(
            f"the host laws' tokenizer was fitted on the {term['backend']} "
            f"backend and the server loaded the {backend} one, which runs an "
            "order of magnitude apart on one tokenizer.json"
        )
    if (loaded := fingerprint(tok)) not in (None, term["fingerprint"]):
        warnings.warn(
            f"the host laws' tokenizer was fitted on {term['fingerprint']}, but "
            f"the tokenizer.json now loaded hashes to {loaded}",
            FingerprintMismatch,
            stacklevel=2,
        )
    if stated(run) is not None:
        # A record behind an ingress holds no encode call while its client
        # runs; the client's own body still reaches this server, which encodes
        # it for its ids.
        term = {k: v for k, v in term.items() if k not in PROMPT_ENCODE_TERMS}
    return term
