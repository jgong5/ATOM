# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A host entry's ``tokenizer`` term, checked against the tokenizer a served
frontend loaded, whichever engine serves it."""

import warnings

from compass.cost.records import _file_digest
from compass.cost.spec.rules import FingerprintMismatch
from compass.pricing.step.ingress import stated

#: The ``tokenizer`` term's kinds that price a prompt's encode, which a server
#: behind an encoding ingress does not do (`served`).
PROMPT_ENCODE_TERMS = ("encode", "encode_batch", "segment")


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
