# SPDX-License-Identifier: MIT
"""The seed a simulated deployment's router LP draws its tie-breaks from.

`deploy.sh` hands the router LP `ATOM_COMPASS_SEED`, its `SEED` or 20260707
(`atom/mesh/src/determinism.rs` seeds the run's one generator with it). A
seeded simulation varies the client's send order alone
(`COMPASS_HARNESS_SEND_ORDER_SEED`, compass_harness/traffic_lp.py), so every
send-order seed of one point drew the router's ties, which DP rank or instance
a request goes to among equals, from the same generator: on wuhuikx/LLM-Booster#752's Cell C
(DeepSeek-V4.1 2P2D c600) three seeds placed the burst's largest requests on
the same instances.

With `FROM_ORDER_ENV` set to ``1``, an opt-in, a set send-order seed draws the
router's seed too: `router_seed` of the base and that seed, the first 8 bytes
of a SHA-256 over both, so each send-order seed is one draw of the send order
and of the router's ties, the same in every run. Unset or ``0``, or with no
send-order seed (the canonical order), the router's seed is the base, as
before. Any other value is refused.
"""

from __future__ import annotations

import hashlib
import os
import sys

#: ``1`` derives the router LP's seed from the send-order seed (module docstring).
FROM_ORDER_ENV = "COMPASS_ROUTER_SEED_FROM_ORDER"
#: The client's send-order seed (compass_harness.traffic_lp.SEND_ORDER_SEED_ENV).
SEND_ORDER_SEED_ENV = "COMPASS_HARNESS_SEND_ORDER_SEED"


def from_order(environ=None) -> bool:
    """Whether `FROM_ORDER_ENV` is on in `environ` (default the process's)."""
    value = (os.environ if environ is None else environ).get(FROM_ORDER_ENV) or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{FROM_ORDER_ENV}={value!r} is not 0 or 1")
    return value == "1"


def router_seed(base: int, environ=None) -> int:
    """The router LP's seed for base seed `base` under `environ`: `base`
    unless `FROM_ORDER_ENV` is on and a send-order seed is set, then the first
    8 bytes, big-endian, of SHA-256 of ``router:<base>:<send-order seed>``."""
    env = os.environ if environ is None else environ
    if base < 0 or base >= 2**64:
        raise ValueError(f"router seed {base} is not an unsigned 64-bit integer")
    order = env.get(SEND_ORDER_SEED_ENV) or None
    if not from_order(env) or order is None:
        return base
    digest = hashlib.sha256(f"router:{base}:{order}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def main(argv=None) -> int:
    """``python3 -m compass.tools.drive.router_seed BASE``: print the router
    LP's seed for BASE under this environment; exit 2 on a bad switch or base."""
    args = sys.argv[1:] if argv is None else argv
    try:
        (base,) = args
        print(router_seed(int(base)))
    except ValueError as e:
        print(f"router_seed: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
