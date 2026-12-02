# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated P/D frontend's side of ATOM's early handoff (#3773 + #3976).

ATOM's API server offers early handoff, and a decode accepts it, only through
a connector literally named ``mooncake`` (`_mooncake_connector`), and P's
scheduler connector tells P's front end when to answer over a raw ZMQ IPC
socket with a listener thread (`EarlyAnswerListener`), outside any LP clock.
A simulated server runs Compass's ``compass`` connector, so without this
module it never negotiates, and the run takes the legacy serial relay.

Under a run file that declares early handoff (`PD_EARLY_HANDOFF`), `install`
replaces, in the API server's namespace, once a process:

- `_mooncake_connector`: a ``compass`` connector of the role asked stands in
  for Mooncake's, as it does in the engine, so P offers early handoff when
  ``ATOM_PD_EARLY_HANDOFF`` is on (`_early_handoff_endpoint`) and D declares it
  can receive one (`chunked_receive_capability`). Their other conditions are
  ATOM's own.
- `_mooncake_producer_endpoint`: for a ``compass`` connector, the simulated
  producer's endpoint, whose host and ports name nothing
  (`atom.compass.kv.handoff`), with its engine id, which a decode of several
  prefill deployments sends its write request by.
- `EarlyAnswerListener`: `ClockedEarlyAnswers`, whose answers come on the
  engine's output channel (`atom.compass.kv.connector.EARLY_ANSWER`), each a
  frame the clock releases at its arrival to the output thread, which hands it
  `CoreManager._route_utility_response` (wrapped here): the callback it runs
  posts to the event loop as every output's does, at the frame's job end.

Without the declaration a prefill server whose ``ATOM_PD_EARLY_HANDOFF`` is on
(main's default) logs that the run takes the legacy serial relay instead, and
nothing is replaced: neither side negotiates, so the router never asks.

A prefill server at ``--api-server-count`` above one offers none either, as
ATOM's does: its front-end workers do not learn the DP rank at dispatch
(`RemoteCoreManager.reports_dp_rank`), though a simulated one serves them as
lanes of its one process (`atom.utils.compass_loop.set_api_servers`). A
decode server at any count accepts: its hub serves ``/kv_transfer_info``.
"""

from __future__ import annotations

import functools
import logging
import sys
import threading
from pathlib import Path

logger = logging.getLogger("atom")

#: The marker of a function this module installed.
_INSTALLED = "compass_early_handoff"
#: The one listener of this process, once the API server built it.
_LISTENER: list[ClockedEarlyAnswers] = []


class ClockedEarlyAnswers:
    """`EarlyAnswerListener` on the LP clock: `expect` and `forget` as ATOM's,
    and `deliver`, which the output thread calls with each answer the engine
    sent; `address` is unused, nothing binds."""

    def __init__(self, address: str = "") -> None:
        self.address = address
        self._waiting: dict = {}
        self._lock = threading.Lock()
        _LISTENER[:] = [self]

    def expect(self, transfer_id: str, callback) -> None:
        with self._lock:
            self._waiting[transfer_id] = callback

    def forget(self, transfer_id: str) -> None:
        with self._lock:
            self._waiting.pop(transfer_id, None)

    def deliver(self, transfer_id: str) -> None:
        """Run `transfer_id`'s callback, once; an answer nobody waits for (its
        request ended or its router left) is dropped, as ATOM's listener drops it."""
        with self._lock:
            callback = self._waiting.pop(transfer_id, None)
        if callback is None:
            return
        try:
            callback()
        except Exception:
            logger.exception("P/D early answer for %s failed", transfer_id)


def install(side: str | None, run: dict, frontend_lp: str) -> None:
    """Replace the API server's early-handoff seams for a ``P`` or ``D``
    frontend under a run file that declares early handoff; on a prefill
    frontend without the declaration whose ``ATOM_PD_EARLY_HANDOFF`` is on,
    log that the run takes the legacy relay."""
    from atom.compass import run as compass_run
    from atom.utils import envs

    if side not in ("P", "D"):
        return
    if not compass_run.pd_early_handoff(run):
        if side == "P" and envs.ATOM_PD_EARLY_HANDOFF:
            logger.warning(
                "compass: ATOM_PD_EARLY_HANDOFF is on and the run file does not "
                "declare %s, so this run simulates the legacy serial relay, not "
                "early handoff; build the run file with the prefill side's "
                "ATOM_PD_EARLY_HANDOFF to simulate it",
                compass_run.PD_EARLY_HANDOFF,
            )
        return
    from atom.utils.compass_loop import api_servers

    if side == "P" and api_servers() > 1:
        logger.warning(
            "compass: a prefill server at --api-server-count %d offers no early "
            "handoff, as ATOM's front-end workers do not learn the DP rank at "
            "dispatch; this run takes the legacy serial relay",
            api_servers(),
        )
        return
    modules = _api_servers()
    if not modules:
        raise RuntimeError(
            "the run file declares P/D early handoff, and no API server module is "
            "loaded in this frontend to offer or accept it"
        )
    engine = frontend_lp.replace("frontend", "engine", 1)
    for module in modules:
        _replace(module, "_mooncake_connector", _connector)
        _replace(module, "_mooncake_producer_endpoint", lambda f: _endpoint(f, engine))
        if not getattr(module.EarlyAnswerListener, _INSTALLED, False):
            module.EarlyAnswerListener = ClockedEarlyAnswers
            setattr(ClockedEarlyAnswers, _INSTALLED, True)
    if side == "P":
        from atom.model_engine.engine_core_mgr import CoreManager

        _replace(CoreManager, "_route_utility_response", _routing)


def _api_servers() -> list:
    """Every loaded module that is ATOM's API server: `__main__` under
    ``python -m``, or the package module where it was imported."""
    import atom

    path = (
        Path(atom.__file__).parent / "entrypoints" / "openai" / "api_server.py"
    ).resolve()
    found = []
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file and Path(file).resolve() == path and module not in found:
            found.append(module)
    return found


def _replace(owner, name: str, make) -> None:
    current = getattr(owner, name)
    if getattr(current, _INSTALLED, False):
        return
    new = make(current)
    new.__wrapped__ = current
    setattr(new, _INSTALLED, True)
    setattr(owner, name, new)


def _connector(original):
    """ATOM's `_mooncake_connector`, taking a ``compass`` connector of `role`
    where it finds no Mooncake one."""
    from atom.kv_transfer.disaggregation.pd_producer import iter_connector_configs

    @functools.wraps(original)
    def connector(cfg, role: str):
        found = original(cfg, role)
        if found is not None:
            return found
        for sub, _ in iter_connector_configs(cfg.kv_transfer_config or {}):
            if (
                sub.get("kv_connector") == "compass"
                and sub.get("kv_role", "kv_producer") == role
            ):
                return sub
        return None

    return connector


def _endpoint(original, engine_lp: str):
    """ATOM's `_mooncake_producer_endpoint`, for a ``compass`` connector the
    simulated producer's: no host, no port, its engine id."""
    from atom.compass.kv.connector import engine_id
    from atom.compass.kv.handoff import SIMULATED_PORT

    @functools.wraps(original)
    def endpoint(cfg, sub):
        if sub.get("kv_connector") != "compass":
            return original(cfg, sub)
        eid = engine_id(engine_lp)
        return {
            "remote_host": f"{eid}.invalid",
            "remote_handshake_port": SIMULATED_PORT,
            "remote_pp_size": cfg.pipeline_parallel_size,
            "block_size": cfg.kv_cache_block_size,
            "dcp_size": cfg.decode_context_parallel_size,
            "remote_engine_id": eid,
        }

    return endpoint


def _routing(original):
    """`CoreManager._route_utility_response`, handing an early answer
    (`atom.compass.kv.connector.EARLY_ANSWER`) to the listener."""
    from atom.compass.kv.connector import EARLY_ANSWER

    @functools.wraps(original)
    def route(self, dp_rank: int, data):
        if isinstance(data, dict) and EARLY_ANSWER in data:
            # On the output thread, which every request of the rank waits on:
            # nothing here may end it.
            if _LISTENER:
                _LISTENER[0].deliver(data[EARLY_ANSWER])
            else:
                logger.error(
                    "compass: an early answer for %s reached a frontend that "
                    "never asked for one",
                    data[EARLY_ANSWER],
                )
            return
        return original(self, dp_rank, data)

    return route
