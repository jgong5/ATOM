# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Step feature providers: what one engine's model, of one architecture, does
on a step beyond its batch, recorded on a real step and predicted on a
simulated one.

A provider declares its `features`. A recording runner `install`s it before
its first step, writes what it `recorded` into the host key's graph sets
(under `GRAPHS` in the key's ``engine``) and stamps each step's `observe` as
the step's ``launch``; a simulated step's are its `predict` from its
`BatchView` and those graph sets. Its other calls answer what a step's labels
and its cost backend ask of the engine: the micro-batches its ranks' lines
`split` a step into, and the route a step takes under a routing plan
(`routing` of the graph sets, `routed` for a plan, `route` of a view,
`route_of` a step's recorded features), and a trace run's drafter busy
time less the profiler's floor (`floored`).

Each engine's providers live in its adapter, `compass.engines.<engine>.features`,
keyed there by architecture; an engine without one, and the default, declare
nothing.
"""

from __future__ import annotations

import importlib

#: The key of a host key's ``engine`` holding the graph sets its record names.
GRAPHS = "launch_graphs"


class FeatureProvider:
    """A provider that declares nothing and routes nothing."""

    features: tuple[str, ...] = ()
    #: The routes a plan may take a step on.
    routes: tuple[str, ...] = ()

    def install(self, runner) -> None:
        """Before a recorded run's first step: watch the path its steps take."""

    def recorded(self, runner) -> dict:
        """The graph sets the record names for the run, once it captured them."""
        return {}

    def observe(self, runner) -> dict[str, float]:
        """On a real step, after it ran: the features of the path it took."""
        return {}

    def predict(self, view, graphs) -> dict[str, float]:
        """On a simulated step: its features, from its view and the graph sets."""
        return {}

    def split(self, lines):
        """The two micro-batches the ranks' record lines of one step split it
        into, each rank's rows of each, or None where the step runs whole."""
        return

    def routing(self, graphs):
        """The routing plan the graph sets `graphs` state, or None."""
        return

    def routed(self, plan) -> FeatureProvider:
        """This provider routing its steps under `plan` (`routing`'s)."""
        return self

    def route(self, view):
        """The route this provider's plan takes `view` on, its target's and its
        draft's, or None where it states none."""
        return

    def route_of(self, launch):
        """The route a recorded step's features (`observe`'s) state, or None."""
        return

    def floored(self, record, floor) -> list[dict]:
        """Per line of a trace run's `record`, each drafter part's busy time
        less its kernels' known terms under `floor` (`Floor.term`)."""
        raise ValueError(
            f"{record}: this engine reads no trace run's drafter busy time, so "
            "the profiler's floor takes nothing off its records"
        )


def _adapter(engine: str):
    name = f"compass.engines.{engine}.features"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as missing:
        # No such engine package, or one without an adapter; not a failing import.
        if missing.name not in (name, name.rpartition(".")[0]):
            raise
        return None


def provider(engine: str, architecture: str | None = None) -> FeatureProvider:
    """`engine`'s provider for models of `architecture`: its adapter's, else
    one that declares nothing."""
    module = _adapter(engine)
    return FeatureProvider() if module is None else module.provider(architecture)


def stated(engine: str, key, long_tokens: int | None = None):
    """(the provider, the graph sets) a host key `key` of `engine` states:
    its adapter's `stated`, else (one that declares nothing, None)."""
    module = _adapter(engine)
    return (
        (FeatureProvider(), None) if module is None else module.stated(key, long_tokens)
    )
