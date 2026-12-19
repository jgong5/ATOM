# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Each engine's adapter: `compass.engines.<engine>`, whose `ADAPTER` is an
`EngineAdapter`."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from compass.core.clock.channels import ChannelTable
    from compass.cost.features import FeatureProvider
    from compass.cost.shape import BatchView
    from compass.cost.work import Module


@dataclass(frozen=True)
class EngineAdapter:
    """What Compass reads of one engine; an adapter missing a part refuses to
    construct.

    - `topology`: a run file -> its LPs' channel table and their members.
    - `clock_modules`: each module whose clock reads, sockets and event loop
      `compass.core.hooks.install` rebinds -> the globals it rebinds there.
    - `install`: replaces the engine's model runner: its model built on the
      meta device, its KV sizing read from the run's readings, each forward
      shaped as the engine's and charged the cost backend's seconds.
    - `project`: a scheduled batch -> its `BatchView`, one row a request.
    - `walk`: a model built on the meta device -> the `Module`s it prices.
    - `features`: a model architecture -> its step feature provider; any other
      takes the default, which declares none.
    - `metrics`: the sampler of the engine's metric series, or None.
    - `kv_connector`: the module of its KV connector, or None.
    """

    name: str
    topology: Callable[[dict], tuple[ChannelTable, dict | None]]
    clock_modules: Mapping[str, tuple[str, ...]]
    install: Callable[..., None]
    project: Callable[..., BatchView]
    walk: Callable[..., list[Module]]
    features: Mapping[str, FeatureProvider]
    metrics: Callable | None = None
    kv_connector: str | None = None


def adapter(name: str) -> EngineAdapter:
    """Engine `name`'s adapter, `compass.engines.<name>.ADAPTER`."""
    return importlib.import_module(f"{__name__}.{name}").ADAPTER


def topology(run: dict):
    """The channel table of every LP of the run `run` describes, and the
    members of its LPs: the `topology` of the adapter of the engine the run
    file's ``engine`` names, ATOM's where it names none. Only that adapter's
    `topology` module is imported, so a process holding no engine reads it."""
    engine = run.get("engine", "atom")
    return importlib.import_module(f"{__name__}.{engine}.topology").topology(run)
