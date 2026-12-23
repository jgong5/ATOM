# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What a cost backend's builder may read of the engine it prices.

The engine's adapter fills a `Deployment` from its own config; a builder
(`registry.BUILDERS`) reads these fields and never the config. A field a
site's builders do not read keeps its default.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from compass.cost.features import FeatureProvider


@dataclasses.dataclass(frozen=True)
class Deployment:
    """The engine facts a builder reads.

    - `machine`: the machine spec the steps run on.
    - `tp`, `pp`: the tensor- and pipeline-parallel widths; `stage`, the
      pipeline stage's rank, or None where the site prices a law as it is
      given rather than as a stage reads it.
    - `dp`: the data-parallel width; `dp_attention`, whether attention is
      data-parallel, under which a rank runs at TP 1 in a group of `dp`.
    - `ep`: the expert-parallel width the MoE resolves.
    - `modules`: the walked `Module` list, or a callable that walks it when
      the roofline prices its first step; `hidden`, the hidden size a stage
      all-gathers; `stack_layers` and `stage_share`, the stage's span of the
      stack and its share of the stack's layers, then of its paged layers.
    - `drafts` and `block_drafter`: the drafter's draft width and whether it
      is a block drafter.
    - `side`: the P/D side, ``"P"`` or ``"D"``, None off prefill-decode.
    - `padded`: whether a replayed graph is priced at the rows it pads to.
    - `kv`: the KV cache dtype; `split_send_recv`, whether the expert
      all-to-all sends and receives apart (low latency).
    - `graphs`: the op-graph lookup the store answers; `price_list`, the
      price list the run file names, loaded; `reach`, the reach table it
      holds (`op_work.live_reach`), None for uniform routing.
    - `engine`: the engine config a step grid bundle is keyed by; `eager`,
      whether the engine runs eagerly; `bounds`, its scheduler bounds;
      `conditions`, the readings this run takes under an engine config.
    - `grid_digest`: the digest a graded run's summary records for the step
      grid bundle it priced with, which is then read back at it and checked
      against nothing here; None for a run, whose bundle is checked.
    - `features`: the engine's step feature provider for the model, which
      routes a step under the deployment's plan (`FeatureProvider.route`).
    """

    machine: Any = None
    tp: int = 1
    pp: int = 1
    stage: int | None = None
    dp: int = 1
    dp_attention: bool = False
    ep: int = 1
    modules: Sequence | Callable[[], Sequence] = ()
    hidden: int = 0
    stack_layers: int = 0
    stage_share: tuple[float, float] | None = None
    drafts: int = 0
    block_drafter: bool = False
    side: str | None = None
    padded: bool = True
    kv: str | None = None
    split_send_recv: bool = False
    graphs: Callable | None = None
    price_list: Any = None
    reach: Mapping | None = None
    engine: Mapping = dataclasses.field(default_factory=dict)
    eager: bool = False
    bounds: Mapping[str, int] = dataclasses.field(default_factory=dict)
    conditions: Callable | None = None
    grid_digest: str | None = None
    features: FeatureProvider = dataclasses.field(default_factory=FeatureProvider)
