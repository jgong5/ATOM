# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What a KV transfer costs, and when it is therefore released.

One transfer is priced as `latency + bytes / bandwidth`, and the three terms
come from three different places on purpose.

**The bytes are exact.** A transfer moves a whole number of paged blocks, and
what one block costs is the entry of the paged class the engine's runner
planned its pool with, not a measurement -- so the byte count carries no error
at all and nothing here re-derives a KV layout. A model whose transfer also
carries the request's state slot moves one planned slot beside its blocks, and
one that stages its compressor state for prefill-decode moves that staging row
in a second write, which pays the latency again.

**The bandwidth is a spec peak, and it is spent at the derate the spec
declares.** A datasheet number spent as an achievable one would make every
transfer faster than any wire has ever been. The schema obliges a derate
wherever a peak appears and refuses a document that omits one, so this module
reads both and multiplies; it re-checks nothing.

**The latency and the bandwidth are named per side of the node boundary**, and
the caller says which side it is on. There is no default and no fall back to
the other side: a transfer between two nodes priced on the intra-node link is
wrong by roughly an order of magnitude and would look entirely plausible.

The numbers are as good as the document they came from. A spec's provenance
says per value whether it came from a datasheet, was assumed or was probed. A
probed RDMA link is
`compass/cost/networks/ionic-400g.json`, measured on the rails between
two MI355X nodes; its provenance names the bench and the run.

It charges the same duration to both ends of the same wire. A push and a pull
of the same blocks cost the same here, which is a claim about the fabric being
symmetric that this model cannot check.

Writes on one `Link` move one at a time, in arrival order. A link's first
write that moves bytes also pays the link's one-off setup, when the spec
declares one; a write that moves no block and no slot makes no transfer call
and pays none. Writes on different links do not contend, even where real ones
share a rail or a NIC, so writes that fan in on one are each priced at a lone
writer's rate, unless the engine's adapter shares the NIC's bandwidth the link
states (`nic_bandwidth_bytes_per_s`, opt-in) among them.

Nothing here imports a tensor library, a device runtime or the engine.
"""

from __future__ import annotations

import dataclasses
import enum
import math
from dataclasses import dataclass

from compass.cost.json_file import finite


class Scope(enum.Enum):
    """Which side of the node boundary a transfer crosses.

    The spec carries a latency and a bandwidth for each, and they differ by
    enough that picking the wrong one is not a small error.
    """

    INTRA_NODE = "intra_node"
    INTER_NODE = "inter_node"


#: The link fields of `ServeModel`, every one stated or none (opt-in).
SERVE_FIELDS = (
    "serve_chunk_bytes",
    "serve_call_bandwidth_bytes_per_s",
    "serve_call_s",
    "serve_gather_s",
    "serve_gather_one_s",
    "serve_stagger_s",
    "serve_device_wait",
)


@dataclass(frozen=True, slots=True)
class ServeModel:
    """How a prefill stage serves its share of one transfer under load: the
    link's ``serve_*`` fields (opt-in), fitted on a recorded run's KV writes.

    Each pipeline stage writes its own layers' KV, one write a decode rank
    (`writes`, decode's TP: TP1 prefill landing on TP4 decode), as Mooncake's
    stage workers do. A write moves its bytes in calls of `chunk_bytes`, each
    gathered on the stage's device before its RDMA call. A call asked at `e`
    is gathered once the stage's device has run `device_wait` of the work its
    host had enqueued by then (`DeviceQueue.reached`), then moves its bytes at
    `call_bandwidth_bytes_per_s`, `call_s` after; the next is asked as it
    ends. A write's first call waits `gather_s + gather_one_s / calls` more,
    and write ``j`` of a transfer is asked ``j x stagger_s / calls`` after the
    first. On MiniMax-M3.1's CAL record (#3720) a write of one call waited
    ~11 ms before its first RDMA post and one of 25 or more ~2.5 ms, a
    stage's single-call writes started ~1.4 ms apart, the calls moved 8 MiB
    each at ~8-11 GB/s, and under load a write's calls came in bursts at its
    stage's forwards' device ends: at c120, transfers over 2 GB took 1.05 s at
    p50 where a lone write's rate prices ~0.15 s.
    """

    chunk_bytes: int
    call_bandwidth_bytes_per_s: float
    call_s: float
    gather_s: float
    gather_one_s: float
    stagger_s: float
    device_wait: float
    writes: int = 1

    def __post_init__(self) -> None:
        if self.chunk_bytes < 1 or self.writes < 1:
            raise ValueError(
                f"a serve model moves calls of {self.chunk_bytes} bytes over "
                f"{self.writes} writes; both must be at least 1"
            )
        if self.call_bandwidth_bytes_per_s <= 0:
            raise ValueError("serve_call_bandwidth_bytes_per_s must be positive")
        if min(self.call_s, self.gather_s, self.gather_one_s, self.stagger_s) < 0:
            raise ValueError("a serve model's seconds must not be negative")
        if not 0.0 <= self.device_wait <= 1.0:
            raise ValueError(
                f"serve_device_wait is a fraction of the device's backlog, got "
                f"{self.device_wait}"
            )

    @classmethod
    def from_spec(cls, spec, scope: Scope) -> ServeModel | None:
        """The *scope* link's serve model, None where it states no
        ``serve_*`` field; refused where it states some and not all."""
        link = f"interconnect.{scope.value}"
        got = {f: spec.values.get(f"{link}.{f}") for f in SERVE_FIELDS}
        if all(v is None for v in got.values()):
            return None
        if missing := [f for f, v in got.items() if v is None]:
            raise ValueError(
                f"the {scope.value} link states some serve fields and not "
                f"{', '.join(missing)}: a stage's serving is priced from all of them"
            )
        # `int` takes no infinity, so the chunk must be finite as stated.
        stated = [f for f in got if isinstance(got[f], int) or f == "serve_chunk_bytes"]
        if past := [f for f in stated if not finite(got[f])]:
            raise ValueError(
                f"the {scope.value} link's {', '.join(past)} must be a number a "
                "float can hold"
            )
        return cls(
            chunk_bytes=int(got["serve_chunk_bytes"]),
            call_bandwidth_bytes_per_s=float(got["serve_call_bandwidth_bytes_per_s"]),
            call_s=float(got["serve_call_s"]),
            gather_s=float(got["serve_gather_s"]),
            gather_one_s=float(got["serve_gather_one_s"]),
            stagger_s=float(got["serve_stagger_s"]),
            device_wait=float(got["serve_device_wait"]),
        )

    def calls(self, nbytes: float) -> int:
        """The calls one write of *nbytes* takes, at least one."""
        return max(1, math.ceil(nbytes / self.chunk_bytes))


@dataclass(frozen=True, slots=True)
class TransferModel:
    """The price of one transfer: a fixed cost, a rate, and a block size.

    `bandwidth_bytes_per_s` is what a transfer actually reaches, not what the
    link is rated at -- `from_spec` applies the derate before it gets here, so
    a model built by hand in a test states an achievable number too.
    `slot_bytes` is the request's state slot, which every transfer moves beside
    its blocks, or after them when `slot_after_blocks`; 0 for a model whose
    transfer carries none. `staging_bytes` is the staging row a second write
    moves once the first completes; 0 for a model that stages nothing.
    """

    latency_s: float
    bandwidth_bytes_per_s: float
    bytes_per_block: int
    setup_s: float = 0.0
    slot_bytes: int = 0
    staging_bytes: int = 0
    slot_after_blocks: bool = False
    #: What the writes into one NIC reach together, 0 when the link states no
    #: NIC: each write is then priced alone on its rank pair's `Link`.
    nic_bandwidth_bytes_per_s: float = 0.0
    #: What the state slot's write attains on its own, 0 when the link states
    #: none: the slot then moves at `bandwidth_bytes_per_s`, as the blocks do.
    #: Mooncake writes a KDA slot as its own phase, after the pages, region by
    #: region (`_execute_block_slot_transfer`), at a rate of its own
    #: (GLM Cell B CAL: 19 GB/s a rank beside the
    #: blocks' 7).
    slot_bandwidth_bytes_per_s: float = 0.0
    #: How a prefill stage serves its writes under load (`ServeModel`), None
    #: when the link states no ``serve_*`` field: each write is then priced on
    #: its rank pair's `Link`, or a shared NIC.
    serve: ServeModel | None = None

    def __post_init__(self) -> None:
        if self.latency_s < 0:
            raise ValueError(f"latency_s must not be negative, got {self.latency_s}")
        if self.setup_s < 0:
            raise ValueError(f"setup_s must not be negative, got {self.setup_s}")
        if self.bandwidth_bytes_per_s <= 0:
            raise ValueError(
                "bandwidth_bytes_per_s must be positive, got "
                f"{self.bandwidth_bytes_per_s}"
            )
        if self.bytes_per_block < 1:
            raise ValueError(
                f"bytes_per_block must be at least 1, got {self.bytes_per_block}"
            )
        if self.slot_bytes < 0:
            raise ValueError(f"slot_bytes must not be negative, got {self.slot_bytes}")
        if self.staging_bytes < 0:
            raise ValueError(
                f"staging_bytes must not be negative, got {self.staging_bytes}"
            )
        if self.nic_bandwidth_bytes_per_s < 0:
            raise ValueError(
                "nic_bandwidth_bytes_per_s must not be negative, got "
                f"{self.nic_bandwidth_bytes_per_s}"
            )
        if self.slot_bandwidth_bytes_per_s < 0:
            raise ValueError(
                "slot_bandwidth_bytes_per_s must not be negative, got "
                f"{self.slot_bandwidth_bytes_per_s}"
            )

    @classmethod
    def from_spec(
        cls,
        spec,
        bytes_per_block: int,
        scope: Scope,
        slot_bytes: int = 0,
        staging_bytes: int = 0,
        slot_after_blocks: bool = False,
    ) -> TransferModel:
        """Price a block of *bytes_per_block*, and a state slot of
        *slot_bytes* and a staging row of *staging_bytes* per transfer, on the
        *scope* link of *spec*.

        The spec refuses a link it does not carry, and refuses a peak
        bandwidth whose derate is missing; both refusals travel out of here
        unchanged, naming the field and the rule that declined it. A link
        that states `nic_bandwidth_bytes_per_s` (an attained rate, not a peak)
        has its writes into one NIC share it; one that does not prices each
        write alone on its pair's link.
        """
        link = f"interconnect.{scope.value}"
        peak = spec.value(f"{link}.link_bandwidth_bytes_per_s")
        derate = spec.value(f"{link}.derate")
        model = cls(
            latency_s=spec.value(f"{link}.link_latency_s"),
            bandwidth_bytes_per_s=peak * derate,
            bytes_per_block=bytes_per_block,
            setup_s=spec.values.get(f"{link}.link_setup_s", 0.0),
            slot_bytes=slot_bytes,
            staging_bytes=staging_bytes,
            slot_after_blocks=slot_after_blocks,
            nic_bandwidth_bytes_per_s=spec.values.get(
                f"{link}.nic_bandwidth_bytes_per_s", 0.0
            ),
            slot_bandwidth_bytes_per_s=spec.values.get(
                f"{link}.slot_bandwidth_bytes_per_s", 0.0
            ),
        )
        serve = ServeModel.from_spec(spec, scope)
        return model if serve is None else dataclasses.replace(model, serve=serve)

    def bytes_moved(self, blocks: int) -> int:
        """The bytes a transfer of *blocks* moves: its blocks, the state slot
        and the staging row."""
        return blocks * self.bytes_per_block + self.slot_bytes + self.staging_bytes

    def move_s(self, blocks: int) -> float:
        """The seconds the bytes of a transfer of *blocks* hold the link: all of
        them at `bandwidth_bytes_per_s`, or, with `slot_bandwidth_bytes_per_s`
        stated, the slot's at that rate and the rest at the link's."""
        moved = self.bytes_moved(blocks)
        if not self.slot_bandwidth_bytes_per_s or not self.slot_bytes:
            return moved / self.bandwidth_bytes_per_s
        rest = moved - self.slot_bytes
        return (
            rest / self.bandwidth_bytes_per_s
            + self.slot_bytes / self.slot_bandwidth_bytes_per_s
        )

    def writes(self, blocks: int) -> int:
        """The writes a transfer of *blocks* takes, each paying the latency:
        the blocks, with the slot unless it follows them, then the staging row
        and a slot that follows the blocks. A write with no bytes is not
        posted, and a transfer that moves no byte still takes one."""
        after = self.staging_bytes + (self.slot_bytes if self.slot_after_blocks else 0)
        return max(1, (self.bytes_moved(blocks) > after) + (after > 0))

    def duration_s(self, blocks: int) -> float:
        """How long *blocks* take on this link.

        Zero blocks is a real case -- a consumer whose prefix cache already
        holds the whole prompt still has a transfer to complete -- and it
        costs the latency, because the two ends still have to say so, and
        the state slot, which no prefix cache holds.
        """
        if blocks < 0:
            raise ValueError(
                f"a transfer of {blocks} blocks is not a transfer; a block "
                "count below zero means the computed-block count exceeded the "
                "allocation, which would price a transfer that finishes "
                "before it starts"
            )
        return self.writes(blocks) * self.latency_s + self.move_s(blocks)

    def release_at(self, issue_time_s: float, blocks: int) -> float:
        """The time this transfer may be reported finished, and not before."""
        return issue_time_s + self.duration_s(blocks)


class Link:
    """The writes on one link, moved one at a time in arrival order.

    A write arriving at `a` starts once the writes before it have moved their
    bytes, holds the link for `bytes / bandwidth`, and completes the latency
    after its last byte. Its completion is fixed when it arrives, so two
    holders fed the same arrivals in the same order compute the same times. A
    write alone on the link completes at `a + duration_s(blocks)`, and the
    link's first write that moves bytes starts `setup_s` after it would
    otherwise. A transfer whose staging row or slot follows in a second write
    holds the link until it has moved, the first write's latency included.
    """

    def __init__(self, model: TransferModel) -> None:
        self._model = model
        # A chunked prefill's middle reads move its blocks alone: the slot and
        # the staging row go with its last (`ChunkedSend`).
        self._bare = dataclasses.replace(model, slot_bytes=0, staging_bytes=0)
        self._last = -math.inf  # the latest arrival
        self._free = -math.inf  # when the link has moved every byte so far
        self._set_up = False  # whether a write that moves bytes has paid setup_s
        # The last write's (start, when its bytes have moved, bytes moved):
        # the interval its bytes cross the wire over (`copy_contention`).
        self.moving = None

    @property
    def last(self) -> float:
        """The latest arrival so far: a write may not arrive before it."""
        return self._last

    def start(self, a: float, blocks: int, *, bare: bool = False) -> float:
        """A write of `blocks` arrives at `a`; when it completes. With `bare`,
        it moves the blocks alone, no slot or staging row."""
        if a < self._last:
            raise ValueError(
                f"a write arrives at {a}, before one that arrived at "
                f"{self._last}; a link takes its writes in time order"
            )
        self._last = a
        model = self._bare if bare else self._model
        start = max(a, self._free)
        moved = model.bytes_moved(blocks)
        if moved > 0 and not self._set_up:
            self._set_up = True
            start += model.setup_s
        done = start + model.duration_s(blocks)
        # A second write leaves when the first write completes.
        gap = (model.writes(blocks) - 1) * model.latency_s
        self._free = start + gap + model.move_s(blocks)
        self.moving = (start, self._free, moved)
        return done
