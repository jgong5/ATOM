# SPDX-License-Identifier: MIT
"""Bytes through shared NICs and Store owners, on any xPyD layout (#752).

Two opt-in terms price what a deployment's *placement* does to its bytes, with
parameters from CAL-side benches only (`PARAMS_FILE`, run b12_1130_1830) and
the placement from the deployment's own layout (the run file's ``fabric``
entry, `Topology`). Both live in one LP, ``fabric``, since no engine process
sees every byte that shares a NIC: two DP ranks of one engine are one LP and
cannot message each other.

**The link (``nic_model``, `NIC_ENV`).** Every P->D write decode posts is also
posted to LP ``fabric`` (``engine-D<k>->fabric:kv#dp<r>``, at the write's
arrival, the write request's own lookahead). The LP moves every write in the
run at once, each at

    rate = min(solo(path class), cap_r / n_r for each resource r it uses)

-- processor sharing per resource, the shares not given back -- and answers
decode at the write's last byte plus its tail (``writes x link latency``)
plus the notify, the same ``c + notify`` decode is ready at today. A write's
resources follow the code: it leaves its prefill GPU through the NIC
`Topology.write_path` names (the destination's rail under Mooncake's matched
rails, DSv4.1; the GPU's own NIC otherwise, M3.1) and lands on the decode
GPU's own NIC: that NIC's TX and the far NIC's RX, the loopback cap when both
are one NIC, the cross-NUMA cap when the GPU sits on the other NUMA node, the
sending engine's share of that NIC, its queue pair to the decode rank, and its
GPU. The solo rate of each path class is the bench's ratio to the CAL's own
class (cross-NUMA matched rail) times the run's link bandwidth, so a lone
write on the CAL's path is the CAL link exactly (1.3 ms + B / 8.2 GB/s for
g08-gpuwrite-w1). Prefill frees its blocks on its own writes alone, moved by
the same rule in its own engine: never later than decode learns of them.

**The Store (``store_owner_model``, `STORE_ENV`).** Each Store load window
(one rank's ``batch_get_into`` of `m` chunks) is posted to LP ``fabric``
(``engine-P<k>->fabric:get#dp<r>``) as its lane starts it. Its chunks sit on
the pool's owners as Mooncake's random allocation put them (`owner_of`: uniform
over the pool's segments, keyed by the chunk's key, so a put and every later
get agree). The window is

    W = a + max over owners o of (bytes_o / rate_o)

each owner's bytes moving at the processor-sharing share of that owner's TX
(42.6 GB/s; ``mixed_tx`` less the P->D egress the NIC model, or decode's own
links, put on the same NIC TX), capped by the requester-owner pair's cap at
its live loaders (21.3 / 28.0 / 30.6 / 30.7 GB/s at 1 / 2 / 4 / 8) and the
requester NIC's RX share. Every Store rate is divided, and ``a`` multiplied,
by ``cal_scale``, the CAL record's get time over the bench's at the CAL anchor
condition (0.0338 / 0.0210 ms a chunk), so windows overlap as the simulated
loads do. The load's extra time is ``W - W_cf``, `W_cf` the same window with
only its own P instance's windows, all on one owner of the CAL's (no egress,
42.6 GB/s): one P instance on one dedicated owner is the CAL, where the
extra is 0. A topology where that holds for every pool (`store_engaged`)
posts nothing at all, so the CAL entry's sims stay byte-identical.

**Early handoff** (ATOM #3773 + #3976, the run file's ``pd_early_handoff``,
the NIC model on). Prefill's NIC writes each chunk of a prompt once decode's
write request has reached prefill and the forward that computed it has
returned, so the two ends' information meets here: decode posts its write
request (``early``, on ``kv#dp<r>`` at its arrival ``a``, as it posts a whole
write) and each prefill rank posts the pages each forward completed and each
request's end and handoff (``pub`` / ``end``, on
``engine-P<k>->fabric:pub#dp<r>`` at the forward's return or ``r`` plus that
channel's lookahead). Each chunk is a flow from the later of the two
messages, which is the one being taken, so it never starts behind the
engine; the pages published before ``a`` go in one flow at ``a``, and the
last flow, from the end's arrival, carries the rest with the state slot and
staging row and pays the write tail. Decode is answered ``(key, done,
handoff, transfer id)`` and prefill ``(transfer id, done)``, ``done`` no
earlier than the end's arrival; a prefill that aborted answers decode
``(key, None, None, transfer id)`` at once.

Nothing here imports torch or the engine; zmq is imported where a socket is
made.
"""

from __future__ import annotations

import bisect
import hashlib
import heapq
import json
import logging
import math
import os
import pickle
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

#: The run-file key of the entry; `deploy.sh run` writes it when a switch is on.
ENTRY = "fabric"
#: The switches, read where the run file is built and frozen into the entry,
#: so every process, the authority's included, reads one channel table.
NIC_ENV = "COMPASS_NIC_MODEL"
STORE_ENV = "COMPASS_STORE_OWNER_MODEL"
#: The deployment's topology file (`Topology`), and the parameter file, by
#: default `PARAMS_FILE`.
TOPOLOGY_ENV = "COMPASS_TOPOLOGY"
#: An identity check: the Store owner model's LP path even where the topology
#: lets it move nothing (one P on one owner off the P->D NICs, the CAL), so a
#: run shows the posts, deferred lanes and answers keep its steps.
STORE_FORCE_ENV = "COMPASS_STORE_OWNER_MODEL_FORCE"
PARAMS_ENV = "COMPASS_FABRIC_PARAMS"
PARAMS_FILE = Path(__file__).parents[1] / "networks" / "pit2-mi355x-fabric-b12.json"
#: The file in the run's out_dir naming the endpoint LP fabric serves at.
ENDPOINT_FILE = "fabric_endpoint.txt"
ENDPOINT_WAIT_S, ENDPOINT_LOOK_S = 300.0, 0.05
#: The LP's name, and what it hands in.
LP_NAME = "fabric"
COUNTS = ("writes", "write_flows", "gets", "get_subflows", "egress_posts")
#: Path classes of a write, by where its prefill GPU sits against the NIC it
#: leaves through.
CLASSES = ("own_nic", "same_numa", "cross_numa")
#: Link caps a write meets (`Params.link_caps`).
LINK_CAPS = (
    "nic_tx",
    "nic_rx",
    "nic_loopback",
    "cross_numa_nic",
    "engine_nic",
    "qp_pair",
    "gpu_source",
)
#: A Store owner's get capacity never drops below this share of its TX, so a
#: NIC that egress fills still moves its gets, slowly. It never binds on the
#: bench's caps: writes leave a NIC at 34.2 GB/s at most, mixed_tx less that
#: is 3.8 GB/s, about 9% of the owner's 42.6.
OWNER_FLOOR = 0.01


class FabricRefusal(ValueError):
    """A topology, parameter file or run the fabric terms cannot price."""


def switch_on(name: str, environ=None) -> bool:
    """Whether the switch `name` is set to 1."""
    value = (environ if environ is not None else os.environ).get(name, "")
    if value not in ("", "0", "1"):
        raise FabricRefusal(f"{name} is {value!r}: set it to 1, or 0 or unset for off")
    return value == "1"


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Params:
    """The bench-fitted constants: the link's path-class ratios and caps, and
    the Store's owner, pair and requester caps and each model's window."""

    solo_ratio: dict
    link_caps: dict
    owner_tx: float
    mixed_tx: float
    requester_rx: float
    pair_by_loaders: tuple  # ((loaders, bytes/s), ...), ascending
    models: dict
    name: str = ""

    @classmethod
    def from_mapping(cls, doc: dict) -> Params:
        try:
            link, store = doc["link"], doc["store"]
            ratio = {c: float(link["solo_ratio"][c]) for c in CLASSES}
            caps = {c: float(link["caps_bytes_per_s"][c]) for c in LINK_CAPS}
            pairs = tuple(
                sorted(
                    (int(k), float(v))
                    for k, v in store["pair_bytes_per_s_by_loaders"].items()
                )
            )
            params = cls(
                solo_ratio=ratio,
                link_caps=caps,
                owner_tx=float(store["owner_tx_bytes_per_s"]),
                mixed_tx=float(store["mixed_tx_bytes_per_s"]),
                requester_rx=float(store["requester_rx_bytes_per_s"]),
                pair_by_loaders=pairs,
                models=dict(store["models"]),
                name=doc.get("name", ""),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise FabricRefusal(
                f"fabric parameter file: missing or malformed {e}"
            ) from e
        bad = [k for k, v in {**ratio, **caps}.items() if not v > 0]
        if bad or not (
            params.owner_tx > 0 and params.mixed_tx > 0 and params.requester_rx > 0
        ):
            raise FabricRefusal(
                f"fabric parameter file: non-positive {bad or 'Store cap'}"
            )
        if not pairs or any(v <= 0 for _, v in pairs):
            raise FabricRefusal(
                "fabric parameter file: pair caps by loaders must be positive"
            )
        return params

    def pair_cap(self, loaders: int) -> float:
        """The requester-owner pair's cap at `loaders` live loaders: the bench's
        points, linear between them, flat past either end."""
        pts = self.pair_by_loaders
        ks = [k for k, _ in pts]
        if loaders <= ks[0]:
            return pts[0][1]
        if loaders >= ks[-1]:
            return pts[-1][1]
        i = bisect.bisect_left(ks, loaders)
        (k0, v0), (k1, v1) = pts[i - 1], pts[i]
        return v0 + (v1 - v0) * (loaders - k0) / (k1 - k0)

    def store_model(self, name: str, chunk_bytes: int) -> dict:
        """The Store window of model `name`, refused unless it states one for
        the run's chunk."""
        m = self.models.get(name)
        if m is None:
            raise FabricRefusal(
                f"the fabric parameters state no Store model {name!r} "
                f"(they state {sorted(self.models)})"
            )
        if int(m["chunk_bytes"]) != int(chunk_bytes):
            raise FabricRefusal(
                f"Store model {name!r} was benched at {m['chunk_bytes']} B chunks and "
                f"the run's Store entry moves {chunk_bytes} B"
            )
        for k in ("window_fixed_s", "window_per_chunk_s", "cal_scale"):
            if not float(m[k]) > 0:
                raise FabricRefusal(f"Store model {name!r}: {k} must be positive")
        return m


def load_params(path=None) -> tuple[Params, dict]:
    """The parameter file at `path` (by default `PARAMS_ENV`, else
    `PARAMS_FILE`), parsed, and its document."""
    path = Path(path or os.environ.get(PARAMS_ENV) or PARAMS_FILE)
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise FabricRefusal(f"fabric parameter file {path}: {e}") from e
    return Params.from_mapping(doc), doc


# --------------------------------------------------------------------------
# Topology
# --------------------------------------------------------------------------

#: Node kinds a topology may name instead of listing a node's GPUs and NICs.
#: pit2-p03: GPU N and rdmaN share a PCIe switch; 0-3 NUMA 0, 4-7 NUMA 1
#: (`env_cellb.sh` layout notes; topo.py checks it on every record node).
NODE_KINDS = {
    "pit2-mi355x": {
        "gpus": {str(g): {"nic": f"rdma{g}", "numa": g // 4} for g in range(8)},
        "nics": {f"rdma{g}": {"numa": g // 4} for g in range(8)},
    }
}
WRITE_NIC_RULES = ("matched_rail", "own_nic")


def instance_of(lp: str) -> tuple[str, int | None]:
    """The topology instance an engine LP is, and its pipeline stage:
    ``engine-P1`` -> (``P1``, None), ``engine-P-pp2`` -> (``P``, 2)."""
    name = lp.removeprefix("engine-")
    base, _, stage = name.partition("-pp")
    return base, (int(stage) if stage else None)


@dataclass
class Topology:
    """Where each instance's ranks sit and which NICs their bytes leave by.

    Built from the run file's ``fabric.topology`` mapping, the deployment's
    layout (``env_cellb.sh`` / the record kit's placement), never from fits:

    - ``nodes``: name -> ``{"kind": <NODE_KINDS key>}`` or explicit
      ``{"gpus": {"<gpu>": {"nic", "numa"}}, "nics": {"<nic>": {"numa"}}}``;
    - ``instances``: ``P``/``D`` or ``P<k>``/``D<k>`` (the engine LPs' names
      less ``engine-``) -> ``{"node", "gpus"}``, ``gpus[r]`` the GPU of DP
      rank `r` (or pipeline stage `r` of a pipelined prefill), and optional
      ``requester_nics`` (the Store client's NIC by rank; default each GPU's
      own, as ``rdma_nic`` picks it);
    - ``write_nic``: ``matched_rail`` (Mooncake's matched rails: a write
      leaves through the prefill node's NIC on the destination's rail) or
      ``own_nic`` (the prefill GPU's own);
    - ``store``: ``{"model", "pools": [{"owners": [{"node", "nic"}],
      "requesters": [instance, ...]}]}``.
    """

    nodes: dict
    instances: dict
    write_nic: str
    store: dict | None = None
    name: str = ""

    @classmethod
    def from_mapping(cls, doc: dict) -> Topology:
        if not isinstance(doc, dict):
            raise FabricRefusal(f"the fabric topology is {doc!r}, not a mapping")
        missing = [k for k in ("nodes", "instances", "write_nic") if k not in doc]
        if missing:
            raise FabricRefusal(
                f"the fabric topology states no {', '.join(missing)}: the GPU->NIC->NUMA "
                "map, each instance's placement and the write NIC rule come from the "
                "deployment's layout"
            )
        nodes = {}
        for name, node in doc["nodes"].items():
            if "kind" in node:
                if node["kind"] not in NODE_KINDS:
                    raise FabricRefusal(f"node {name}: unknown kind {node['kind']!r}")
                node = {
                    **NODE_KINDS[node["kind"]],
                    **{k: v for k, v in node.items() if k != "kind"},
                }
            if not ("gpus" in node and "nics" in node):
                raise FabricRefusal(f"node {name} states no gpus and nics map")
            nodes[name] = node
        if doc["write_nic"] not in WRITE_NIC_RULES:
            raise FabricRefusal(
                f"write_nic is {doc['write_nic']!r}, not one of {WRITE_NIC_RULES}"
            )
        top = cls(
            nodes,
            dict(doc["instances"]),
            doc["write_nic"],
            doc.get("store"),
            doc.get("name", ""),
        )
        for inst, place in top.instances.items():
            if place.get("node") not in nodes:
                raise FabricRefusal(
                    f"instance {inst} sits on unknown node {place.get('node')!r}"
                )
            for g in place.get("gpus") or [None]:
                if str(g) not in nodes[place["node"]]["gpus"]:
                    raise FabricRefusal(
                        f"instance {inst}: node {place['node']} has no GPU {g!r}"
                    )
        if top.store is not None:
            for k, pool in enumerate(top.store.get("pools") or []):
                for o in pool.get("owners") or []:
                    top.nic_numa(o.get("node"), o.get("nic"))
                if not pool.get("owners"):
                    raise FabricRefusal(f"Store pool {k} states no owners")
                for inst in pool.get("requesters") or []:
                    if inst not in top.instances:
                        raise FabricRefusal(
                            f"Store pool {k} names unknown requester {inst}"
                        )
            if not top.store.get("pools"):
                raise FabricRefusal("the fabric topology's store states no pools")
        return top

    # -- lookups ----------------------------------------------------------

    def check_run(self, prefill: list[str], decode: list[str], widths: dict) -> None:
        """Refuse a topology that does not place every engine of the run:
        `prefill`/`decode` the instance names, `widths` instance -> ranks."""
        for inst in (*prefill, *decode):
            place = self.instances.get(inst)
            if place is None:
                raise FabricRefusal(
                    f"the fabric topology places no instance {inst}: it states "
                    f"{sorted(self.instances)}"
                )
            if len(place.get("gpus") or []) != widths[inst]:
                raise FabricRefusal(
                    f"instance {inst} runs {widths[inst]} ranks (or stages) and the "
                    f"topology names {len(place.get('gpus') or [])} GPUs for it"
                )

    def gpu(self, inst: str, rank: int) -> tuple[str, str]:
        place = self.instances[inst]
        try:
            return place["node"], str(place["gpus"][rank])
        except IndexError:
            raise FabricRefusal(
                f"instance {inst} has no rank {rank} in the topology"
            ) from None

    def own_nic(self, node: str, gpu: str) -> str:
        return self.nodes[node]["gpus"][gpu]["nic"]

    def gpu_numa(self, node: str, gpu: str) -> int:
        return self.nodes[node]["gpus"][gpu]["numa"]

    def nic_numa(self, node, nic) -> int:
        try:
            return self.nodes[node]["nics"][nic]["numa"]
        except (KeyError, TypeError):
            raise FabricRefusal(
                f"node {node!r} has no NIC {nic!r} in the topology"
            ) from None

    def write_path(self, p_inst: str, p_rank: int, d_inst: str, d_rank: int):
        """``(src (node, gpu), tx (node, nic), rx (node, nic), class)`` of a
        write from prefill rank (or stage) `p_rank` of `p_inst` into decode
        rank `d_rank` of `d_inst`."""
        pn, pg = self.gpu(p_inst, p_rank)
        dn, dg = self.gpu(d_inst, d_rank)
        rx = (dn, self.own_nic(dn, dg))
        tx_nic = rx[1] if self.write_nic == "matched_rail" else self.own_nic(pn, pg)
        self.nic_numa(pn, tx_nic)  # refused if the prefill node has no such rail
        if tx_nic == self.own_nic(pn, pg):
            cls = "own_nic"
        elif self.gpu_numa(pn, pg) == self.nic_numa(pn, tx_nic):
            cls = "same_numa"
        else:
            cls = "cross_numa"
        return (pn, pg), (pn, tx_nic), rx, cls

    def requester(self, inst: str, rank: int) -> tuple[str, str]:
        """The node and NIC rank `rank` of `inst`'s Store client uses."""
        node, gpu = self.gpu(inst, rank)
        nics = self.instances[inst].get("requester_nics")
        nic = nics[rank] if nics else self.own_nic(node, gpu)
        self.nic_numa(node, nic)
        return node, nic

    def pool_of(self, inst: str) -> int:
        pools = (self.store or {}).get("pools") or []
        found = [k for k, p in enumerate(pools) if inst in (p.get("requesters") or [])]
        if len(found) != 1:
            raise FabricRefusal(
                f"the fabric topology's Store puts instance {inst} in {len(found)} "
                "pools; a requester rank reads one pool"
            )
        return found[0]

    def owners(self, pool: int) -> list[tuple[str, str]]:
        return [(o["node"], o["nic"]) for o in self.store["pools"][pool]["owners"]]

    def egress_nics(self) -> set:
        """Every (node, NIC) some P->D write may leave by."""
        out = set()
        ps = [i for i in self.instances if i.startswith("P")]
        ds = [i for i in self.instances if i.startswith("D")]
        for p in ps:
            for pr in range(len(self.instances[p]["gpus"])):
                for d in ds:
                    for dr in range(len(self.instances[d]["gpus"])):
                        out.add(self.write_path(p, pr, d, dr)[1])
        return out

    def store_engaged(self) -> tuple[bool, str]:
        """Whether the Store owner model can move any window: False, with why,
        when every pool is the CAL's, one owner serving one P instance whose
        NIC no P->D write leaves by."""
        if not self.store:
            return False, "the topology states no Store"
        egress = self.egress_nics()
        for k, pool in enumerate(self.store["pools"]):
            owners, req = self.owners(k), pool.get("requesters") or []
            if len(owners) != 1:
                return True, f"pool {k} has {len(owners)} owners"
            if len(req) != 1:
                return True, f"pool {k} serves {len(req)} P instances"
            if owners[0] in egress:
                return True, f"pool {k}'s owner NIC {owners[0]} carries P->D egress"
        return False, "every pool is one owner serving one P instance off the P->D NICs"


def owner_of(key: str, owners: int) -> int:
    """The owner Mooncake's random allocation put chunk `key` on, as a fixed
    draw from the key: ``RandomAllocationStrategy`` starts at a uniform random
    segment and takes the first with room, so each owner is equally likely
    while none is full (mooncake-store include/allocation_strategy.h)."""
    if owners == 1:
        return 0
    digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % owners


# --------------------------------------------------------------------------
# The processor-sharing engine
# --------------------------------------------------------------------------


@dataclass
class _Flow:
    left: float
    res: tuple
    solo: float
    kind: str  # "w" a write, "g" a get's bytes at one owner, "e" fixed egress
    tx: tuple | None  # the (node, nic) its bytes leave by, for egress
    rate: float = 0.0


class Fluid:
    """Flows moving bytes at processor-sharing rates, between events only.

    A flow arrives at its time, in ``(arrival, key)`` order whatever order it
    was added in, and moves at `rates` until its last byte. State changes only
    at an arrival or a last byte, never at the time `advance` is asked for, so
    two engines fed the same flows compute the same times bit for bit however
    often each is advanced. `advance(T)` returns ``(key, last byte)`` of each
    flow whose last byte falls by `T`, and is exact once every flow arriving
    by `T` was added. Rates come from `rates(active)`, the model's: a write's
    share of each resource it uses, a get's of its owner, pair and requester.
    """

    def __init__(self, rates) -> None:
        self.rates = rates
        self.t = -math.inf
        self.pending: list = []  # heap of (arrival, key, flow)
        self.active: dict = {}  # key -> _Flow, in arrival order
        self._live: set = set()  # every key pending or active
        self._changed = True

    def add(
        self,
        key,
        arrival: float,
        nbytes: float,
        res=(),
        solo=math.inf,
        kind="w",
        tx=None,
    ) -> None:
        if arrival < self.t:
            raise ValueError(
                f"flow {key!r} arrives at {arrival!r}, before the engine's {self.t!r}: "
                "every flow arriving by a time must be added before it is reached"
            )
        if key in self._live:
            raise ValueError(
                f"flow {key!r} is already in the engine: flows are ordered by their "
                "key, so two in flight under one key would have no order"
            )
        self._live.add(key)
        heapq.heappush(
            self.pending,
            (arrival, key, _Flow(float(nbytes), tuple(res), solo, kind, tx)),
        )

    def next_event(self) -> float:
        """When the engine next changes: an arrival or a last byte."""
        nxt = self.pending[0][0] if self.pending else math.inf
        self._rate()
        for f in self.active.values():
            nxt = min(nxt, self.t + f.left / f.rate)
        return nxt

    def busy(self) -> bool:
        return bool(self.pending or self.active)

    def _rate(self) -> None:
        if self._changed and self.active:
            self.rates(self.active)
        self._changed = False

    def advance(self, T: float) -> list:
        out = []
        while True:
            self._rate()
            nxt_a = self.pending[0][0] if self.pending else math.inf
            finish = {k: self.t + f.left / f.rate for k, f in self.active.items()}
            nxt_d = min(finish.values(), default=math.inf)
            ev = min(nxt_a, nxt_d)
            if ev > T or ev == math.inf:
                return out
            if self.active and ev > self.t:
                dt = ev - self.t
                for k, f in self.active.items():
                    f.left = 0.0 if finish[k] <= ev else f.left - f.rate * dt
            self.t = ev
            for k in [k for k, t in finish.items() if t <= ev]:
                del self.active[k]
                self._live.discard(k)
                out.append((k, ev))
                self._changed = True
            while self.pending and self.pending[0][0] <= ev:
                _, k, f = heapq.heappop(self.pending)
                if f.left <= 0:
                    self._live.discard(k)
                    out.append((k, ev))
                    continue
                self.active[k] = f
                self._changed = True


# --------------------------------------------------------------------------
# The model: write resources, get resources, rates
# --------------------------------------------------------------------------


class Model:
    """The topology and parameters a run's fabric prices with, and the rate
    rule both engines apply.

    `link_bw` is the run's link rate (its `TransferModel` bandwidth), which the
    CAL's path class keeps; `store` the run's Store entry and model name when
    the Store model is on.
    """

    def __init__(
        self,
        topology: Topology,
        params: Params,
        link_bw: float | None = None,
        store_entry: dict | None = None,
        store_model: str | None = None,
    ) -> None:
        self.top, self.p, self.link_bw = topology, params, link_bw
        self.window = None
        if store_entry is not None:
            name = store_model or (topology.store or {}).get("model")
            m = params.store_model(name, store_entry["chunk_bytes"])
            k = float(m["cal_scale"])
            self.window = {
                "k": k,
                "fixed": float(m["window_fixed_s"]) * k,
                "solo": float(m["chunk_bytes"]) / float(m["window_per_chunk_s"]) / k,
                "chunk": int(m["chunk_bytes"]),
            }

    # -- writes -------------------------------------------------------------

    def write_resources(self, p_lp: str, p_rank: int, d_lp: str, d_rank: int):
        """``(resources, solo, tx)`` of a write from engine LP `p_lp` rank (or
        stage) `p_rank` into `d_lp` rank `d_rank`."""
        if self.link_bw is None:
            raise FabricRefusal("the NIC model prices writes on no link rate")
        p_inst, stage = instance_of(p_lp)
        d_inst, _ = instance_of(d_lp)
        idx = stage if stage is not None else p_rank
        src, tx, rx, cls = self.top.write_path(p_inst, idx, d_inst, d_rank)
        res = [
            ("tx", *tx),
            ("rx", *rx),
            ("eng", p_lp, p_rank, tx[1]),
            ("qp", p_lp, p_rank, d_lp, d_rank),
            ("gpu", *src),
        ]
        if tx == rx:
            res.append(("loop", *tx))
        if self.top.gpu_numa(*src) != self.top.nic_numa(*tx):
            res.append(("xnuma", *tx))
        return tuple(res), self.link_bw * self.p.solo_ratio[cls], tx

    def _link_cap(self, r) -> float:
        c = self.p.link_caps
        return {
            "tx": c["nic_tx"],
            "rx": c["nic_rx"],
            "loop": c["nic_loopback"],
            "xnuma": c["cross_numa_nic"],
            "eng": c["engine_nic"],
            "qp": c["qp_pair"],
            "gpu": c["gpu_source"],
        }[r[0]]

    # -- gets ---------------------------------------------------------------

    def get_resources(self, req: tuple, inst: str, rank: int, owner, cf: bool):
        """The resources of a window's bytes at `owner` (``(pool, index)``, or
        ``"cf"`` in the counterfactual) from requester `req`: the owner's NIC
        TX, which owners on one NIC share (bench M4 pools: 2 owners a NIC, 41
        GB/s a NIC), the requester-owner pair and the requester NIC's RX."""
        node, nic = self.top.requester(inst, rank)
        tx = ("own", "cf") if cf else ("own", *self.top.owners(owner[0])[owner[1]])
        return (tx, ("pair", req, owner), ("rrx", node, nic))

    def _owner_cap(self, nic, egress: dict) -> float:
        """An owner NIC's get capacity: its TX, or with P->D egress leaving by
        it ``mixed_tx`` less that egress; floored, and in the CAL timeline."""
        p, k = self.p, self.window["k"]
        if nic == ("cf",):
            return p.owner_tx / k
        e = egress.get(nic, 0.0)
        cap = p.owner_tx if e <= 0 else min(p.owner_tx, p.mixed_tx - e)
        return max(cap, OWNER_FLOOR * p.owner_tx) / k

    # -- rates --------------------------------------------------------------

    def rates(self, active: dict) -> None:
        """Set each active flow's rate: writes on the link caps, fixed egress
        at its own rate, then gets on owner caps less that egress."""
        counts: dict = {}
        for f in active.values():
            for r in f.res:
                counts[r] = counts.get(r, 0) + 1
        egress: dict = {}
        for f in active.values():
            if f.kind == "g":
                continue
            share = f.solo
            for r in f.res:
                share = min(share, self._link_cap(r) / counts[r])
            f.rate = share
            if f.tx is not None:
                egress[f.tx] = egress.get(f.tx, 0.0) + share
        if self.window is None:
            return
        k = self.window["k"]
        for f in active.values():
            if f.kind != "g":
                continue
            share = f.solo
            for r in f.res:
                n = counts[r]
                if r[0] == "own":
                    cap = self._owner_cap(r[1:], egress)
                elif r[0] == "pair":
                    cap = self.p.pair_cap(n) / k
                else:
                    cap = self.p.requester_rx / k
                share = min(share, cap / n)
            f.rate = share


# --------------------------------------------------------------------------
# The LP's state: the run's engine, each P instance's counterfactual
# --------------------------------------------------------------------------


@dataclass
class _Early:
    """An early handoff's transfer as LP fabric holds it: prefill's
    publications ``(arrival, pages, prompt pages)`` and end ``(arrival,
    handoff)``, prefill's channel, decode's write request and channel, and
    its flows."""

    pubs: list = field(default_factory=list)
    end: tuple | None = None
    p_ch: str | None = None
    req: tuple | None = None
    fed: int = 0
    written: int = 0
    flows: int = 0
    left: int = 0
    last: float = -math.inf
    tail: float = 0.0
    closed: bool = False


def early_write(model: tuple, pages: int, last: bool) -> tuple[int, float]:
    """The bytes and tail of an early handoff's write of `pages`, with
    `model` decode's ``(bytes a block, slot, staging, slot after blocks,
    latency, setup)``: the last write carries the slot and staging row and
    pays a latency a write it takes (`TransferModel.writes`), the others none
    (their latency overlaps the next write's bytes)."""
    bpb, slot, staging, slot_after, latency, _ = model
    if not last:
        return pages * bpb, 0.0
    moved = pages * bpb + slot + staging
    after = staging + (slot if slot_after else 0)
    writes = max(1, (moved > after) + (after > 0))
    return moved, writes * latency


@dataclass
class _Job:
    """A write (its stage flows) or a get window (its owner subflows)."""

    kind: str
    reply: tuple  # (channel, key) it is answered on
    start: float
    tail: float = 0.0
    left: int = 0
    last: float = -math.inf
    cf_left: int = 0
    cf_last: float = -math.inf
    inst: str = ""


class Fabric:
    """Every write and window of the run on one engine, and each P instance's
    windows alone on one CAL owner (`W_cf`) on an engine of its own.

    `post_write` and `post_get` add them at their arrival; `advance(T)` moves
    every engine to `T` and returns ``(reply channel, payload, at)`` for each
    answer due: a write's at its last byte plus its tail (plus the notify, the
    caller's lookahead), a window's ``W - W_cf`` once both are known."""

    def __init__(self, model: Model, answer_writes: bool) -> None:
        self.model = model
        self.engine = Fluid(model.rates)
        self.cf: dict = {}  # instance -> Fluid
        self.jobs: dict = {}  # job key -> _Job
        self.answer_writes = answer_writes
        self._pairs: set = set()  # (p_lp, p_rank, d_lp, d_rank) that paid setup
        self.counts = dict.fromkeys(COUNTS, 0)
        self.early: dict = {}  # early handoff transfer id -> _Early
        self._gone: set = set()  # early transfers decode will not ask for
        self._due: list = []  # answers found while posting, sent at the next advance

    def post_write(self, ch: str, arrival: float, w: tuple) -> None:
        """Decode's write `w`: ``(key, p_lp, p_rank, d_lp, d_rank, stages,
        tail, setup)``, `stages` ``[(stage, bytes), ...]``, at `arrival`."""
        key, p_lp, p_rank, d_lp, d_rank, stages, tail, setup = w
        job = _Job("w", (ch, key), arrival, tail=tail)
        self._file(("w", key), job)
        pair = (p_lp, p_rank, d_lp, d_rank)
        moving = [(s, b) for s, b in stages if b > 0]
        if moving and pair not in self._pairs:
            self._pairs.add(pair)
            job.tail += setup
        self.counts["writes"] += 1
        for stage, nbytes in stages:
            lp = p_lp if stage is None else f"{p_lp.partition('-pp')[0]}-pp{stage}"
            res, solo, tx = self.model.write_resources(lp, p_rank, d_lp, d_rank)
            self.engine.add(
                ("w", key, stage if stage is not None else -1),
                arrival,
                nbytes,
                res,
                solo,
                "w",
                tx,
            )
            job.left += 1
            self.counts["write_flows"] += 1

    def post_early(self, ch: str, arrival: float, w: tuple) -> None:
        """Decode's write request for an early handoff's transfer `w`:
        ``(key, transfer id, p_lp, p_rank, d_lp, d_rank, blocks, model)``,
        arrived at `arrival`."""
        key, tid, *rest = w
        if tid in self._gone:
            return
        e = self.early.setdefault(tid, _Early())
        e.req = (ch, key, *rest)
        self.counts["writes"] += 1
        self._feed(tid, arrival)

    def post_published(self, ch: str, arrival: float, kind: str, items) -> None:
        """A prefill rank's publications: ``pub`` items ``(transfer id, pages,
        prompt pages)`` a forward completed, or ``end`` items ``(transfer id,
        handoff)``, None for an aborted prefill; arrived at `arrival`."""
        for tid, *body in items:
            if tid in self._gone:
                continue
            e = self.early.setdefault(tid, _Early())
            e.p_ch = ch
            if kind == "pub":
                e.pubs.append((arrival, *body))
            else:
                e.end = (arrival, body[0])
            self._feed(tid, arrival)

    def forget_early(self, tid) -> None:
        """Decode will not ask for `tid`'s write: drop what is held for it."""
        self.early.pop(tid, None)
        self._gone.add(tid)

    def _feed(self, tid, now: float) -> None:
        """Start `tid`'s flows that the messages taken so far allow, at `now`,
        the arrival of the one being taken."""
        e = self.early[tid]
        if e.req is None or e.closed:
            return
        ch, key, *_, blocks, model = e.req
        if e.end is not None and e.end[1] is None:
            del self.early[tid]
            self._due.append((ch, (key, None, None, tid), now))
            return
        ready = e.written
        while e.fed < len(e.pubs):
            _, avail, total = e.pubs[e.fed]
            e.fed += 1
            offset = max(0, total - blocks)
            ready = max(ready, min(avail, total) - offset)
        if ready > e.written:  # every page published by now, in one flow
            self._early_flow(tid, e, now, ready - e.written, False)
            e.written = ready
        if e.end is None:
            return
        rest = blocks - e.written
        if rest > 0 or model[1] or model[2] or not e.flows:
            self._early_flow(tid, e, now, max(rest, 0), True)
        e.written, e.closed = blocks, True
        self._done_early(tid, e, now)

    def _early_flow(self, tid, e: _Early, start: float, pages: int, last: bool):
        _, _, p_lp, p_rank, d_lp, d_rank, _, model = e.req
        nbytes, tail = early_write(model, pages, last)
        pair = (p_lp, p_rank, d_lp, d_rank)
        if nbytes > 0 and pair not in self._pairs:
            self._pairs.add(pair)
            tail += model[5]
        e.tail += tail
        res, solo, tx = self.model.write_resources(p_lp, p_rank, d_lp, d_rank)
        self.engine.add(("x", tid, e.flows), start, nbytes, res, solo, "w", tx)
        e.flows += 1
        e.left += 1
        self.counts["write_flows"] += 1

    def _done_early(self, tid, e: _Early, now: float | None = None) -> None:
        """Answer both ends once `tid` is closed and its flows are done: at
        its last byte plus its tail, no earlier than its end's arrival."""
        if not e.closed or e.left:
            return
        del self.early[tid]
        ch, key = e.req[:2]
        done = max(e.last + e.tail, e.end[0])
        self._due.append((ch, (key, done, e.end[1], tid), done))
        if e.p_ch is not None:
            self._due.append((e.p_ch, (tid, done), done))

    def post_egress(self, arrival: float, e: tuple) -> None:
        """A write decode priced on its own link (the NIC model off): ``(key,
        p_lp, p_rank, d_lp, d_rank, byte_start, byte_end, bytes)``, its bytes
        at their own rate on the NIC they leave by, for the owners' egress."""
        key, p_lp, p_rank, d_lp, d_rank, start, end, nbytes = e
        if not (end > start and nbytes > 0):
            return
        inst, stage = instance_of(p_lp)
        d_inst, _ = instance_of(d_lp)
        _, tx, _, _ = self.model.top.write_path(
            inst, stage if stage is not None else p_rank, d_inst, d_rank
        )
        self.engine.add(
            ("e", key), max(start, arrival), nbytes, (), nbytes / (end - start), "e", tx
        )
        self.counts["egress_posts"] += 1

    def post_get(self, ch: str, arrival: float, g: tuple) -> None:
        """A load window: ``(key, p_lp, p_rank, counts)``, `counts` the chunks
        on each owner of the requester's pool, starting at `arrival`. Its job
        is the requester's, so two ranks' windows numbered alike stay apart."""
        key, p_lp, p_rank, counts = g
        inst, _ = instance_of(p_lp)
        req = (p_lp, p_rank)
        full = (p_lp, p_rank, key)
        pool = self.model.top.pool_of(inst)
        chunk, solo = self.model.window["chunk"], self.model.window["solo"]
        job = _Job("g", (ch, key), arrival, inst=inst)
        self._file(("g", full), job)
        cf = self.cf.setdefault(inst, Fluid(self.model.rates))
        total = 0
        for o, n in enumerate(counts):
            if n <= 0:
                continue
            res = self.model.get_resources(req, inst, p_rank, (pool, o), cf=False)
            self.engine.add(("g", full, o), arrival, n * chunk, res, solo, "g")
            job.left += 1
            total += n
        if total:
            res = self.model.get_resources(req, inst, p_rank, "cf", cf=True)
            cf.add(("g", full, "cf"), arrival, total * chunk, res, solo, "g")
            job.cf_left = 1
        self.counts["gets"] += 1
        self.counts["get_subflows"] += job.left

    def _file(self, jk, job: _Job) -> None:
        if jk in self.jobs:
            raise FabricRefusal(
                f"LP fabric already moves {jk!r}: a post was made twice"
            )
        self.jobs[jk] = job

    def next_event(self) -> float:
        return min(
            [self.engine.next_event(), *(e.next_event() for e in self.cf.values())]
        )

    def busy(self) -> bool:
        return (
            self.engine.busy()
            or any(e.busy() for e in self.cf.values())
            or bool(self._due)
        )

    def advance(self, T: float) -> list:
        out, self._due = self._due, []
        for (kind, key, *_), t in self.engine.advance(T):
            if kind == "e":
                continue
            if kind == "x":
                e = self.early.get(key)
                if e is not None:
                    e.left -= 1
                    e.last = max(e.last, t)
                    self._done_early(key, e)
                    out.extend(self._due)
                    self._due = []
                continue
            job = self.jobs[(kind, key)]
            job.left -= 1
            job.last = max(job.last, t)
            out.extend(self._finish((kind, key), job))
        for eng in self.cf.values():
            for (kind, key, *_), t in eng.advance(T):
                job = self.jobs[(kind, key)]
                job.cf_left -= 1
                job.cf_last = max(job.cf_last, t)
                out.extend(self._finish((kind, key), job))
        return out

    def _finish(self, jk, job: _Job) -> list:
        if job.left or job.cf_left:
            return []
        del self.jobs[jk]
        ch, key = job.reply
        if job.kind == "w":
            if not self.answer_writes:
                return []
            done = (job.last if job.last > -math.inf else job.start) + job.tail
            return [(ch, (key, done), done)]
        fixed = self.model.window["fixed"]
        w = (job.last - job.start) + fixed if job.last > -math.inf else 0.0
        w_cf = (job.cf_last - job.start) + fixed if job.cf_last > -math.inf else 0.0
        return [(ch, (key, w, w_cf), None)]


# --------------------------------------------------------------------------
# LP fabric
# --------------------------------------------------------------------------


def _station_base():
    from atom.compass.kv.lmcache_server import StationLP

    return StationLP


class FabricLP:
    """LP ``fabric``'s loop: the `StationLP` frame handling, with every post
    taken at its arrival and every answer sent as `Fabric.advance` finds it.
    A write's answer arrives at its done time plus the reply channel's
    lookahead, the notify; a window's at the window's end plus the lookahead.
    Built by `make`, so importing this module loads no lmcache server."""

    @staticmethod
    def make(rt, sock, fabric: Fabric):
        base = _station_base()
        from atom.compass.kv.lmcache_server import reply_channel

        class _LP(base):
            def __init__(self):
                super().__init__(rt, sock, {})
                self.fabric = fabric

            def _deadlines(self):
                return self.fabric.next_event(), math.inf

            def _take(self, ch, arrival, frames):
                _, payload = frames
                kind, *body = pickle.loads(payload)
                if kind == "writes":
                    for w in body[0]:
                        self.fabric.post_write(ch, arrival, w)
                elif kind == "egress":
                    for e in body[0]:
                        self.fabric.post_egress(arrival, e)
                elif kind == "get":
                    self.fabric.post_get(ch, arrival, body[0])
                elif kind == "early":
                    for w in body[0]:
                        self.fabric.post_early(ch, arrival, w)
                elif kind in ("pub", "end"):
                    self.fabric.post_published(ch, arrival, kind, body[0])
                elif kind == "forget":
                    self.fabric.forget_early(body[0])
                else:
                    raise FabricRefusal(f"LP fabric takes no {kind!r} on {ch}")

            def _at(self, now):
                released = sorted(
                    (a, c, seq)
                    for (c, seq), (a, _) in self.inbox.items()
                    if seq in self.rt.released[c]
                )
                for arrival, c, seq in released:
                    self._take(c, arrival, self.inbox.pop((c, seq))[1])
                self._send_answers(self.fabric.advance(now))

            def _send_answers(self, answers):
                for ch, payload, done in answers:
                    back = reply_channel(ch)
                    identity = self._identity[ch]
                    hop = self.rt.table.lookahead(back)
                    # Never inside the reply channel's lookahead of now.
                    at = None if done is None else max(done + hop, self.rt.now + hop)
                    stamp = self.rt.stamp_send(back, at)
                    self.sock.send_multipart(
                        [identity, pickle.dumps((back, *stamp)), pickle.dumps(payload)]
                    )

            def _pull(self):
                while True:
                    try:
                        identity, hdr, *rest = self.sock.recv_multipart(
                            self.zmq.NOBLOCK
                        )
                    except self.zmq.Again:
                        return
                    ch, arrival, seq = pickle.loads(hdr)
                    if arrival is None:
                        self._answer(identity, ch, rest)
                    else:
                        self.rt.check_arrival(ch, arrival, seq)
                        self._identity[ch] = identity
                        self.inbox[ch, seq] = (arrival, [identity, *rest])

            def _answer(self, identity, ch, frames):
                raise FabricRefusal(f"a frame on {ch} sent outside the run")

        lp = _LP()
        lp._identity = {}
        return lp


# --------------------------------------------------------------------------
# An engine process's end of LP fabric
# --------------------------------------------------------------------------


class FabricClient:
    """An engine rank's channel to LP ``fabric`` and its answers: a DEALER
    opened at the first send, once the LP names its endpoint, and the answers
    released so far taken in arrival order (`take`)."""

    def __init__(self, rt, out_dir, send_ch: str) -> None:
        from atom.compass.kv.lmcache_server import reply_channel

        self.rt, self.ch, self.back = rt, send_ch, reply_channel(send_ch)
        self._endpoint = Path(out_dir) / ENDPOINT_FILE
        self._sock = None
        self._read: dict = {}  # seq -> (arrival, payload)

    def _socket(self):
        import zmq

        if self._sock is None:
            looks = int(ENDPOINT_WAIT_S / ENDPOINT_LOOK_S)
            while not self._endpoint.exists():
                if not looks:
                    raise RuntimeError(
                        f"LP fabric named no endpoint in {self._endpoint} within "
                        f"{ENDPOINT_WAIT_S:.0f} s"
                    )
                looks -= 1
                threading.Event().wait(ENDPOINT_LOOK_S)
            self._sock = zmq.Context.instance().socket(zmq.DEALER)
            self._sock.connect(self._endpoint.read_text().strip())
        return self._sock

    def send(self, payload, at: float | None = None) -> None:
        header = pickle.dumps((self.ch, *self.rt.stamp_send(self.ch, at)))
        self._socket().send_multipart([header, pickle.dumps(payload)])

    def take(self) -> list:
        """``(arrival, payload)`` of each answer released so far, in arrival
        order, first waiting for any released one still on the wire."""
        import zmq

        rt = self.rt
        if self._sock is None or not rt.in_run:
            return []
        back = self.back
        while True:
            while True:
                try:
                    header, payload = self._sock.recv_multipart(zmq.NOBLOCK)
                except zmq.Again:
                    break
                ch, arrival, seq = pickle.loads(header)
                rt.check_arrival(ch, arrival, seq)
                self._read[seq] = (arrival, payload)
            with rt.lock:
                # Released and not yet read (#4004): no walk over the run.
                if not rt.unread[back]:
                    break
            self._sock.poll()
        with rt.lock:
            due = sorted(
                (a, s) for s, (a, _) in self._read.items() if s in rt.released[back]
            )
            for _, seq in due:
                rt.count_done_locked(back, seq)
        return [(a, pickle.loads(self._read.pop(s)[1])) for a, s in due]

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close(linger=0)


# --------------------------------------------------------------------------
# The run-file entry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    """The run file's ``fabric`` entry, checked: the switches, the topology,
    the parameters and whether each term moves anything here."""

    nic_model: bool
    store_owner_model: bool
    topology: Topology
    params: Params
    store_engaged: bool
    store_why: str
    get_s: float = field(default=0.0)

    @property
    def lp(self) -> bool:
        """Whether LP fabric runs: the NIC model, or a Store model that can
        move a window."""
        return self.nic_model or (self.store_owner_model and self.store_engaged)

    @property
    def posts_egress(self) -> bool:
        """Whether decode posts its own links' bytes (the Store model on and
        engaged, the NIC model off)."""
        return self.store_owner_model and self.store_engaged and not self.nic_model

    @property
    def gets(self) -> bool:
        return self.store_owner_model and self.store_engaged


def check_entry(run: dict) -> Entry | None:
    """The run file's ``fabric`` entry, or None where it has none. Refused when
    a switch is on and the topology or parameters are missing, or the topology
    does not place the run's engines."""
    entry = run.get(ENTRY)
    if entry is None:
        return None
    if not isinstance(entry, dict):
        raise FabricRefusal(f"the run file's {ENTRY} entry is {entry!r}")
    nic, store = bool(entry.get("nic_model")), bool(entry.get("store_owner_model"))
    if not (nic or store):
        raise FabricRefusal(f"the run file's {ENTRY} entry turns no term on")
    if "topology" not in entry:
        raise FabricRefusal(
            f"the run file's {ENTRY} entry has no topology: {NIC_ENV} and {STORE_ENV} "
            f"need the deployment's GPU->NIC->NUMA map and placement ({TOPOLOGY_ENV})"
        )
    if "params" not in entry:
        raise FabricRefusal(f"the run file's {ENTRY} entry has no params")
    top = Topology.from_mapping(entry["topology"])
    params = Params.from_mapping(entry["params"])
    if store and "mooncake_store" not in run:
        raise FabricRefusal(f"{STORE_ENV} is on and the run has no Mooncake Store")
    if store and not top.store:
        raise FabricRefusal(
            f"{STORE_ENV} is on and the topology places no Store owners"
        )
    engaged, why = top.store_engaged() if store else (False, "off")
    if store and entry.get("store_force"):
        engaged, why = True, f"forced ({STORE_FORCE_ENV}); the topology alone: {why}"
    if store and engaged:
        Model(
            top,
            params,
            store_entry=run["mooncake_store"],
            store_model=top.store.get("model"),
        )
    get_s = float(
        entry.get("get_s")
        or run.get("mooncake_store", {}).get("lookup_s", [0.0])[0] / 2
    )
    return Entry(nic, store, top, params, engaged, why, get_s)


def build_entry(environ=None, run: dict | None = None) -> dict | None:
    """The ``fabric`` entry `deploy.sh run` writes from the switches in
    `environ`: None with both off; refused with one on and no topology."""
    environ = os.environ if environ is None else environ
    nic, store = switch_on(NIC_ENV, environ), switch_on(STORE_ENV, environ)
    if not (nic or store):
        return None
    path = environ.get(TOPOLOGY_ENV)
    if not path:
        raise FabricRefusal(
            f"{NIC_ENV if nic else STORE_ENV}=1 needs the deployment's topology: set "
            f"{TOPOLOGY_ENV} to its file (GPU->NIC->NUMA map, each instance's node and "
            "GPUs, the write NIC rule and the Store owners)"
        )
    try:
        topology = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise FabricRefusal(f"{TOPOLOGY_ENV} {path}: {e}") from e
    _, doc = load_params(environ.get(PARAMS_ENV))
    Topology.from_mapping(topology)
    entry = {
        "nic_model": nic,
        "store_owner_model": store,
        "topology": topology,
        "params": doc,
    }
    if store and switch_on(STORE_FORCE_ENV, environ):
        entry["store_force"] = True
    return entry


def _instances(lps) -> tuple[list[str], list[str]]:
    p, d = [], []
    for lp in lps:
        if re.fullmatch(r"engine-P\d*(-pp\d+)?", lp):
            inst, _ = instance_of(lp)
            if inst not in p:
                p.append(inst)
        elif re.fullmatch(r"engine-D\d*", lp):
            d.append(instance_of(lp)[0])
    return p, d


def add_fabric(
    table,
    entry: Entry,
    dp_p: int,
    dp_d: int,
    kv_write_req_s: float,
    prefill_pp: int = 1,
    early: bool = False,
) -> None:
    """LP ``fabric`` and its channels: each decode rank's posts and answers
    (``kv#dp<r>``, the write request's lookahead each way) under the NIC model
    or where it posts egress, and each prefill rank's windows and answers
    (``get#dp<r>``, `entry.get_s` each way) where the Store model moves any.
    Under `early` handoff with the NIC model, each prefill rank's
    publications and answers (``pub#dp<r>``, the write request's lookahead
    each way); early handoff beside the Store model alone, whose decode prices
    its own links, is refused.
    Each answer channel is quiet: an engine reads an answer at its own next
    poll, as it reads a completion it priced itself, never woken for it.
    Refuses an instance the topology does not place."""
    from atom.compass.clock import LpId

    lps = [lp.name for lp in table.registry.ids()]
    ps, ds = _instances(lps)
    widths = {
        **{p: (prefill_pp if prefill_pp > 1 else dp_p) for p in ps},
        **{d: dp_d for d in ds},
    }
    entry.topology.check_run(ps, ds, widths)
    if early and entry.posts_egress:
        raise FabricRefusal(
            f"{STORE_ENV} without {NIC_ENV} prices decode's writes on its own "
            "links, which early handoff takes in the past; set "
            f"{NIC_ENV}=1, or ATOM_PD_EARLY_HANDOFF=0 for the legacy relay"
        )
    if entry.gets:
        for p in ps:
            entry.topology.pool_of(p)
    if not entry.lp:
        return
    fab = table.registry.register(LpId(LP_NAME))
    if not kv_write_req_s > 0:
        raise FabricRefusal(
            "kv_write_req_s must be positive: decode posts to LP fabric and it answers"
        )
    if entry.nic_model or entry.posts_egress:
        for d in ds:
            eng = LpId(f"engine-{d}")
            for r in range(dp_d):
                table.declare(
                    f"{eng.name}->{LP_NAME}:kv#dp{r}",
                    eng,
                    fab,
                    kv_write_req_s,
                    "inline",
                )
                if entry.nic_model:
                    back = f"{LP_NAME}->{eng.name}:kv#dp{r}"
                    table.declare(back, fab, eng, kv_write_req_s, "inline")
                    table.mark_quiet(back)
    if early and entry.nic_model:
        for p in ps:
            eng = LpId(f"engine-{p}")
            for r in range(dp_p):
                name = f"{eng.name}->{LP_NAME}:pub#dp{r}"
                table.declare(name, eng, fab, kv_write_req_s, "inline")
                back = f"{LP_NAME}->{eng.name}:pub#dp{r}"
                table.declare(back, fab, eng, kv_write_req_s, "inline")
                table.mark_quiet(back)
    if entry.gets:
        if not entry.get_s > 0:
            raise FabricRefusal("the Store model's get hop must be positive")
        if prefill_pp > 1:
            raise FabricRefusal(
                "the Store owner model prices no pipelined prefill (LP mooncake_store serves none)"
            )
        for p in ps:
            eng = LpId(f"engine-{p}")
            for r in range(dp_p):
                table.declare(
                    f"{eng.name}->{LP_NAME}:get#dp{r}", eng, fab, entry.get_s, "inline"
                )
                back = f"{LP_NAME}->{eng.name}:get#dp{r}"
                table.declare(back, fab, eng, entry.get_s, "inline")
                table.mark_quiet(back)
