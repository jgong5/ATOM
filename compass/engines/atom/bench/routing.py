# SPDX-License-Identifier: MIT
"""Uniform MoE routing: the draw both benches take, and the step bench's routing
under expert parallelism.

`uniform_ids` draws each token's top-k expert ids independently and uniformly,
distinct, from a layer's routed experts, seeded: the same ids for the same
arguments on one kind of device. The op bench draws a router's ids with it
(`ops.Stub._route`), but under a reach table (`Reach`): there a decode point's
expert leaf, at a routing the table states, draws them the same way within a
pool of each rank's experts (`pooled_ids`), one pool of the layer's experts
with expert parallelism off, sized so its rows reach, per rank, the share of
uniform's experts live rows reach at as many rows.

Under expert parallelism a rank's MoE time follows the rows routed to its own
experts, and a replayed batch's filler tokens route neither as the workload's
tokens do nor uniformly. So the step bench routes every MoE layer of the
forward context, the target's and the drafter's, by a draw (`route_uniformly`),
seeded by the layer's name: every rank draws the same ids, and a pass takes the
same ones on every repeat and graph replay. The layer's own routing function
still runs, its kernel and weights included; the draw replaces the top-k ids it
returns, except on a row it routes to no expert, past the pass's real rows,
which stays so. The draw holds the most rows a pass routes, given; a pass of
more refuses.

A layer with no routing function of its own refuses, naming it: ATOM picks
some MoE paths by whether a layer has one (`model_ops/moe.py::Mxfp4MoEMethod.apply`,
`models/qwen4_exp.py::Qwen4ExpSparseMoeBlock`), so setting one could measure a
path the target does not run.
"""

import itertools
import json
import zlib

import torch

from compass.pricing.op.exchange import table_digest

#: What a reach table states of the runs it was measured on, which a run it
#: prices must match: its model's config.json digest, the EP width (1 with
#: expert parallelism off), and the drafts a decode row verifies.
STATED = ("model", "ep", "drafts")
#: What a routing of a reach table holds: its routed experts and top-k, its
#: decode bins, and the decode rungs it draws uniformly at (`Reach`).
ROUTING = ("experts", "top_k", "decode", "uniform")
#: The single-routing form's keys, one routing at the table's top.
SINGLE = ("experts", "top_k", "bins")


def uniform_ids(rows: int, experts: int, k: int, seed: int, device) -> torch.Tensor:
    """`rows` tokens' top-`k` expert ids, each token's drawn independently and
    uniformly, distinct, from `experts`, by `seed`."""
    return _distinct(rows, experts, k, torch.Generator(device).manual_seed(seed))


def pooled_ids(
    rows: int, experts: int, k: int, ranks: int, pool: int, seed: int, device
) -> torch.Tensor:
    """`rows` tokens' top-`k` expert ids as `uniform_ids` draws them, within a
    pool of `pool` experts of each of `ranks` ranks, each rank holding
    `experts // ranks` of them in order, as ATOM places them under expert
    parallelism; the pools drawn first, all by `seed`."""
    generator = torch.Generator(device).manual_seed(seed)
    local = experts // ranks
    first = torch.arange(0, experts, local, device=device)[:, None]
    pools = (_distinct(ranks, local, pool, generator) + first).flatten()
    return pools[_distinct(rows, ranks * pool, k, generator)]


def _distinct(rows: int, n: int, k: int, generator) -> torch.Tensor:
    """`rows` draws of `k` distinct indices below `n`, each uniform."""
    # double, not the default dtype ATOM's runner sets to the model's: a
    # bfloat16 or float32 draw ties, and the device's top-k breaks a tie
    # differently from call to call
    draw = torch.rand(
        rows, n, generator=generator, device=generator.device, dtype=torch.double
    )
    return draw.topk(k).indices


def reach(pool: int, routes: float) -> float:
    """The experts `routes` uniform routes over `pool` experts reach, in
    expectation."""
    return pool * (1 - (1 - 1 / pool) ** routes)


class Reach:
    """A reach table, JSON `text`: what `STATED` names, how it was measured
    (``measured``: its command, each script's digest, each capture's tree, run
    and prompt set), and its ``routings``, each an `(experts, top_k)` routing
    whose ``decode`` bins of real rows the MoE routes in a decode step (each
    ``rows`` its least and most) state live routing's mean experts reached per
    rank (``live``) and uniform routing's at the same rows (``uniform``), and
    the bin's steps, and whose ``uniform`` lists the decode rungs it draws
    uniformly at. The single-routing form, ``experts``, ``top_k`` and
    ``bins`` at the top, reads as one routing. Its `digest` is its text's
    (`table_digest`). Refused, naming it, where it holds both forms, a routing
    holds a key past `ROUTING`, or a routing's bins overlap."""

    def __init__(self, text: str) -> None:
        table = json.loads(text)
        self.digest = table_digest(text)
        self.stated = {name: table[name] for name in STATED}
        single = [k for k in SINGLE if k in table]
        if single and "routings" in table:
            raise ValueError(
                f"the reach table holds routings and {', '.join(single)} at its "
                "top: it states the single-routing form or routings, not both"
            )
        if single:
            routings = [{"experts": table["experts"], "top_k": table["top_k"]}]
            routings[0]["decode"] = table["bins"]
        else:
            routings = table["routings"]
        self.routings = {}
        for routing in routings:
            stated = routing["experts"], routing["top_k"]
            if past := sorted(set(routing) - set(ROUTING)):
                raise ValueError(
                    f"the reach table's routing {stated} holds {', '.join(past)}: "
                    f"a routing holds {', '.join(ROUTING)} alone"
                )
            bins = sorted(
                (*b["rows"], b["live"] / b["uniform"]) for b in routing["decode"]
            )
            for (_, most, _), (least, *_) in itertools.pairwise(bins):
                if least <= most:
                    raise ValueError(
                        f"the reach table's bins overlap at {least} rows, in its "
                        f"routing {stated}"
                    )
            self.routings[stated] = bins, set(routing.get("uniform", ()))

    def check(self, target, drafter, **run) -> None:
        """Refused, naming each, where the run's `STATED` are not the
        table's; where it states a routing neither the run's MoE layers,
        `target`, nor its drafter's, `drafter`, take, or one both take; and
        where the two take routings of one top-k, by which a leaf's routing
        is told (`routing_of`)."""
        if differ := [n for n in STATED if run[n] != self.stated[n]]:
            told = "; ".join(f"{n} {self.stated[n]}, the run {run[n]}" for n in differ)
            raise ValueError(f"the reach table states {told}")
        target, drafter = set(map(tuple, target)), set(map(tuple, drafter))
        for routing in self.routings:
            if routing not in target | drafter:
                raise ValueError(
                    f"the reach table states the routing {routing}, which the "
                    f"run's MoE layers do not take: {sorted(target | drafter)}"
                )
            if routing in target & drafter:
                raise ValueError(
                    f"the reach table states the routing {routing}, which both the "
                    "target's and the drafter's MoE layers take: its bins could be "
                    "either's"
                )
        tops = [{k for _, k in side} for side in (target, drafter, self.routings)]
        if shared := set.intersection(*tops):
            raise ValueError(
                f"the target's and the drafter's MoE layers both route top-"
                f"{min(shared)}, {sorted(target | drafter)}, and a reach table "
                "tells a leaf's routing by its top-k"
            )

    def routing_of(self, top_k: int) -> tuple | None:
        """The routing the table states at `top_k`, None where it states
        none."""
        return next((r for r in self.routings if r[1] == top_k), None)

    def draws(self, routing, rung: int) -> bool:
        """Whether a decode point of `routing` at rung `rung` draws at the
        table: the table states the routing and it does not list the rung
        in its ``uniform``."""
        return routing in self.routings and rung not in self.routings[routing][1]

    def draw(self, rows: int, real: int, seed: int, device, routing):
        """`rows` tokens' ids at `routing` drawn within each rank's pool
        (`pooled_ids`) whose reach at the routes per rank of `real` routed
        rows is nearest their bin's live share of uniform's, and the bin,
        pool and the reach aimed at; refused, naming them, where no bin of
        the routing holds `real` rows."""
        (experts, k), ep = routing, self.stated["ep"]
        held = [
            (lo, hi, r) for lo, hi, r in self.routings[routing][0] if lo <= real <= hi
        ]
        if not held:
            raise ValueError(
                f"no bin of the reach table holds {real} rows, in its routing {routing}"
            )
        [(least, most, ratio)] = held
        local, routes = experts // ep, real * k / ep
        target = ratio * reach(local, routes)
        pools = range(-(-k // ep), local + 1)  # at least k experts over the pools
        pool = min(pools, key=lambda m: abs(reach(m, routes) - target))
        ids = pooled_ids(rows, experts, k, ep, pool, seed, device)
        return ids, {"bin": [least, most], "pool": pool, "target": target, "ep": ep}


class UniformRouting:
    """A MoE layer's routing function `route`, the top-k ids it returns replaced
    by the leading rows of `ids`, where it routes a row to an expert."""

    def __init__(self, route, ids: torch.Tensor) -> None:
        self.route, self.ids = route, ids

    def __call__(self, hidden_states, gating_output, topk, renormalize):
        weights, ids = self.route(
            hidden_states=hidden_states,
            gating_output=gating_output,
            topk=topk,
            renormalize=renormalize,
        )
        rows = ids.shape[0]
        if rows > len(self.ids):
            raise ValueError(
                f"a pass routes {rows} rows, and the bench drew {len(self.ids)}"
            )
        routed = ids[:, :topk]
        routed.copy_(torch.where(routed < 0, routed, self.ids[:rows]))
        return weights, ids


def route_uniformly(layers: dict, rows: int, device) -> int:
    """Each MoE layer of `layers`, ATOM's forward context by name, routed by a
    draw of `rows` tokens over its routed experts, seeded by its name, and how
    many there are; or a refusal naming a layer that has no routing function
    of its own."""
    routed = 0
    for name, layer in layers.items():
        if not hasattr(layer, "custom_routing_function"):
            continue
        route = layer.custom_routing_function
        if route is None:
            raise ValueError(
                f"the MoE layer {name} routes with no routing function of its "
                "own, and ATOM picks some MoE paths by whether a layer has one: "
                "the bench routes uniformly only through a layer's own"
            )
        experts, k = layer.expert_layout.num_routed, layer.top_k
        ids = uniform_ids(rows, experts, k, zlib.crc32(name.encode()), device)
        layer.custom_routing_function = UniformRouting(route, ids.to(torch.int32))
        routed += 1
    return routed
