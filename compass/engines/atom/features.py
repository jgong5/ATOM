# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's step feature providers (`compass.cost.features`), per model
architecture.

A host law prices ``(1, tokens, seqs)``, so a model whose launch takes another
path from step to step, a graph replayed or run eagerly, a batch split into
micro-batches or not, names those paths as its provider's `features`, which a
host law may adopt as columns (`step_linear_fit.fit_host`). `REGISTRY` maps an
architecture, as ATOM keys its models (``hf_config.architectures[0]``), to its
provider; any other takes `LaunchFeatures`, which declares none and changes no
record, key or law. A recording real runner writes a declaring provider's
`observe` on each line and the graph sets ATOM recorded in its host key's
engine config under `GRAPHS` (`compass.engines.atom.parity`); `predict` restates
`observe` from a step's view and those sets, for a fit to check and a run to
price (`HostDeviceRecurrence`). The features read off a view alone, `SHORT`
and `LONG_CONTEXT`, are the step plugin's (`compass.pricing.step.launch`);
`stated` wraps a provider with them.

Every ATOM provider also answers ATOM's two-batch-overlap split (`tbo_split`)
and DeepSeek-V4.1's mono decode route (ROCm/ATOM #4032). ATOM wraps a V4.1
model whose deployment mono serves (`install_mono_decode`,
``atom/models/deepseek_v41/mono/dispatch.py``) and routes each step itself: a
target decode of up to its plan's ``max_rows`` rows (a graph's padded width,
``bs x (K + 1)`` under DSpark), no rank prefilling, runs on the persistent
mono kernels, whose MoE past ``MAX_MOE_ROWS`` over the DP attention ranks is
the original MegaMoE (`experts_mega`); any other step takes the original path.
The DSpark draft is routed apart: a block of up to its plan's requests. A
width whose build was refused (``StepKernels``) takes the original path too.

`route` states that decision from a step's `BatchView` and the deployment's
plan summary, which `run.mono_plan.plan_of` makes from ATOM's own refusals and
build plans. A plan summary, every key always present:

``target``: ``max_rows`` (a rank's rows at most), ``verify_rows`` (a request's
rows, K + 1), ``mega_from`` (the first width whose MoE is MegaMoE, or None),
``tok_par_from`` (the first width run token parallel, or None), ``refused``
(the widths whose build was refused, sorted).
``draft``: None without a DSpark drafter, else ``max_requests`` (0 where the
draft never runs mono), ``block_rows``, ``refused`` (rows).
``poll_sleep_units``: ``ATOM_MONO_POLL_SLEEP_UNITS`` as the runner reads it.

A recording runner's plan summary (`parity.mono.recorded_plan`, in its host
key's graph sets under `KEY`) also states, per runner, ``on`` (whether it
bound) and ``held`` (the widths it built). `with_recorded` holds a run's plan
to it, and `routing_of` is what of it routes a step.
"""

from __future__ import annotations

import collections
import functools

from compass.cost.features import GRAPHS, FeatureProvider
from compass.cost.shape import sum_tokens
from compass.pricing.step.launch import (
    LONG_CONTEXT,
    SHORT,
    long_context,
    short_on,
    short_value,
)
from compass.pricing.step.step_labels import empty_dummies

#: A step's routes: the mono kernels; the mono kernels with the original
#: MegaMoE as their MoE (`experts_mega`, a target's only); the original path.
MONO, MEGA, STD = "mono", "mega", "std"
ROUTES = (MONO, MEGA, STD)
#: The key of what keys a law where mono serves, in `run.step_grid.keyed`, and
#: of a recording runner's plan summary in its host key's graph sets.
KEY = "mono"
#: The launch features a route states (`Mono`).
FEATURES = ("mono_target", "mono_mega", "mono_draft")
#: The fields a recorded plan and a run's must agree on, by runner.
AGREED = {
    "target": ("max_rows", "verify_rows", "mega_from", "tok_par_from"),
    "draft": ("max_requests", "block_rows"),
}


class LaunchFeatures(FeatureProvider):
    """A model's launch features: none. It splits a step as ATOM's two-batch
    overlap does (`tbo_split`), and routes nothing until `routed` under a
    mono plan (`Mono`)."""

    routes = ROUTES

    def split(self, lines):
        return tbo_split(lines)

    def routing(self, graphs):
        recorded = (graphs or {}).get(KEY)
        return None if recorded is None else routing_of(recorded)

    def routed(self, plan) -> LaunchFeatures:
        return self if plan is None else Mono(self, plan)

    def route_of(self, launch):
        return of_features(launch)

    def floored(self, record, floor) -> list[dict]:
        from compass.engines.atom.parity import busy

        return busy.floored(record, floor)


class DeepseekV41(LaunchFeatures):
    """DeepSeek-V4.1's prefill launch: its body, the layers before the decoder,
    replays the smallest prefill token-graph bucket holding its tokens or runs
    eagerly past the largest; a prefill finishing a prompt then runs the
    decoder on its tail, replaying the request graph recorded for the step's
    `running_bs` or eagerly. A decode is neither. `install` counts what
    replayed; `recorded` states the decoder's buckets, None where it does not
    replay; `predict` reads `running_bs`, which `ForwardMode.decide` settles
    for the whole DP group, off the view's `group_tail_bs` or `target_bs`,
    runs a tail on a DP rank that finishes no prompt, a dummy too, where a
    peer's runs (`group_tail`) or a peer decodes (`group_decodes`, eagerly),
    and runs body and tail eagerly on a step its group needs eager
    (`group_needs_eager`: a score workspace too small for one band, an image
    prefill). A step ATOM runs eagerly for a reason a view does not carry
    refuses its fit by name."""

    features = ("eager_body", "eager_tail")

    def install(self, runner) -> None:
        model, seen = _v41_model(runner), collections.Counter()
        runner.compass_launch_seen = seen
        body = model.early if model.replay else model.backbone

        def counted(name, call):
            def count(*args, **kwargs):
                seen[name] += 1
                return call(*args, **kwargs)

            return count

        builder = runner.attn_metadata_builder
        prepare = builder.prepare_prefill

        def prepare_prefill(*args, **kwargs):
            # A step's counts start here. The body's token graph is made when
            # ATOM records it (`region_graph._run_token_graph`), after
            # `install`; the decoder's runs while recording are not a step's.
            graph = vars(body).get("_token_graph")
            if graph is not None and "replay" not in vars(graph):
                graph.replay = counted("body", graph.replay)
            seen.clear()
            seen["prefill"] = 1
            return prepare(*args, **kwargs)

        builder.prepare_prefill = prepare_prefill
        if model.replay:
            model.decoder.run = counted("tail", model.decoder.run)
            graph = model.decoder.graph
            graph.replay = counted("tail_replays", graph.replay)

    def recorded(self, runner) -> dict:
        model = _v41_model(runner)
        keys = model.decoder.graph.keys() if model.replay else None
        return {"decoder": None if keys is None else sorted(map(list, keys))}

    def observe(self, runner) -> dict[str, float]:
        seen = runner.compass_launch_seen
        prefill = bool(seen["prefill"])
        observed = {
            "eager_body": float(prefill and not seen["body"]),
            "eager_tail": float(prefill and seen["tail"] > seen["tail_replays"]),
        }
        seen.clear()
        return observed

    def predict(self, view, graphs: dict) -> dict[str, float]:
        if all(r.decode for r in view.requests):
            return dict.fromkeys(self.features, 0.0)
        # Under DP, ATOM picks the body's token-graph bucket by the group's
        # most tokens (`ForwardMode._pad_to_token_graph`), and a tail any rank
        # of the group finishes runs the decoder on every rank, its MoE
        # collectives being the group's (`BatchView.group_tail`).
        tokens = max(sum_tokens(view.requests), view.group_max_tokens or 0)
        decoder = graphs["decoder"]
        # A DP dummy runs the decoder only beside a peer's tail or a decoding
        # peer (`group_decodes`): it samples nothing of its own, though its
        # line produces output.
        own = bool(view.produces_output) and not view.dp_dummy
        # A peer that decodes runs it on every rank too, and the group then
        # replays no request graph.
        tail = (own or view.group_tail or view.group_decodes) and decoder is not None
        running_bs = view.group_tail_bs or view.target_bs or len(view.requests)
        # A step some rank's attention backend refuses a graph for runs
        # eagerly as one group, its tail included (`ForwardMode.decide`,
        # `graphable`).
        eager = view.group_needs_eager
        body = eager or all(n < tokens for n in graphs["token"]["prefill"])
        eager = eager or view.group_decodes
        return {
            "eager_body": float(body),
            "eager_tail": float(tail and (eager or [running_bs, True] not in decoder)),
        }


class ShortLaunch(LaunchFeatures):
    """A provider, `base`, with `SHORT` declared too: its install, recorded
    sets, observations and route are `base`'s, since no record states
    `SHORT`; its prediction adds `short_value`."""

    def __init__(self, base: LaunchFeatures) -> None:
        self.base = base
        self.features = (*base.features, SHORT)

    def install(self, runner) -> None:
        self.base.install(runner)

    def recorded(self, runner) -> dict:
        return self.base.recorded(runner)

    def observe(self, runner) -> dict[str, float]:
        return self.base.observe(runner)

    def predict(self, view, graphs: dict) -> dict[str, float]:
        own = self.base.predict(view, graphs) if self.base.features else {}
        return {**own, SHORT: short_value(view)}

    def route(self, view):
        return self.base.route(view)


class Mono(LaunchFeatures):
    """A provider, `base`, with DeepSeek-V4.1's mono decode route as the
    features `FEATURES` names: whether a step's target ran on the mono
    kernels, whether its MoE ran on MegaMoE inside them, and whether its
    DSpark draft block did. A recording runner whose model ATOM wrapped for it
    observes them and states its runners' plan summary in the graph sets
    under `KEY` (`Recording`); `predict` is `route` of a step's view under
    that summary's routing, the widths its runners refused included. Given
    `plan`, a routing (a law's or a run's), it routes a step's view by it
    (`route`)."""

    def __init__(self, base: LaunchFeatures, plan: dict | None = None) -> None:
        self.base, self.plan = base, plan
        self.features = (*base.features, *FEATURES)

    def predict(self, view, graphs: dict) -> dict[str, float]:
        own = self.base.predict(view, graphs) if self.base.features else {}
        routing = routing_of(graphs[KEY])
        return {**own, **features(route(routing, view))}

    def route(self, view):
        return route(self.plan, view)


class Recording(Mono):
    """`Mono` on a recording runner: `install` wraps the runner's routing
    wrapper (`MonoDecodeModel.serves_step`, which its verify head and its
    draft context write ask on every step, a replayed one too, a DP dummy's
    not) and the draft's (`MonoDraftModel.block_backbone`, which a replay does
    not call), and `run_model`, where a step's verdicts start and its
    `running_bs` is read: a step neither wrapper answered replayed the graph
    of that width, which ATOM captured on its mono kernels where the runner
    held them. `recorded` states the runners' plans under `KEY`
    (`parity.mono.recorded_plan`), once the graphs are captured."""

    def install(self, runner) -> None:
        from compass.engines.atom.parity.mono import mono_models

        if self.base.features:
            self.base.install(runner)
        target, draft = mono_models(runner)
        seen = runner.compass_mono_seen = {"target": None, "draft": None, "mode": None}
        serves = target.serves_step

        def served(rows, embeds=False):
            got = serves(rows, embeds)
            seen["target"] = (int(rows), bool(got))
            return got

        target.serves_step = served
        if getattr(target, "verify_head", None) is not None:
            target.verify_head.serves_step = served
        if draft is not None:
            backbone = draft.block_backbone

            def drafted(input_ids, positions, num_draft):
                out = backbone(input_ids, positions, num_draft)
                seen["draft"] = (int(input_ids.numel()), bool(draft._served))
                return out

            draft.block_backbone = drafted
        launch = runner.run_model

        def run_model(*args, **kwargs):
            from atom.utils.forward_context import get_forward_context

            seen["target"] = seen["draft"] = None
            try:
                context = get_forward_context().context
            except AssertionError:  # no forward context: a step that settled no mode
                context = None
            seen["mode"] = getattr(context, "forward_mode", None)
            return launch(*args, **kwargs)

        runner.run_model = run_model

    def recorded(self, runner) -> dict:
        from compass.engines.atom.parity.mono import recorded_plan

        return {**self.base.recorded(runner), KEY: recorded_plan(runner)}

    def observe(self, runner) -> dict[str, float]:
        """The step's route as its runners took it: the target's verdict its
        routing wrapper last gave this step, the draft's its block backbone
        gave; where a replay asked neither (a DP dummy's target, a replayed
        draft), the width its graph was captured at (the step's `running_bs`)
        and whether its runner held that width's kernels then, as ATOM's
        capture decided it."""
        from compass.engines.atom.parity.mono import _plan_now

        observed = self.base.observe(runner) if self.base.features else {}
        seen = runner.compass_mono_seen
        plan = _plan_now(runner)
        mode = seen["mode"]
        bs = None if mode is None else int(mode.running_bs)
        target, t_plan = seen["target"], plan["target"]
        if target is None and bs is not None:
            rows = bs * t_plan["verify_rows"]
            held = (
                t_plan["on"] and rows <= t_plan["max_rows"] and rows in t_plan["held"]
            )
            target = (rows, held)
        draft, d_plan = seen["draft"], plan["draft"]
        if draft is None and bs is not None and d_plan is not None:
            rows = bs * d_plan["block_rows"]
            held = (
                d_plan["on"] and bs <= d_plan["max_requests"] and rows in d_plan["held"]
            )
            draft = (bs, held)
        mega = t_plan["mega_from"]
        kind = STD
        if target is not None and target[1]:
            kind = MEGA if mega is not None and target[0] >= mega else MONO
        drafted = None if d_plan is None else (MONO if draft and draft[1] else STD)
        seen["target"] = seen["draft"] = seen["mode"] = None
        return {**observed, **features((kind, drafted))}


def _v41_model(runner):
    """The V4.1 runtime model `runner` serves: the module that holds its
    replay stages and decides whether its prefills replay the decoder."""
    for module in runner.model.modules():
        if hasattr(module, "decoder_replay_active"):
            return module
    raise ValueError(
        f"{type(runner.model).__name__} holds no DeepSeek-V4.1 runtime model, "
        "so its launch features cannot be observed"
    )


class DeepseekV4(LaunchFeatures):
    """DeepSeek-V4's launch under two-batch overlap: a step its data-parallel
    group splits (`BatchView.micro_batch_tokens`) launches each micro-batch in turn
    through ATOM's `UBatchWrapper`, unless it is a decode replaying a graph
    recorded split (`BatchView.graph_rows`). `install` counts the wrapper's split
    runs, `_run_ubatches`, found on the class so that a module forwarding
    unknown names to the wrapper is not taken for it, from the start of each
    launch (`run_model`): ATOM records its graphs after the runner is built,
    a bucket that splits through the same path. A model built without
    two-batch overlap has no wrapper."""

    features = ("split",)

    def install(self, runner) -> None:
        seen = runner.compass_launch_seen = collections.Counter()
        for module in runner.model.modules():
            if callable(getattr(type(module), "_run_ubatches", None)):
                module._run_ubatches = functools.partial(
                    _count_split, seen, module._run_ubatches
                )
        runner.run_model = functools.partial(_launch, seen, runner.run_model)

    def observe(self, runner) -> dict[str, float]:
        return {"split": float(runner.compass_launch_seen["split"] > 0)}

    def predict(self, view, graphs: dict) -> dict[str, float]:
        split = view.micro_batch_tokens is not None and view.graph_rows is None
        return {"split": float(split)}


def _count_split(seen, run, *args, **kwargs):
    seen["split"] += 1
    return run(*args, **kwargs)


def _launch(seen, run_model, *args, **kwargs):
    seen.clear()
    return run_model(*args, **kwargs)


class LongContext(LaunchFeatures):
    """A provider, `base`, with one more feature, `LONG_CONTEXT` at `tokens`,
    read off a step's view alone: a record states none, so a fit adds it to
    each sample's recorded features (`fit.host`) and a run predicts it."""

    def __init__(self, base: LaunchFeatures, tokens: int) -> None:
        self.base, self.tokens = base, int(tokens)
        self.features = (*base.features, LONG_CONTEXT)

    def install(self, runner) -> None:
        self.base.install(runner)

    def recorded(self, runner) -> dict:
        return self.base.recorded(runner)

    def observe(self, runner) -> dict[str, float]:
        return self.base.observe(runner)

    def predict(self, view, graphs: dict) -> dict[str, float]:
        return {
            **self.base.predict(view, graphs),
            LONG_CONTEXT: long_context(view, self.tokens),
        }

    def route(self, view):
        return self.base.route(view)


REGISTRY: dict[str, LaunchFeatures] = {
    "DeepseekV41ForCausalLM": DeepseekV41(),
    "DeepseekV4ForCausalLM": DeepseekV4(),
}


def provider(architecture: str | None) -> LaunchFeatures:
    return REGISTRY.get(architecture) or LaunchFeatures()


def architecture(config) -> str | None:
    """The architecture ATOM builds `config`'s model from, None without one."""
    hf = getattr(config, "hf_config", None)
    return (getattr(hf, "architectures", None) or [None])[0]


def stated(
    key: dict | None, long_tokens: int | None = None
) -> tuple[LaunchFeatures, dict | None]:
    """The provider and graph sets the host key `key` states, if any: with the
    mono route (`Mono`) where they state a recording runner's mono plan; with
    `long_tokens`, a host entry's `LONG_TOKENS`, the provider with the
    `LONG_CONTEXT` feature at that bound (`LongContext`); under `SHORT_ENV`,
    with `SHORT` too (`ShortLaunch`)."""
    graphs = ((key or {}).get("engine") or {}).get(GRAPHS)
    base = provider(graphs and graphs["architecture"])
    if graphs and KEY in graphs:
        base = Mono(base)
    own = LongContext(base, long_tokens) if long_tokens else base
    return (ShortLaunch(own) if short_on() else own), graphs


def tbo_split(lines):
    """The two-batch-overlap split ATOM agrees over a DP group's step `lines`,
    per micro-batch each rank's tokens, or None: each rank's vote on its
    prefill tokens, cut at their midpoint (`prefill_tbo_vote`), then
    `sync_dp_metadata`'s OR of the min-token bar, AND of can-split and uniform
    prefill. A decoding rank casts no prefill vote, so the step does not split.
    An idle rank, one with no rows or a dummy run, votes on the two tokens ATOM
    gives it, or one beside a peer of one, which cannot split itself. A dummy run
    of an older ATOM scheduled its row and votes on it: its step's `moe_tokens`
    counts that row, or is not stated (`step_labels.empty_dummies`)."""
    from atom.utils.tbo import ubatching

    local = []
    for s in lines:
        tokens = sum(q for q, _, d in s["rows"] if not d)
        if s["rows"] and not tokens:
            return None
        if not s["rows"] or s.get("is_dummy_run") and empty_dummies(s, lines):
            tokens = max(tokens, 2)
        local.append(ubatching.prefill_tbo_vote(tokens))
    meets, can, first, second = zip(*local)
    return (first, second) if any(meets) and all(can) else None


def step_split(lines, tbo_decode, record, engine):
    """A step's two-batch-overlap split off its ranks' `lines`, None for a rank
    of `record` that lacks it: where every rank decodes, as they state it, under
    the reader's `tbo_decode` alone; else `tbo_split`'s. Refused: a decode ATOM
    splits that states none, unless `engine`, the record's, ran it whole."""
    from atom.utils.tbo.ubatch_splitting import decode_bucket_splits

    held = [s for s in lines if s]
    if not (tbo_decode and all(d for s in held for *_, d in s["rows"])):
        return None if None in lines else tbo_split(lines)
    if split := held[0].get("tbo_tokens"):
        return tuple(map(tuple, split))
    bs = max(s.get("rung") or s.get("target_bs") or len(s["rows"]) for s in held)
    splits = None not in lines and decode_bucket_splits(bs)
    if splits and engine.get("enable_tbo_decode", True):
        raise ValueError(f"{record}: a decode states no `tbo_tokens`: rerecord it")


def with_recorded(plan: dict | None, recorded: dict | None, where: str) -> dict | None:
    """`plan`, a run's, with the widths `recorded`, a record's plan summary
    found `where`, refused; `plan` as it is without one, and None where
    neither the run nor the record's runners route mono. Refused where the two
    route otherwise: a record either of whose runners bound against a run that
    routes none, a record whose target runner never bound against one that
    routes by its plan, or a width or the poll spacing apart (`AGREED`). A
    draft runner the record never bound routes no block mono here either."""
    if recorded is None:
        return plan
    target_on = recorded["target"]["on"]
    draft_on = recorded["draft"] is not None and recorded["draft"]["on"]
    if plan is None and not (target_on or draft_on):
        return None
    if plan is None or not target_on:
        raise ValueError(
            f"{where} was recorded with DeepSeek-V4.1 mono decode "
            f"{'on' if plan is None else 'off on its target'}, and this run's "
            f"deployment routes {'none' if plan is None else 'by it'}"
        )
    apart = [
        f"{side}.{f}: recorded {recorded[side][f]}, here {plan[side][f]}"
        for side, fields in AGREED.items()
        if recorded[side] is not None and plan[side] is not None
        for f in fields
        if recorded[side][f] != plan[side][f]
    ]
    if (recorded["draft"] is None) != (plan["draft"] is None):
        without = "out" if recorded["draft"] is None else ""
        apart.append(f"draft: recorded with{without} a DSpark drafter")
    if recorded["poll_sleep_units"] != plan["poll_sleep_units"]:
        apart.append(
            f"poll_sleep_units: recorded {recorded['poll_sleep_units']}, "
            f"here {plan['poll_sleep_units']}"
        )
    if apart:
        raise ValueError(
            f"{where}'s DeepSeek-V4.1 mono plan is not this run's ({'; '.join(apart)})"
        )
    target = {**plan["target"], "refused": sorted(recorded["target"]["refused"])}
    out = {**plan, "target": target}
    if plan["draft"] is not None:
        draft = recorded["draft"]
        out["draft"] = {**plan["draft"], "refused": sorted(draft["refused"])}
        if not draft["on"]:
            out["draft"]["max_requests"] = 0
    return out


def routing_of(recorded: dict) -> dict:
    """What of `recorded`, a record's plan summary, routes a step (`route`):
    its widths, refused widths and poll spacing, less what a record adds. A
    runner the record never bound routed nothing mono: its target
    ``max_rows`` 0, its draft ``max_requests`` 0."""
    target, draft = recorded["target"], recorded["draft"]
    out = {
        "target": {k: target[k] for k in AGREED["target"]},
        "draft": None,
        "poll_sleep_units": recorded["poll_sleep_units"],
    }
    out["target"]["refused"] = sorted(target["refused"])
    if not target["on"]:
        out["target"]["max_rows"] = 0
    if draft is not None:
        out["draft"] = {k: draft[k] for k in AGREED["draft"]}
        out["draft"]["refused"] = sorted(draft["refused"])
        if not draft["on"]:
            out["draft"]["max_requests"] = 0
    return out


def features(routed: tuple[str, str | None] | None) -> dict[str, float]:
    """The launch features (`FEATURES`) of the route `routed`; all 0 with none."""
    target, draft = routed or (STD, None)
    return {
        "mono_target": float(target in (MONO, MEGA)),
        "mono_mega": float(target == MEGA),
        "mono_draft": float(draft == MONO),
    }


def of_features(launch: dict) -> tuple[str, str] | None:
    """The route a recorded step's launch features (`FEATURES`) state, the
    draft's `STD` where its block ran none mono; None where they state none."""
    if "mono_target" not in launch:
        return None
    target = MEGA if launch["mono_mega"] else MONO if launch["mono_target"] else STD
    return target, MONO if launch["mono_draft"] else STD


def route(plan: dict | None, view) -> tuple[str, str | None] | None:
    """The step of the `BatchView` `view`'s route under the plan summary
    `plan` (None: no route, mono does not serve the deployment):
    ``(target, draft)``.

    The target is mono (`MONO`, or `MEGA` from ``mega_from`` rows) where ATOM's
    `step_supported` and its runner's prepare take it: no prefill row on this
    rank, no rank of its DP group prefilling, no two-batch split, and its rows
    -- a replayed graph's rung times ``verify_rows``, an eager step's own rows
    padded to ``target_bs`` -- within ``max_rows`` and not a refused width.
    The draft's block runs mono where its requests, the rung (or the eager
    step's padded requests), are within ``max_requests`` and its rows not a
    refused width; None without a drafter."""
    if plan is None:
        return None
    target, draft = plan["target"], plan["draft"]
    rows = _rows(view, target["verify_rows"])
    served = (
        not view.prefill
        and not view.group_prefills
        and view.micro_batch_tokens is None
        and 0 < rows <= target["max_rows"]
        and rows not in target["refused"]
    )
    mega = target["mega_from"]
    kind = (MEGA if mega is not None and rows >= mega else MONO) if served else STD
    if draft is None:
        return kind, None
    requests = _requests(view)
    block = requests * draft["block_rows"]
    drafted = 0 < requests <= draft["max_requests"] and block not in draft["refused"]
    return kind, MONO if drafted else STD


def _rows(view, verify_rows: int) -> int:
    """A step's target rows as ATOM's forward sees them (`input_ids.numel()`):
    a replayed graph's ``rung x verify_rows``; an eager step's own, its pad
    requests (to ``target_bs``) at ``verify_rows`` each."""
    if view.graph_rows is not None:
        return view.graph_rows * verify_rows
    own = sum(r.query_tokens for r in view.requests)
    pad = max(0, (view.target_bs or 0) - len(view.requests))
    return own + pad * verify_rows


def _requests(view) -> int:
    """The draft block's requests: the rung a replay pads to, else the eager
    step's (`target_bs` where it pads)."""
    if view.graph_rows is not None:
        return view.graph_rows
    return max(view.target_bs or 0, len(view.requests))
