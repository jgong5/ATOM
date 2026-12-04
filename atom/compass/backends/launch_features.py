# SPDX-License-Identifier: MIT
"""What a step's launch ran, per model architecture, as host-law columns.

A host law prices ``(1, tokens, seqs)``, so a model whose launch takes another
path from step to step, a graph replayed or run eagerly, a batch split into
micro-batches or not, names those paths as its provider's `features`, which a
host law may adopt as columns
(`step_linear_fit.fit_host`). `REGISTRY` maps an architecture, as ATOM keys its
models (``hf_config.architectures[0]``), to its provider; any other takes
`LaunchFeatures`, which declares none and changes no record, key or law. A
recording real runner writes a declaring provider's `observe` on each line and
the graph sets ATOM recorded in its host key's engine config under `GRAPHS`
(`atom.compass.parity`); `predict` restates `observe` from a step's view and
those sets, for a fit to check and a run to price (`HostDeviceRecurrence`).
"""

import collections
import dataclasses
import functools
import os
import sys

from atom.compass.backends.shape import sum_tokens

#: The host key's engine-config field holding a recording runner's graph sets:
#: ``architecture``, ``token``, each phase's token-graph buckets, ``request``,
#: each request graph's keys, and the provider's own (`LaunchFeatures.recorded`).
GRAPHS = "launch_graphs"


class LaunchFeatures:
    """A model's launch features: none."""

    features: tuple[str, ...] = ()

    def install(self, runner) -> None:
        """Ready `runner`, a real runner just built, for `observe`."""

    def recorded(self, runner) -> dict:
        """The graph sets of `runner`'s model, once ATOM has recorded them,
        that `predict` reads beyond `GRAPHS`' own."""
        return {}

    def observe(self, runner) -> dict[str, float]:
        """Each feature's value for the step `runner` just ran."""
        return {}

    def predict(self, view, graphs: dict) -> dict[str, float]:
        """Each feature's value for a step of the `BatchView` `view` on a
        runner whose ATOM recorded `graphs`, a `GRAPHS` mapping."""
        return {}


class DeepseekV41(LaunchFeatures):
    """DeepSeek-V4.1's prefill launch: its body, the layers before the decoder,
    replays the smallest prefill token-graph bucket holding its tokens or runs
    eagerly past the largest; a prefill finishing a prompt then runs the
    decoder on its tail, replaying the request graph recorded for the step's
    `running_bs` or eagerly. A decode is neither. `install` counts what
    replayed; `recorded` states the decoder's buckets, None where it does not
    replay; `predict` reads `running_bs` off the view's `target_bs`, which
    `ForwardMode.decide` settles, and runs a DP dummy's tail where its group's
    runs (`group_tail`). A group that runs its step eagerly (`group_needs_eager`:
    some rank's attention backend refuses a graph for it) runs the whole step
    eagerly, on every rank: its body, which `ForwardMode._pad_to_token_graph`
    pads to no token graph when the step is not graphable, whatever its tokens,
    and its tail, whatever its `running_bs`. On the c32 CAL P DEP4 records every
    such step ran an eager body (A12 5,940 of 5,940, A34 10,148 of 10,148, those
    under the 3072-token bucket among them) and every one a rank of the group
    finished an eager tail. A step ATOM runs eagerly for a reason a view
    does not carry refuses its fit by name."""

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
        # A DP dummy runs the decoder only beside a peer's tail: it samples
        # nothing of its own, though its line produces output.
        own = bool(view.produces_output) and not view.dp_dummy
        tail = (own or view.group_tail) and decoder is not None
        running_bs = view.target_bs or len(view.requests)
        buckets = graphs["token"]["prefill"]
        return {
            "eager_body": float(
                view.group_needs_eager or all(n < tokens for n in buckets)
            ),
            "eager_tail": float(
                tail and (view.group_needs_eager or [running_bs, True] not in decoder)
            ),
        }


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
    group splits (`BatchView.tbo_tokens`) launches each micro-batch in turn
    through ATOM's `UBatchWrapper`, unless it is a decode replaying a graph
    recorded split (`capture_rung`). `install` counts the wrapper's split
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
                    _split, seen, module._run_ubatches
                )
        runner.run_model = functools.partial(_launch, seen, runner.run_model)

    def observe(self, runner) -> dict[str, float]:
        return {"split": float(runner.compass_launch_seen["split"] > 0)}

    def predict(self, view, graphs: dict) -> dict[str, float]:
        split = view.tbo_tokens is not None and view.capture_rung is None
        return {"split": float(split)}


def _split(seen, run, *args, **kwargs):
    seen["split"] += 1
    return run(*args, **kwargs)


def _launch(seen, run_model, *args, **kwargs):
    seen.clear()
    return run_model(*args, **kwargs)


REGISTRY: dict[str, LaunchFeatures] = {
    "DeepseekV41ForCausalLM": DeepseekV41(),
    "DeepseekV4ForCausalLM": DeepseekV4(),
}


def provider(architecture: str | None) -> LaunchFeatures:
    return REGISTRY.get(architecture) or LaunchFeatures()


class Mono(LaunchFeatures):
    """A provider, `base`, with DeepSeek-V4.1's mono decode route (ROCm/ATOM
    #4032) as three more features (`backends.mono.FEATURES`): whether the step's
    target ran on the mono kernels, whether its MoE ran on MegaMoE inside them,
    and whether its DSpark draft block did.

    `install` wraps the runner's routing wrapper (`MonoDecodeModel.serves_step`,
    which its verify head and its draft context write ask on every step, a
    replayed one too, a DP dummy's not) and the draft's
    (`MonoDraftModel.block_backbone`, which a replay does not call), and
    `run_model`, where a step's verdicts start and its `running_bs` is read:
    a step neither wrapper answered replayed the graph of that width, which
    ATOM captured on its mono kernels where the runner held them.
    `recorded` states the runner's plans under `backends.mono.KEY`, the plan
    summary `backends.mono.plan_of` makes, with the widths its runners hold
    and refuse once the graphs are captured. `predict` is `backends.mono.route`
    of a step's view under that summary."""

    def __init__(self, base: LaunchFeatures) -> None:
        from atom.compass.backends import mono

        self.base = base
        self.features = (*base.features, *mono.FEATURES)

    def install(self, runner) -> None:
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
        from atom.compass.backends.mono import KEY

        return {**self.base.recorded(runner), KEY: recorded_plan(runner)}

    def observe(self, runner) -> dict[str, float]:
        """The step's route as its runners took it: the target's verdict its
        routing wrapper last gave this step, the draft's its block backbone
        gave; where a replay asked neither (a DP dummy's target, a replayed
        draft), the width its graph was captured at (the step's
        `running_bs`) and whether its runner held that width's kernels then,
        as ATOM's capture decided it."""
        from atom.compass.backends import mono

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
        kind = mono.STD
        if target is not None and target[1]:
            kind = mono.MEGA if mega is not None and target[0] >= mega else mono.MONO
        drafted = (
            None if d_plan is None else (mono.MONO if draft and draft[1] else mono.STD)
        )
        seen["target"] = seen["draft"] = seen["mode"] = None
        return {**observed, **mono.features((kind, drafted))}

    def predict(self, view, graphs: dict) -> dict[str, float]:
        from atom.compass.backends import mono

        base = self.base.predict(view, graphs) if self.base.features else {}
        plan = (graphs or {}).get(mono.KEY)
        routing = None if plan is None else mono.routing_of(plan)
        return {**base, **mono.features(mono.route(routing, view))}


def mono_models(runner) -> tuple:
    """(the V4.1 mono routing wrapper `runner` serves through, its DSpark
    draft's or None): ATOM's `install_mono_decode` puts them on the model and
    the drafter. (None, None) where the model is none."""
    if (held := getattr(runner, "__dict__", {}).get("compass_mono_models")) is not None:
        return held
    # ATOM's installer imports its wrappers; where it never ran, none exists
    # (and importing them would load the mono kernels' modules).
    dispatch = sys.modules.get("atom.models.deepseek_v41.mono.dispatch")
    if dispatch is None:
        return None, None
    MonoDecodeModel, MonoDraftModel = dispatch.MonoDecodeModel, dispatch.MonoDraftModel

    target = next(
        (
            m
            for m in _chain(getattr(runner, "model", None))
            if isinstance(m, MonoDecodeModel)
        ),
        None,
    )
    if target is None:
        return None, None
    drafter = getattr(runner, "drafter", None)
    draft = getattr(drafter, "model", None)
    held = runner.compass_mono_models = (
        target,
        draft if isinstance(draft, MonoDraftModel) else None,
    )
    return held


def _chain(model):
    """`model` and the modules it wraps by `.model` or a compiled module's
    `_orig_mod`, outermost first."""
    seen = set()
    while model is not None and id(model) not in seen:
        seen.add(id(model))
        yield model
        model = getattr(model, "_orig_mod", None) or vars(model).get(
            "_modules", {}
        ).get("model")


def recorded_plan(runner) -> dict:
    """The plan summary (`backends.mono`) of the mono runners `runner` serves
    through: their plans, the widths each holds and refuses, whether it bound
    (``on``), and the poll spacing this process's kernels were built with."""
    from atom.mono import polling

    target, draft = mono_models(runner)
    plan = target._plan
    widths = range(1, plan.max_rows + 1)
    built = target._mono.runner
    summary = {
        "target": {
            "on": bool(target._mono.enabled and built is not None),
            "max_rows": plan.max_rows,
            "verify_rows": _verify_rows(runner),
            "mega_from": next((s for s in widths if plan.experts_mega(s)), None),
            "tok_par_from": next((s for s in widths if plan.tok_par(s)), None),
            "held": sorted(built.kernels._held) if built is not None else [],
            "refused": sorted(built.kernels._refused) if built is not None else [],
        },
        "draft": None,
        "poll_sleep_units": int(polling.POLL_SLEEP_UNITS),
    }
    if draft is not None:
        runner_d = draft._mono.runner
        block = runner_d.plan.block_rows if runner_d is not None else None
        summary["draft"] = {
            "on": bool(draft._mono.enabled and runner_d is not None),
            "max_requests": draft._max_requests,
            "block_rows": block if block is not None else _block_rows(draft),
            "held": sorted(runner_d.kernels._held) if runner_d is not None else [],
            "refused": (
                sorted(runner_d.kernels._refused) if runner_d is not None else []
            ),
        }
    return summary


def _plan_now(runner) -> dict:
    """`recorded_plan` of `runner`, made again only where a runner bound or
    built since: a step reads it after its exit."""
    target, draft = mono_models(runner)
    marks = tuple(
        (
            None
            if m is None or m._mono.runner is None
            else (
                m._mono.enabled,
                len(m._mono.runner.kernels._held),
                len(m._mono.runner.kernels._refused),
            )
        )
        for m in (target, draft)
    )
    held = getattr(runner, "__dict__", {}).get("compass_mono_plan")
    if held is None or held[0] != marks:
        held = runner.compass_mono_plan = (marks, recorded_plan(runner))
    return held[1]


def _verify_rows(runner) -> int:
    spec = getattr(getattr(runner, "config", None), "speculative_config", None)
    return 1 + (0 if spec is None else int(spec.num_speculative_tokens))


def _block_rows(draft) -> int:
    return int(getattr(draft.model, "block_size", 0) or 0)


def for_runner(runner) -> LaunchFeatures:
    """The provider a recording runner observes its steps with: its model's
    architecture's, with the mono route (`Mono`) where ATOM installed V4.1's
    mono decode on its model."""
    base = provider(architecture(getattr(runner, "config", None)))
    if (
        base is REGISTRY.get("DeepseekV41ForCausalLM")
        and mono_models(runner)[0] is not None
    ):
        return Mono(base)
    return base


def architecture(config) -> str | None:
    """The architecture ATOM builds `config`'s model from, None without one."""
    hf = getattr(config, "hf_config", None)
    return (getattr(hf, "architectures", None) or [None])[0]


def stated(
    key: dict | None, long_tokens: int | None = None
) -> tuple[LaunchFeatures, dict | None]:
    """The provider and graph sets the host key `key` states, if any; with
    `long_tokens`, a host entry's `LONG_TOKENS`, the provider with the
    `LONG_CONTEXT` feature at that bound (`LongContext`)."""
    graphs = ((key or {}).get("engine") or {}).get(GRAPHS)
    base = provider(graphs and graphs["architecture"])
    if graphs and graphs.get("mono") is not None:  # `backends.mono.KEY`: `Mono`'s
        base = Mono(base)
    return (LongContext(base, long_tokens) if long_tokens else base), graphs


#: The variable that, set to a token count, has a host fit price a forward whose
#: longest prefill row reaches that much context with the `LONG_CONTEXT` feature
#: (`LongContext`), a launch column its laws may adopt; unset or ``0``, no
#: feature is added, and a fit is as before.
LONG_ENV = "COMPASS_FIT_HOST_LONG_CONTEXT"
#: The feature: 1 on a forward whose longest prefill row's context reaches the
#: bound, else 0.
LONG_CONTEXT = "long_context"
#: A host entry's bound for `LONG_CONTEXT`, in tokens, which a run's provider
#: then predicts it at (`stated`).
LONG_TOKENS = "long_context_tokens"


def long_tokens_fit() -> int | None:
    """`LONG_ENV`'s bound, None unset or ``0``; anything not a whole number of
    tokens is refused."""
    value = os.environ.get(LONG_ENV) or "0"
    if not value.isdigit():
        raise ValueError(f"{LONG_ENV}={value!r} is not a whole number of tokens")
    return int(value) or None


def long_context(view, tokens: int) -> float:
    """`LONG_CONTEXT` of a step of the `BatchView` `view` at the bound `tokens`."""
    return float(any(r.context_tokens >= tokens for r in view.prefill))


def long_samples(samples: list, tokens: int) -> list:
    """`samples` (`step_labels.Sample`), each one's recorded launch features
    with its `LONG_CONTEXT` at the bound `tokens`, as `LongContext` predicts
    it."""
    return [
        dataclasses.replace(
            s, launch={**s.launch, LONG_CONTEXT: long_context(s.view, tokens)}
        )
        for s in samples
    ]


class LongContext(LaunchFeatures):
    """A provider, `base`, with one more feature, `LONG_CONTEXT` at `tokens`,
    read off a step's view alone: a record states none, so a fit adds it to
    each sample's recorded features (`fit.host`) and a run predicts it. On
    #752's Kimi-K3.1 (TP8 DCP8) a prefill's or middle chunk's pre-launch host
    time (`W_pre`) steps from 2-4 ms to 45-55 ms where its context passes
    about 128k tokens (16384 a DCP rank), on the calibration record and on the
    c=1 and c=8 targets alike, which ``(1, tokens, seqs)`` cannot state."""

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


#: The host entry's key holding launch-path constants: per kind and segment,
#: the constant a forward on each launch path (`path`) takes in place of its
#: law's own, which prices every path it does not name
#: (`fit.host_blocks.refit` fits them).
PATHS = "paths"


def path(view, launch: dict) -> str:
    """The launch path of a forward of the `BatchView` `view` whose launch
    ran `launch`, its launch features (`LaunchFeatures.predict`): a decode's
    CUDA-graph rung, ``rung<r>``, or ``eager`` where it captured none; any
    other forward's ``replay``; then each feature `launch` states true,
    sorted, all joined by ``+``, a feature replacing ``replay``. A fit reads
    it on a sample's view and recorded features, a run on the view it prices
    and the features its provider predicts. DeepSeek-V4.1: a decode
    ``rung16``; a prefill ``replay``, ``eager_body``, ``eager_tail`` or
    ``eager_body+eager_tail``."""
    flags = sorted(f for f, v in launch.items() if v)
    if view.produces_output and not view.prefill:
        head = ["eager" if view.capture_rung is None else f"rung{view.capture_rung}"]
    else:
        head = [] if flags else ["replay"]
    return "+".join(head + flags)
