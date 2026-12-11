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

Under `SHORT_ENV` set to ``1``, an opt-in read by the labels, the host fit and
the simulated host alike, every provider `stated` gives also declares `SHORT`,
a feature read off a step's view alone (`short_value`): log2 of `SHORT_REF`
over an output prefill's tokens, 0 at or past it and on any other forward. No
record states it: a label adds it to its sample's launch features, as a run's
provider predicts it. The host fit offers it to no held-out choice: the laws
`SHORT_LAWS` name take it as a column, and no other law, nor `dummy`'s, does.
Qwen3.8-Flash-Next's launch (TP1, eager prefill) runs longer the fewer tokens
a prefill forward computes: on its step B calibration record (g40, 11-26) an
output prefill's `W_launch` label is 84.6 ms (p50) at 64 tokens or fewer on one
row, 76-77 ms from 257 to 2,048 tokens and 68 ms at 8k-16k, alike on its G0
smoke (g52), its JIT sweep (g53) and its c=1 and c=8 targets (g27). The law on
``(1, tokens, seqs)`` came out 69.6 ms flat, fitted by the 1,330 8k+ output
prefills, and `step_linear_fit._jit` cut 26 of the 30 one-row ones of 64 tokens
or fewer, and 41 of the 383 of 512 or fewer, as first-use JIT compiles. On the
targets nearly every request's last chunk is such a one-row remainder past its
64-token prefix anchor, so each simulated TTFT came out about 15 ms short.
Unset or ``0``, no provider, record, key or law changes.
"""

import collections
import dataclasses
import functools
import math
import os

from atom.compass.backends import mono
from atom.compass.backends.shape import sum_tokens

#: The host key's engine-config field holding a recording runner's graph sets:
#: ``architecture``, ``token``, each phase's token-graph buckets, ``request``,
#: each request graph's keys, and the provider's own (`LaunchFeatures.recorded`).
GRAPHS = "launch_graphs"
#: The variable that, set to ``1``, gives every provider `stated` gives the
#: derived feature `SHORT` (`ShortLaunch`); unset or ``0`` none, any other
#: value refused.
SHORT_ENV = "COMPASS_HOST_SHORT_LAUNCH"
#: The derived feature `ShortLaunch` declares (`short_value`).
SHORT = "short_log2"
#: The tokens `SHORT` counts down from, ATOM's default prefill chunk
#: (`max_num_batched_tokens` 16384): an output prefill of this many tokens or
#: more reads 0.
SHORT_REF = 16384
#: The host laws, ``(kind, segment)``, that take `SHORT` as a column under
#: `SHORT_ENV`; no other law is offered it.
SHORT_LAWS = (("prefill", "W_launch"),)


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
    `ForwardMode.decide` settles, runs a DP dummy's tail where its group's
    runs (`group_tail`), and runs body and tail eagerly on a step its group
    needs eager (`group_needs_eager`: a score workspace too small for one
    band, an image prefill). A step ATOM runs eagerly for a reason a view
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
        # A step some rank's attention backend refuses a graph for runs
        # eagerly as one group, its tail included (`ForwardMode.decide`,
        # `graphable`).
        eager = view.group_needs_eager
        body = eager or all(n < tokens for n in graphs["token"]["prefill"])
        return {
            "eager_body": float(body),
            "eager_tail": float(tail and (eager or [running_bs, True] not in decoder)),
        }


class ShortLaunch(LaunchFeatures):
    """A provider, `base`, with `SHORT` declared too: its install, recorded
    sets and observations are `base`'s, since no record states `SHORT`; its
    prediction adds `short_value`."""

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


class Mono(LaunchFeatures):
    """A provider, `base`, with DeepSeek-V4.1's mono decode route (ROCm/ATOM
    #4032) as three more features (`backends.mono.FEATURES`): whether a step's
    target ran on the mono kernels, whether its MoE ran on MegaMoE inside
    them, and whether its DSpark draft block did. A recording runner whose
    model ATOM wrapped for it observes them and states its runners' plan
    summary in the graph sets under `backends.mono.KEY` (`parity.mono`);
    `predict` is `backends.mono.route` of a step's view under that summary's
    routing, the widths its runners refused included."""

    def __init__(self, base: LaunchFeatures) -> None:
        self.base = base
        self.features = (*base.features, *mono.FEATURES)

    def predict(self, view, graphs: dict) -> dict[str, float]:
        own = self.base.predict(view, graphs) if self.base.features else {}
        routing = mono.routing_of(graphs[mono.KEY])
        return {**own, **mono.features(mono.route(routing, view))}


def short_on() -> bool:
    """Whether `SHORT_ENV` is on: ``1`` on, ``0`` or unset off, any other
    refused."""
    value = os.environ.get(SHORT_ENV) or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{SHORT_ENV}={value!r} is not 0 or 1")
    return value == "1"


def short_value(view) -> float:
    """`SHORT` of a step of the `BatchView` `view`: log2 of `SHORT_REF` over
    its tokens (`sum_tokens`, at least 1) on an output prefill, a step that
    produces output and holds a prefill row, not a DP dummy; 0 at or past
    `SHORT_REF` and on any other step."""
    if not view.produces_output or not view.prefill or view.dp_dummy:
        return 0.0
    return max(0.0, math.log2(SHORT_REF / max(sum_tokens(view.requests), 1)))


def with_short(launch: dict, view) -> dict:
    """A record line's launch features `launch` for a sample of the view
    `view`: under `SHORT_ENV` with `SHORT` added, its `short_value`; else as
    they are."""
    return {**launch, SHORT: short_value(view)} if short_on() else launch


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
    if graphs and mono.KEY in graphs:
        base = Mono(base)
    own = LongContext(base, long_tokens) if long_tokens else base
    return (ShortLaunch(own) if short_on() else own), graphs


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
    ``eager_body+eager_tail``. `SHORT`, a count read off the view, names no
    path."""
    flags = sorted(f for f, v in launch.items() if v and f != SHORT)
    if view.produces_output and not view.prefill:
        head = ["eager" if view.capture_rung is None else f"rung{view.capture_rung}"]
    else:
        head = [] if flags else ["replay"]
    return "+".join(head + flags)
