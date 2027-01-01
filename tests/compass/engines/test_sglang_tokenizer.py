# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's tokenizer on the clock: a run file's ``tokenizer`` term charges the
API server's encodes and decodes to the frontend LP, once the app has started,
and the detokenizer's and the scheduler's decodes to their own.

The CPU tests run the constructor hooks `plugin.general` registers, over
stand-ins for SGLang's modules and a real fast tokenizer of one id a word. The
last tests run SGLang's own encodes and decodes on Qwen3-8B's tokenizer, where
SGLang imports and the files are there.
"""

import asyncio
import contextlib
import functools
import importlib.util
import itertools
import math
import os
import sys
import warnings
from array import array
from types import SimpleNamespace as NS
from unittest import mock

import pytest
from test_sglang_pd import (  # noqa: F401 - two are fixtures
    PD,
    SINGLE,
    _publish,
    _serve,
    registered,
    sgl,
)
from test_sglang_plugin_ranks import PORTS, Socket
from test_vllm_renderer import QWEN3_8B_ENV, _GrantAll, _Loop
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from compass.core import clock_transport
from compass.core import loop as compass_loop
from compass.core import runtime as clock
from compass.engines.sglang import plugin
from compass.pricing.step.tokenizer import fingerprint

FRONTEND = plugin.MANAGERS + "tokenizer_manager.TokenizerManager.__init__"
DETOKENIZER = plugin.MANAGERS + "detokenizer_manager.DetokenizerManager.__init__"
SCHEDULER = plugin.MANAGERS + "scheduler.Scheduler.__init__"
CHAT_JOB = min(plugin.REQUEST_JOBS)
TERM = {
    "backend": "fast",
    "fingerprint": "sha256:0",
    "encode": {"fixed_s": 1e-3, "tokens_per_s": 1e5},
    "encode_batch": {"fixed_s": 2e-3, "tokens_per_s": 1e6},
    "decode": {"fixed_s": 5e-4, "tokens_per_s": 1e4, "tokens": [1, 64]},
    "decode_batch": {"fixed_s": 1e-3, "row_s": 1e-4, "tokens_per_s": 1e5},
}
FLAGS = {
    "skip_tokenizer_init": False,
    "enable_dynamic_batch_tokenizer": False,
    "tokenizer_backend": "huggingface",
}


def _host(term) -> dict:
    return {"host": {"key": "k", "tokenizer": term}}


HOST = _host(TERM)


def _without(*kinds) -> dict:
    return {k: v for k, v in TERM.items() if k not in kinds}


def _tokenizer():
    """A fast tokenizer that encodes n words to n ids."""
    tok = Tokenizer(models.WordLevel({"x": 0}, unk_token="x"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=tok)


def _app(startup=lambda: None):
    """An app of the API server whose startup calls `startup`."""

    @contextlib.asynccontextmanager
    async def lifespan(app):
        startup()
        yield {}

    app = mock.MagicMock()
    app.router.lifespan_context = lifespan
    return app


@pytest.fixture
def grants(monkeypatch):
    """Every runtime a hook installs is on a clock that grants all it asks."""
    monkeypatch.setattr(clock_transport, "connect", lambda *_: _GrantAll())
    monkeypatch.setattr(compass_loop, "_parts", {})
    monkeypatch.setenv(compass_loop.LP_PLACE_ENV, "0")
    monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
    yield
    clock.install(None)


@pytest.fixture
def construct(sgl, registered, grants, monkeypatch):  # noqa: F811 - the fixtures
    """`construct(target, host, app)`: the runtime and tokenizer of a manager
    built under `target`'s hook, in a run whose file states `host`."""
    module = NS(__name__="parallel_prompt_encode", _parallel_ok=None)
    entrypoints = "sglang.srt.entrypoints"
    monkeypatch.setitem(
        sys.modules, entrypoints + ".openai", NS(parallel_prompt_encode=module)
    )

    def construct(target, host=HOST, app=None, mode="null"):
        run = SINGLE if mode == "null" else PD
        _serve(sgl, run | host, {"disaggregation_mode": mode})
        server = NS(app=app or _app())
        monkeypatch.setitem(sys.modules, entrypoints, NS(http_server=server))
        manager = NS(
            tokenizer=_tokenizer(),
            recv_from_scheduler=Socket(),
            recv_from_detokenizer=Socket(),
        )
        registered[target][0](lambda *_: None, manager, None, PORTS)
        return clock.installed(), manager.tokenizer

    construct.split = module
    return construct


def _seconds(rt, call, *args, **kwargs) -> float:
    before = rt.read_clock()
    call(*args, **kwargs)
    return rt.read_clock() - before


def _in_server(rt, app, requests) -> None:
    """Run the coroutine function `requests` on the event loop and the station
    of the frontend's runtime `rt`, once `app` has started."""
    loop = _Loop(rt)
    ex = compass_loop.SimExecutor(loop)
    loop.executor = loop._selector.executor = ex
    loop.set_default_executor(ex)

    async def main():
        async with app.router.lifespan_context(app):
            ex.start_run()
            await requests()

    try:
        loop.run_until_complete(main())
    finally:
        ex.shutdown(wait=True)
        loop.close()


async def _job(rt, job) -> tuple:
    """What `job`, run as a chat request's conversion, returns, and its seconds
    on the station."""

    def named():
        return job()

    module, method = CHAT_JOB.split(".OpenAI")
    named.__module__, named.__qualname__ = module, "OpenAI" + method
    before = rt.read_clock()
    made = await asyncio.get_running_loop().run_in_executor(None, named)
    return made, rt.read_clock() - before


def test_a_batch_of_three_streams_advances_the_detokenizer_s_clock(construct):
    rt, tok = construct(DETOKENIZER)
    assert tok.batch_decode([[0] * 5] * 3) == ["x x x x x"] * 3
    tok.batch_decode([[0] * 6] * 3)
    assert str(rt.me) == "detokenizer"
    assert rt.read_clock() == pytest.approx(2.93e-3)


@pytest.mark.parametrize("target", [DETOKENIZER, SCHEDULER])
@pytest.mark.parametrize("mode, seconds", [("prefill", 1e-3), ("decode", 2e-3)])
def test_each_process_of_a_pair_charges_the_term_of_its_side(
    construct, target, mode, seconds
):
    listed = [
        {"key": {"disaggregation_mode": m}, "tokenizer": TERM | {"decode": decode}}
        for m, decode in (
            ("prefill", {"fixed_s": 1e-3}),
            ("decode", {"fixed_s": 2e-3}),
        )
    ]
    rt, tok = construct(target, {"host": listed}, mode=mode)
    assert _seconds(rt, tok.decode, [0] * 3) == pytest.approx(seconds)


def test_one_row_is_priced_as_a_decode_however_it_is_passed(construct):
    rt, tok = construct(DETOKENIZER)
    ids = [0] * 5
    for call, given in ((tok.batch_decode, [ids]), (tok.decode, ids)):
        assert _seconds(rt, call, given) == pytest.approx(1e-3)
    assert _seconds(rt, tok.decode, 0) == pytest.approx(6e-4)


def test_a_scheduler_s_decode_is_charged_once_by_tp_rank_0(
    sgl, construct  # noqa: F811 - the fixture
):
    host = _host(TERM | {"decode": {"fixed_s": 1e-3}})
    rt, tok = construct(SCHEDULER, host)
    assert _seconds(rt, tok.decode, array("q", [0] * 3)) == pytest.approx(1e-3)
    assert str(rt.me) == "scheduler"
    clock.install(None)
    sgl.parallel.tp_rank = 1
    rt, tok = construct(SCHEDULER, host)
    assert rt is None and "decode" not in vars(tok)


def test_the_frontend_charges_each_call_once_the_app_has_started(construct):
    calls = []
    app = _app(lambda: calls.append(tok("x x")))
    rt, tok = construct(FRONTEND, app=app)
    hundred = " ".join(["x"] * 100)
    priced = [
        (lambda: tok.encode(hundred), 2e-3),
        (lambda: tok([hundred]), 2e-3),
        (lambda: tok([hundred] * 3), 2.3e-3),
        (lambda: tok.decode([0] * 5), 1e-3),
        (lambda: tok.batch_decode([[0]] * 3), 1.33e-3),
    ]
    got = []

    async def requests():
        assert calls and rt.read_clock() == 0
        got.extend([_seconds(rt, call) for call, _ in priced])
        got.extend([(await _job(rt, call))[1] for call, _ in priced])

    _in_server(rt, app, requests)
    assert got == pytest.approx([s for _, s in priced] * 2)


def test_what_the_term_does_not_price_is_charged_nothing_and_warned_once(construct):
    rt, tok = construct(DETOKENIZER, _host(_without("decode_batch")))
    assert _seconds(rt, tok.batch_decode, [[0]] * 3) == 0
    with pytest.warns(UserWarning, match="decode of 65 tokens.* 1 to 64") as warned:
        assert _seconds(rt, lambda: [tok.decode([0] * 65) for _ in range(2)]) == 0
    assert len(warned) == 1


async def _nothing():
    pass


@pytest.mark.parametrize(
    "value, splits",
    [(None, True), ("true", True), ("False", False), ("0", False), ("", False)],
)
def test_long_prompts_split_unless_the_environment_says_not(
    construct, monkeypatch, value, splits
):
    if value is not None:
        monkeypatch.setenv("TOKENIZERS_PARALLELISM", value)
    app = _app()
    rt, _ = construct(FRONTEND, app=app)
    _in_server(rt, app, _nothing)
    assert construct.split._parallel_ok is splits


def test_a_split_that_cannot_be_set_is_refused(construct):
    del construct.split._parallel_ok
    app = _app()
    rt, _ = construct(FRONTEND, app=app)
    with pytest.raises(RuntimeError, match="has no _parallel_ok"):
        _in_server(rt, app, _nothing)


@pytest.mark.parametrize("host", [{}, {"host": {"key": "k"}}])
def test_without_a_term_nothing_is_hooked(construct, host):
    app = _app()
    startup = app.router.lifespan_context
    for target in (DETOKENIZER, SCHEDULER, FRONTEND):
        _, tok = construct(target, host, app)
        assert "decode" not in vars(tok)
        assert not vars(tok._tokenizer).get("encode_batch")
    assert app.router.lifespan_context is startup


def _check(sgl, registered, host, server=None):  # noqa: F811 - the fixtures
    vars(sgl.serving).update(FLAGS)
    server = {"disaggregation_mode": "null"} | (server or {})
    _serve(sgl, PD | SINGLE | host, server)
    return _publish(registered)


@pytest.mark.parametrize(
    "host, server, match",
    [
        ({"host": [{}]}, {}, "^host: side None takes the one entry"),
        ({"host": {"key": "k", "ingress": {}}}, {}, "states ingress"),
        (_host(TERM | {"segment": {}}), {}, "states segment"),
        (_host(TERM | {"decode_stream": {"fixed_s": 0}}), {}, "states decode_stream"),
        (_host(TERM | {"decode_batch": {"fixed_s": 0}}), {}, "row_s, the seconds per"),
        *(
            (_host(TERM | {kind: TERM[kind] | bad}), {}, f"tokenizer.{kind} is")
            for kind, bad in (
                ("encode", {"fixed_s": -1e-6}),
                ("encode_batch", {"tokens_per_s": 0}),
                ("decode", {"fixed_s": None}),
                ("decode_batch", {"row_s": math.nan}),
            )
        ),
        (_host(TERM | {"decode": {}}), {}, "tokenizer.decode is"),
        (_host(TERM | {"backend": "slow"}), {}, "tokenizer.backend is 'slow'"),
        (HOST, {"skip_tokenizer_init": True}, "--skip-tokenizer-init"),
        (
            HOST,
            {"enable_dynamic_batch_tokenizer": True},
            "--enable-dynamic-batch-tokenizer",
        ),
        (HOST, {"tokenizer_backend": "fastokens"}, "--tokenizer-backend fastokens"),
    ],
)
def test_what_a_run_cannot_charge_is_refused_by_name(
    sgl, registered, host, server, match  # noqa: F811 - the fixtures
):
    with pytest.raises((TypeError, ValueError), match=match):
        _check(sgl, registered, host, server)


@pytest.mark.parametrize("absent", [(), ("encode", "decode_batch")])
def test_a_server_the_term_prices_starts_warning_of_the_kinds_it_lacks(
    sgl, registered, absent  # noqa: F811 - the fixtures
):
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        _check(sgl, registered, _host(_without(*absent)))
    named = [f"no {', '.join('tokenizer.' + k for k in absent)}:"] if absent else []
    assert len(warned) == len(named)
    assert all(n in str(w.message) for n, w in zip(named, warned, strict=True))


@pytest.fixture
def qwen3_8b(grants):
    """Qwen3-8B's tokenizer files, and a run whose term is fitted on them."""
    path = os.environ.get(QWEN3_8B_ENV)
    if importlib.util.find_spec("sglang") is None or not path:
        pytest.skip(f"needs SGLang and {QWEN3_8B_ENV}, Qwen3-8B's tokenizer files")
    tok = AutoTokenizer.from_pretrained(path)
    term = TERM | {"fingerprint": fingerprint(tok)}
    return NS(
        path=path,
        tok=tok,
        run={"engine": "sglang", "clock_endpoint": "tcp://127.0.0.1:1"} | _host(term),
    )


@pytest.fixture
def frontend(qwen3_8b, monkeypatch):
    """SGLang's tokenizer manager under the frontend's hook, with an app whose
    startup builds SGLang's chat server on it, as SGLang's own does."""
    from fastapi import FastAPI
    from sglang.srt import runtime_context
    from sglang.srt.entrypoints import http_server
    from sglang.srt.entrypoints.openai import parallel_prompt_encode as split
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.parser.template_manager import TemplateManager
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(model_path=qwen3_8b.path, device="cpu")
    runtime_context.publish(args, role="tokenizer")
    manager = object.__new__(TokenizerManager)
    manager.server_args, manager.tokenizer = args, qwen3_8b.tok
    manager.processor = manager.async_dynamic_batch_tokenizer = None
    manager.recv_from_detokenizer = Socket()
    manager.init_model_config()
    template = TemplateManager()
    template.initialize_templates(manager, qwen3_8b.path)

    @contextlib.asynccontextmanager
    async def startup(app):
        app.state.chat = OpenAIServingChat(manager, template)
        yield {}

    # A batch that took 1 s of wall and no CPU time: one that ran serially.
    ticks = itertools.count()
    serial = NS(perf_counter=lambda: next(ticks), process_time=lambda: 0)
    monkeypatch.setattr(split, "time", serial)
    monkeypatch.setattr(split, "_parallel_ok", None)
    monkeypatch.setattr(http_server, "app", FastAPI(lifespan=startup))
    plugin._frontend(qwen3_8b.run)(lambda *_: None, manager, args, PORTS)
    return NS(rt=clock.installed(), manager=manager, app=http_server.app, split=split)


@pytest.mark.parametrize("value, kind", [("true", "encode_batch"), ("false", "encode")])
def test_sglang_s_chat_prompts_are_charged_alike_whatever_the_host_s_speed(
    frontend, monkeypatch, value, kind
):
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

    monkeypatch.setenv("TOKENIZERS_PARALLELISM", value)
    got, want = [], []

    async def requests():
        assert frontend.rt.read_clock() == 0
        for text, priced in (("hi", "encode"), *[("word one\n" * 9000, kind)] * 2):
            chat = [{"role": "user", "content": text}]
            request = ChatCompletionRequest(model="m", messages=chat)
            convert = frontend.app.state.chat._convert_to_internal_request
            job = functools.partial(convert, request)
            (made, _), seconds = await _job(frontend.rt, job)
            got.append(seconds)
            rate, ids = TERM[priced], len(made.input_ids)
            want.append(rate["fixed_s"] + ids / rate["tokens_per_s"])

    _in_server(frontend.rt, frontend.app, requests)
    assert got == pytest.approx(want)


def test_sglang_s_other_frontend_calls_are_charged(frontend):
    manager, tok, got = frontend.manager, frontend.manager.tokenizer, []

    async def requests():
        async def seconds(call):
            before = frontend.rt.read_clock()
            if asyncio.iscoroutine(made := call()):
                await made
            got.append(frontend.rt.read_clock() - before)

        def segments(*texts):
            return frontend.split.encode_prompt_segments(
                tok, texts, {"add_special_tokens": False}
            )

        await seconds(lambda: manager._tokenize_texts("hello there"))
        await seconds(lambda: manager._tokenize_texts(["hello there", "you"]))
        await seconds(lambda: segments("<|im_start|>", "hello there"))
        await seconds(lambda: segments("you", "<|im_end|>", "there", "<|im_end|>"))
        await seconds(lambda: segments("<|im_start|>", "hello there"))  # cached
        for ids in ([5], [5, 6]):
            await seconds(
                lambda ids=ids: manager.detokenize_logprob_tokens(ids, ids, True)
            )

    _in_server(frontend.rt, frontend.app, requests)
    assert got == pytest.approx(
        [1.02e-3, 2.003e-3, 1.02e-3, 2.002e-3, 0, 6e-4, 1.22e-3]
    )


@pytest.mark.parametrize("one_by_one, seconds", [(False, 2.93e-3), (True, 6.3e-3)])
def test_sglang_s_detokenizer_is_charged_for_a_batch(qwen3_8b, one_by_one, seconds):
    from sglang.srt.managers.detokenizer_manager import DetokenizerManager

    manager = object.__new__(DetokenizerManager)
    manager.tokenizer, manager.recv_from_scheduler = qwen3_8b.tok, Socket()
    manager.disable_tokenizer_batch_decode = one_by_one
    manager.trim_matched_stop = lambda *a: a[0]
    wired = functools.partial(plugin._detokenizer_wired, qwen3_8b.run)
    hook = plugin._lp(qwen3_8b.run, plugin._detokenizer, wired)
    hook(lambda *_: None, manager, None, PORTS)
    stream = NS(
        decode_inputs=lambda **_: ([5] * 6, [5] * 5),
        header=NS(skip_special_tokens=True, spaces_between_special_tokens=True),
        step=lambda read_text, surr_text, **_: read_text[len(surr_text) :],
    )
    batch = NS(rids=["a", "b", "c"], finished_reasons=[None] * 3)
    assert manager._decode_batch_token_id_output(batch, [stream] * 3) == ["&"] * 3
    assert clock.installed().read_clock() == pytest.approx(seconds)


@pytest.mark.parametrize(
    "stop, finish_s, stream_s",
    [({"stop": "zz"}, 1e-3, 1e-3), ({"stop_regex": "z+"}, 1e-3, 0), ({}, 0, 0)],
)
def test_sglang_s_stop_check_is_charged_a_decode_a_call(
    qwen3_8b, monkeypatch, stop, finish_s, stream_s
):
    from sglang.srt import runtime_context
    from sglang.srt.hf_transformers import get_tokenizer
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    rank = NS(tp_rank=0, dp_rank=None)
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: rank)
    run = qwen3_8b.run
    run["host"]["tokenizer"]["decode"] = {"fixed_s": 1e-3}
    tok = get_tokenizer(qwen3_8b.path)  # as the scheduler loads its own
    params = SamplingParams(max_new_tokens=64, **stop)
    params.normalize(tok)
    req = Req("r", "", array("q", [5]), params, vocab_size=len(tok))
    manager = NS(tokenizer=tok)
    wired = functools.partial(plugin._scheduler_wired, run)
    plugin._lp(run, plugin._scheduler, wired)(lambda *_: None, manager, None, PORTS)
    req.tokenizer = tok
    req.output_ids.extend([5] * 8)
    rt = clock.installed()
    assert _seconds(rt, req.update_finish_state) == pytest.approx(finish_s)
    assert _seconds(rt, req.check_match_stop_str_prefix) == pytest.approx(stream_s)
    assert not req.finished()
