# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's renderer jobs on the frontend station: each encode and decode
charged its ``tokenizer`` term's price, at ``renderer_num_workers`` servers,
and the output tokens its event loop detokenizes.

This module stands in for vLLM's ``vllm.renderers.base``,
``vllm.renderers.hf`` and ``vllm.v1.engine.detokenizer`` as v0.35.0 shapes
them: the pool every job is handed, the HF renderer's ``_tokenize_prompt`` that
calls no ``super()``, the tokenizer pool that hands each call a deep copy, and
the detokenizer's ``update``. The last tests run vLLM's own renderer and output
processor on Qwen3-8B's tokenizer, where vLLM imports and the files are there.
"""

import asyncio
import contextlib
import copy
import os
import queue
import selectors
import sys
import warnings
from concurrent.futures import Executor, ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace

import pytest

import compass.engines
from compass.core import loop as compass_loop
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.engines.vllm import plugin
from compass.pricing.step.tokenizer import stated_term

#: The directory holding Qwen3-8B's ``config.json`` and tokenizer files.
QWEN3_8B_ENV = "COMPASS_TEST_QWEN3_8B"
ENCODE = {"fixed_s": 1e-3, "tokens_per_s": 1e5}
TERM = {
    "backend": "fast",
    "fingerprint": "sha256:0",
    "encode": ENCODE,
    "decode": {"fixed_s": 2e-3, "tokens_per_s": 1e4},
    "decode_stream": {"fixed_s": 1e-3},
    "block_hash": ENCODE,
}


def make_async(func, executor=None):
    def _async_wrapper(*args, **kwargs):
        return asyncio.get_event_loop().run_in_executor(
            executor, partial(func, *args, **kwargs)
        )

    return _async_wrapper


class _Tokenizer:
    """A fast tokenizer whose text is its token count."""

    is_fast = True
    name_or_path = None

    def __call__(self, text, **kwargs):
        return {"input_ids": list(range(int(text)))}

    def decode(self, ids, **kwargs):
        return "x" * len(ids)

    def apply_chat_template(self, conversation, tokenize=True, **kwargs):
        n = sum(int(m["content"]) for m in conversation)
        return list(range(n)) if tokenize else "x" * n


def maybe_make_thread_pool(tokenizer, copies=1):
    og = copy.copy(tokenizer)
    pool = queue.Queue()
    for _ in range(copies):
        pool.put(copy.deepcopy(og))

    @contextlib.contextmanager
    def borrow():
        tok = pool.get_nowait()
        try:
            yield tok
        finally:
            pool.put(tok)

    class TokenizerPool(tokenizer.__class__):
        def __call__(self, *args, **kwargs):
            with borrow() as tok:
                return tok(*args, **kwargs)

        def decode(self, *args, **kwargs):
            with borrow() as tok:
                return tok.decode(*args, **kwargs)

        def apply_chat_template(self, *args, **kwargs):
            with borrow() as tok:
                return tok.apply_chat_template(*args, **kwargs)

    tokenizer.__class__ = TokenizerPool
    return tokenizer


class _SwappableExecutor(Executor):
    def __init__(self, max_workers):
        self._inner = ThreadPoolExecutor(max_workers)

    def submit(self, fn, /, *args, **kwargs):
        return self._inner.submit(fn, *args, **kwargs)


class BaseRenderer:
    def __init__(self, tokenizer, workers):
        self.tokenizer = tokenizer
        self._executor = _SwappableExecutor(workers)
        self._tokenize_text_prompt_async = make_async(
            self._tokenize_text_prompt, executor=self._executor
        )
        self._async_tokenizer_decode = make_async(self._decode, executor=self._executor)
        maybe_make_thread_pool(self.tokenizer, workers + 1)

    def get_tokenizer(self):
        return self.tokenizer

    def _tokenize_prompt(self, prompt, params):
        return {"prompt_token_ids": self.get_tokenizer()(prompt["prompt"])["input_ids"]}

    def _tokenize_text_prompt(self, prompt, params):
        tokenized = self._tokenize_prompt(prompt, params)
        if params.get("probe") is None:
            return tokenized, False
        probed = self._tokenize_prompt(prompt, params["probe"])
        return tokenized, len(probed["prompt_token_ids"]) > 0

    def _decode(self, *args, **kwargs):
        return self.get_tokenizer().decode(*args, **kwargs)


def tokenize_prompt(tokenizer, prompt, params):
    return {"prompt_token_ids": tokenizer(prompt["prompt"])["input_ids"]}


class BaseHfRenderer(BaseRenderer):
    def _tokenize_prompt(self, prompt, params):
        return tokenize_prompt(self.get_tokenizer(), prompt, params)


def safe_apply_chat_template(model_config, tokenizer, conversation, **kwargs):
    return tokenizer.apply_chat_template(conversation, **kwargs)


class HfRenderer(BaseHfRenderer):
    def __init__(self, tokenizer, workers):
        super().__init__(tokenizer, workers)
        self._apply_chat_template_async = make_async(
            safe_apply_chat_template, executor=self._executor
        )


class IncrementalDetokenizer:
    """vLLM's detokenizer of a request with ``detokenize=False``."""

    def __init__(self):
        self.token_ids = []

    def update(self, new_token_ids, stop_terminated):
        self.token_ids.extend(new_token_ids)


class BaseIncrementalDetokenizer(IncrementalDetokenizer):
    def __init__(self, include_stop_str_in_output=False):
        super().__init__()
        self.include_stop_str_in_output = include_stop_str_in_output

    def update(self, new_token_ids, stop_terminated):
        self.token_ids.extend(new_token_ids)
        return "matched" if new_token_ids else None


# The names vLLM's jobs carry, which the station's registry files them by.
for _fn, _module in (
    (BaseRenderer._tokenize_text_prompt, "vllm.renderers.base"),
    (BaseRenderer._decode, "vllm.renderers.base"),
    (safe_apply_chat_template, "vllm.renderers.hf"),
):
    _fn.__module__ = _module


class _GrantAll:
    """A clock authority that grants every request in full."""

    def send(self, msg):
        self.t = msg[1]

    def recv(self):
        return self.t, {}


class _Selector(selectors.DefaultSelector):
    """Jumps the clock to the next timer once no station job is open."""

    def select(self, timeout=None):
        station = self.executor.station
        if timeout and station is not None and not station.unresolved():
            self.rt.next_event(self.rt.read_clock() + timeout)
            timeout = 0
        return super().select(timeout)


class _Loop(asyncio.SelectorEventLoop):
    def __init__(self, rt):
        self.rt = rt
        rt.loop = self
        super().__init__(_Selector())
        self._selector.rt = rt

    def time(self):
        return self.rt.read_clock()


def _term(run):
    return stated_term(run, plugin.TOKENIZER_KINDS, "vLLM")


def _serve(monkeypatch, base, hf, detokenizer, make, requests, term=TERM, workers=2):
    """Each of `requests`, a renderer's coroutine function, run at t=0 on the
    frontend station of the renderer `make` builds after the plugin hooks
    `base`, `hf` and `detokenizer`, a run file stating the ``tokenizer`` term `term`, and
    ``renderer_num_workers`` `workers`: their completion times, with the
    renderer."""
    for cls, name in (
        (base._SwappableExecutor, "submit"),
        (base.BaseRenderer, "_tokenize_prompt"),
        (base.BaseRenderer, "_decode"),
        (hf.BaseHfRenderer, "_tokenize_prompt"),
        (detokenizer.BaseIncrementalDetokenizer, "update"),
    ):
        monkeypatch.setattr(cls, name, cls.__dict__[name])
    monkeypatch.setattr(hf, "safe_apply_chat_template", hf.safe_apply_chat_template)
    monkeypatch.setitem(compass_loop._parts, "service_jobs", frozenset())
    monkeypatch.setitem(
        compass_loop._parts, "module_service_jobs", plugin.RENDERER_JOBS
    )
    monkeypatch.setenv(compass_loop.LP_PLACE_ENV, "0")
    run = {"engine": "vllm", "host": {"key": "k", "tokenizer": term}}
    serving = plugin._renderer(run, _term(run), base, hf, detokenizer)
    renderer = make(workers)
    table, _ = compass.engines.topology(run)
    rt = clock.LPRuntime(LpId("frontend"), table, _GrantAll())
    loop = _Loop(rt)
    ex = compass_loop.SimExecutor(loop)
    loop.executor = ex
    loop.set_default_executor(ex)
    loop._selector.executor = ex
    model_config = SimpleNamespace(renderer_num_workers=workers)
    app = SimpleNamespace(
        state=SimpleNamespace(
            engine_client=SimpleNamespace(
                renderer=renderer,
                vllm_config=SimpleNamespace(model_config=model_config),
            )
        )
    )

    async def timed(request):
        await request(renderer)
        return loop.time()

    async def run_all():
        serving(app)
        ex.start_run()
        rt.start_run()
        return await asyncio.gather(*map(timed, requests))

    try:
        clock.install(rt)
        return loop.run_until_complete(run_all()), renderer
    finally:
        clock.install(None)
        ex.shutdown(wait=True)
        loop.close()


def _fixture(monkeypatch, requests, **kwargs):
    here = sys.modules[__name__]
    return _serve(
        monkeypatch,
        here,
        here,
        here,
        lambda n: HfRenderer(_Tokenizer(), n),
        requests,
        **kwargs,
    )


def _prompt(text, params=None):
    async def request(renderer):
        return await renderer._tokenize_text_prompt_async(
            {"prompt": text}, params or {}
        )

    return request


def test_three_prompts_complete_at_the_station_width():
    # 1e-3 + 1000/1e5 = 0.011 s each, two servers: the third waits for one.
    with pytest.MonkeyPatch.context() as mp:
        done, _ = _fixture(mp, [_prompt("1000")] * 3)
    assert done == pytest.approx([0.011, 0.011, 0.022])


def test_the_truncation_probe_is_charged_as_a_second_encode():
    with pytest.MonkeyPatch.context() as mp:
        done, _ = _fixture(mp, [_prompt("1000", {"probe": {}})])
    assert done == pytest.approx([0.022])


def test_a_decode_and_a_tokenized_chat_template_are_charged():
    async def decode(renderer):
        return await renderer._async_tokenizer_decode(list(range(10)))

    async def template(renderer):
        conversation = [{"content": "500"}]
        return await renderer._apply_chat_template_async(
            None, renderer.tokenizer, conversation
        )

    async def text(renderer):
        conversation = [{"content": "500"}]
        return await renderer._apply_chat_template_async(
            None, renderer.tokenizer, conversation, tokenize=False
        )

    with pytest.MonkeyPatch.context() as mp:
        done, _ = _fixture(mp, [decode, template, text], workers=3)
    # 2e-3 + 10/1e4; 1e-3 + 500/1e5; a rendered string encodes nothing.
    assert done == pytest.approx([0.003, 0.006, 0.0])


def test_an_encode_is_charged_by_its_characters_too():
    async def template(renderer):
        conversation = [{"content": "500"}]
        return await renderer._apply_chat_template_async(
            None, renderer.tokenizer, conversation
        )

    term = {**TERM, "encode": {**ENCODE, "chars_per_s": 1e3}}
    with pytest.MonkeyPatch.context() as mp:
        done, _ = _fixture(mp, [_prompt("1000"), template], term=term)
    # 1e-3 + 1000/1e5 and the 4 characters of "1000"; 1e-3 + 500/1e5 and the rendered 500.
    assert done == pytest.approx([0.015, 0.506])


def _update(detokenizer, new_token_ids, stop_terminated=False):
    async def request(renderer):
        detokenizer.update(new_token_ids, stop_terminated)

    return request


def test_an_output_slice_charges_the_tokens_it_decodes():
    async def output_slice(renderer):
        detokenizer = BaseIncrementalDetokenizer()
        # What vLLM's update returns, the stop string it matched, is passed on.
        assert detokenizer.update([5, 6, 7], False) == "matched"
        detokenizer.update([8, 9], True)

    with pytest.MonkeyPatch.context() as mp:
        done, _ = _fixture(mp, [output_slice])
    # 3 tokens, and 2 of which the stop token is left out of the text.
    assert done == pytest.approx([4e-3])


@pytest.mark.parametrize(
    "detokenizer, ids, stopped, tokens",
    [
        (BaseIncrementalDetokenizer(True), [8, 9], True, 2),
        (BaseIncrementalDetokenizer(), [9], True, 0),
        (BaseIncrementalDetokenizer(), [], True, 0),
        (BaseIncrementalDetokenizer(), [], False, 0),
        (IncrementalDetokenizer(), [5, 6, 7], False, 0),
    ],
    ids=["stop kept", "stop alone", "empty stop", "empty", "detokenize=False"],
)
def test_an_update_charges_only_the_tokens_it_decodes(
    detokenizer, ids, stopped, tokens
):
    with pytest.MonkeyPatch.context() as mp:
        done, _ = _fixture(mp, [_update(detokenizer, ids, stopped)])
    assert done == pytest.approx([tokens * 1e-3])
    assert detokenizer.token_ids == ids


@pytest.mark.parametrize("lacks", ["encode", "decode", "decode_stream", "block_hash"])
def test_a_kind_the_term_lacks_is_named_in_one_warning_and_not_charged(lacks):
    async def decode(renderer):
        await renderer._async_tokenizer_decode(list(range(10)))

    kinds = {
        "encode": _prompt("1000"),
        "decode": decode,
        "decode_stream": _update(BaseIncrementalDetokenizer(), [5, 6, 7]),
        "block_hash": _update(BaseIncrementalDetokenizer(), []),  # an engine core's
    }
    term = {k: v for k, v in TERM.items() if k != lacks}
    with (
        pytest.MonkeyPatch.context() as mp,
        pytest.warns(UserWarning, match=rf"states no tokenizer\.{lacks}:") as caught,
    ):
        done, _ = _fixture(mp, [kinds[lacks]], term=term)
    assert done == [0.0]
    assert len(caught) == 1


def test_a_term_of_every_kind_warns_of_none():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run = {"host": {"key": "k", "tokenizer": TERM}}
        assert _term(run) == TERM


def test_without_a_term_no_update_is_hooked():
    update = BaseIncrementalDetokenizer.update
    with pytest.MonkeyPatch.context() as mp:
        _fixture(mp, [_prompt("1")], term=None)
        assert BaseIncrementalDetokenizer.update is update


def test_without_a_tokenizer_term_the_jobs_run_uncharged():
    with pytest.MonkeyPatch.context() as mp:
        done, _ = _fixture(mp, [_prompt("1000")] * 3, term=None)
    assert done == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    "host, match",
    [
        ([{"key": "a"}, {"key": "b"}], "a host entry per engine config"),
        ({"key": "k", "intake": {}}, "host entry states intake"),
        (
            {"key": "k", "tokenizer": {**TERM, "encode_batch": ENCODE}},
            "tokenizer term states encode_batch",
        ),
        ({"key": "k", "tokenizer": {**TERM, "segment": ENCODE}}, "states segment"),
        *(
            (
                {"key": "k", "tokenizer": {**TERM, kind: {**ENCODE, "chars_per_s": n}}},
                rf"tokenizer.{kind} is",
            )
            for kind, n in (("encode", 0), ("decode", 1e6), ("block_hash", 1e6))
        ),
        *(
            (
                {"key": "k", "tokenizer": {**TERM, "decode_stream": rate}},
                "tokenizer.decode_stream is",
            )
            for rate in (
                ENCODE,
                {},
                None,
                {"tokens_per_s": 1e5},
                1e-6,
                {"fixed_s": -1e-6},
                {"fixed_s": float("nan")},
                {"fixed_s": 10**400},
            )
        ),
    ],
)
def test_a_host_entry_the_renderer_does_not_charge_is_refused(host, match):
    with pytest.raises((TypeError, ValueError), match=match):
        _term({"engine": "vllm", "host": host})


def test_an_engine_that_charges_no_characters_refuses_their_rate():
    term = {"backend": "fast", "encode": {**ENCODE, "chars_per_s": 1e6}}
    with pytest.raises(ValueError, match="on vLLM's encode alone"):
        stated_term({"host": {"key": "k", "tokenizer": term}}, ("encode",), "SGLang")


def test_a_term_fitted_on_the_slow_backend_is_refused_as_serving_starts():
    with pytest.MonkeyPatch.context() as mp, pytest.raises(ValueError, match="slow"):
        _fixture(mp, [_prompt("1")], term={**TERM, "backend": "slow"})


def test_the_width_cannot_change_once_the_run_started():
    loop = asyncio.new_event_loop()
    ex = compass_loop.SimExecutor(loop)
    try:
        ex.width = 2
        ex.start_run()
        assert len(ex.station.free) == 2
        with pytest.raises(RuntimeError, match="froze"):
            ex.width = 3
    finally:
        ex.shutdown()
        loop.close()


def _serve_qwen3_8b(monkeypatch, requests):
    """`_serve` on vLLM's own modules and Qwen3-8B's tokenizer."""
    base = pytest.importorskip("vllm.renderers.base")
    hf = pytest.importorskip("vllm.renderers.hf")
    detokenizer = pytest.importorskip("vllm.v1.engine.detokenizer")
    model = os.environ.get(QWEN3_8B_ENV)
    if not (model and os.path.isfile(os.path.join(model, "tokenizer.json"))):
        pytest.skip(f"{QWEN3_8B_ENV} names no directory with Qwen3-8B's tokenizer")
    from vllm.config import ModelConfig, ParallelConfig
    from vllm.tokenizers import get_tokenizer

    from compass.pricing.step.tokenizer import fingerprint

    def make(workers):
        # The renderer reads only these two; a VllmConfig needs a device.
        config = SimpleNamespace(
            model_config=ModelConfig(model=model, renderer_num_workers=workers),
            parallel_config=ParallelConfig(),
        )
        return hf.HfRenderer(config, get_tokenizer(model))

    term = {**TERM, "fingerprint": fingerprint(get_tokenizer(model))}
    return _serve(monkeypatch, base, hf, detokenizer, make, requests, term=term)


def test_vllm_renderer_on_qwen3_8b():
    text = " a" * 1000

    async def request(renderer):
        from vllm.renderers.params import TokenizeParams

        params = TokenizeParams(max_total_tokens=None, max_output_tokens=0)
        return await renderer._tokenize_text_prompt_async({"prompt": text}, params)

    with pytest.MonkeyPatch.context() as mp:
        done, renderer = _serve_qwen3_8b(mp, [request] * 3)
    assert len(renderer.tokenizer(text)["input_ids"]) == 1000
    assert done == pytest.approx([0.011, 0.011, 0.022])


def test_vllm_output_processor_on_qwen3_8b():
    texts = {}

    async def output_slice(renderer):
        from vllm import SamplingParams
        from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
        from vllm.v1.engine.output_processor import OutputProcessor

        tokenizer = renderer.tokenizer
        ids = tokenizer(" one two three", add_special_tokens=False)["input_ids"]
        assert len(ids) == 3
        eos = tokenizer.eos_token_id
        stopped = {"new_token_ids": [ids[0], eos], "finish_reason": FinishReason.STOP}
        cases = {
            "whole": ({}, {"new_token_ids": ids}),
            "stopped": ({}, stopped),
            "stop kept": ({"include_stop_str_in_output": True}, stopped),
            "empty": ({}, {"new_token_ids": []}),
            "ids only": ({"detokenize": False}, {"new_token_ids": ids}),
        }
        processor = OutputProcessor(tokenizer, collect_stats=False)
        for name, (params, _) in cases.items():
            request = EngineCoreRequest(
                request_id=name,
                external_req_id=name,
                prompt_token_ids=ids,
                mm_features=None,
                sampling_params=SamplingParams(skip_special_tokens=False, **params),
                pooling_params=None,
                arrival_time=0.0,
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
            )
            processor.add_request(request, None)
        outputs = [EngineCoreOutput(request_id=n, **o) for n, (_, o) in cases.items()]
        made = processor.process_outputs(outputs).request_outputs
        texts.update({o.request_id: o.outputs[0].text for o in made})

    with pytest.MonkeyPatch.context() as mp:
        done, _ = _serve_qwen3_8b(mp, [output_slice])
    assert texts["whole"] == " one two three"
    assert texts["stopped"] == " one"
    assert texts["stop kept"] == " one<|im_end|>"
    assert texts["ids only"] == ""
    # 3 tokens, 1 of 2, 2 of 2, none, and none of the request that takes ids.
    assert done == pytest.approx([6e-3])
