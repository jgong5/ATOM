# SPDX-License-Identifier: MIT
"""The served tokenizer on a simulated run: ``encode`` and ``decode`` cost LP time.

`compass_run.tokenizer` is what the API server's ``main`` calls on the tokenizer
it serves. Here a run file's ``host`` entry states the `TERM` tokenizer term,
fitted on the fast backend, and the calls are made on the clock owner's thread,
as the event loop makes the final decode of a non-streaming completion.
"""

import ast
import hashlib
import json
import math
import pathlib
import time
import warnings
from types import SimpleNamespace

import pytest

from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.runtime import LPRuntime
from compass.cost.json_file import read_json
from compass.cost.spec.rules import FingerprintMismatch
from compass.engines.atom import run as compass_run
from compass.engines.atom.run import step_grid
from compass.engines.atom.topology import single_engine_table

REPO = pathlib.Path(__file__).resolve().parents[2]
PROMPT_TOKENS, OUTPUT_TOKENS = 1000, 200
TERM = {
    "backend": "fast",
    "fingerprint": "sha256:" + "a" * 64,
    "encode": {"fixed_s": 3.0e-4, "tokens_per_s": 1.7e6},
    "encode_batch": {"fixed_s": 3.0e-4, "tokens_per_s": 1.7e6},
    "decode": {"fixed_s": 1.5e-4, "tokens_per_s": 2.55e6},
}
#: `TERM` with the segment tokenizer call's own work.
FULL = TERM | {"segment": {"fixed_s": 9.0e-4, "tokens_per_s": 4.0e6}}
#: `FULL` with the segment tokenizer's stored-prefix search too.
SEARCHED = FULL | {"segment": FULL["segment"] | {"chars_per_s": 2.5e9}}


class _Tokenizer:
    is_fast = True

    def encode(self, text):
        return list(range(len(text)))

    def decode(self, ids):
        return "x" * len(ids)


class _GrantAll:
    def send(self, msg):
        self.t = msg[1]

    def recv(self):
        return self.t, {}


def _run_file(monkeypatch, tmp_path, run: dict) -> dict:
    run = {"bound_s": 600.0} | run
    path = tmp_path / "run.json"
    path.write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(path))
    return run


@pytest.fixture
def run_file(monkeypatch, tmp_path):
    _run_file(monkeypatch, tmp_path, {"host": {"tokenizer": TERM}})


@pytest.fixture
def rt():
    rt = LPRuntime(
        LpId("frontend"),
        single_engine_table(admission_s=0.54e-3, ipc_s=0.001, stream_s=0.002),
        _GrantAll(),
    )
    clock.install(rt)
    rt.start_run()
    yield rt
    clock.install(None)


def _charges(tok, rt) -> tuple[float, float]:
    """The LP seconds one request's encode and its output's decode cost."""
    ids = tok.encode("p" * PROMPT_TOKENS)
    encoded = rt.now
    assert tok.decode(ids[:OUTPUT_TOKENS]) == "x" * OUTPUT_TOKENS
    return encoded, rt.now - encoded


def test_on_a_run_encode_and_decode_advance_the_lp_clock(run_file, rt):
    tok = _Tokenizer()
    compass_run.tokenizer(tok, None)
    encoded, decoded = _charges(tok, rt)
    print(f"\none request: encode {encoded!r} s, decode {decoded!r} s of LP time")
    encode, decode = TERM["encode"], TERM["decode"]
    assert encoded == pytest.approx(
        encode["fixed_s"] + PROMPT_TOKENS / encode["tokens_per_s"]
    )
    assert decoded == pytest.approx(
        decode["fixed_s"] + OUTPUT_TOKENS / decode["tokens_per_s"]
    )


INGRESS = {"fixed_s": 1.0e-3, "per_byte_s": 9.0e-9, "workers": 16}


def test_behind_an_ingress_the_prompt_encode_is_free_and_the_decode_is_charged(
    monkeypatch, tmp_path, rt
):
    """A server behind an encoding ingress took each prompt's ids: the run
    prices the encode on the traffic LP, so the server's own encode of the
    client's body charges nothing, in ``encode``, ``encode_batch``, the segment
    tokenizer's own work and its search alike; its decode still charges its
    term."""
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from atom.model_engine import segment_tokenizer

    cls = segment_tokenizer.SegmentTokenizer
    monkeypatch.setattr(cls, "_encode_cached", vars(cls)["_encode_cached"])
    monkeypatch.setattr(
        segment_tokenizer, "_shared_chars", segment_tokenizer._shared_chars
    )
    monkeypatch.setattr(segment_tokenizer, "_MIN_CACHED_CHARS", 0)
    monkeypatch.setattr(segment_tokenizer, "_VERIFY_FIRST", 0)
    _run_file(
        monkeypatch, tmp_path, {"host": {"tokenizer": SEARCHED}, "ingress": INGRESS}
    )
    backend = Tokenizer(WordLevel({"a": 0, "b": 1, "c": 2}, unk_token="a"))
    backend.pre_tokenizer = Whitespace()
    backend.add_special_tokens([AddedToken("<sep>", special=True)])
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    seg = cls.maybe_create(tok, 1 << 20)  # the engine is built before the wrap
    compass_run.tokenizer(tok, None)

    tok.encode("a b c")
    tok._tokenizer.encode_batch(["a a", "b b b"])
    # A two-segment prompt, then one sharing its first segment.
    seg.encode("a a a<sep>b b")
    seg.encode("a a a<sep>b b<sep>c")
    assert rt.now == 0.0
    tok.decode([0] * OUTPUT_TOKENS)
    decode = SEARCHED["decode"]
    assert rt.now == pytest.approx(
        decode["fixed_s"] + OUTPUT_TOKENS / decode["tokens_per_s"]
    )


def test_with_no_run_file_the_tokenizer_is_left_as_it_is(monkeypatch):
    monkeypatch.delenv(compass_run.ENV, raising=False)
    tok = _Tokenizer()
    compass_run.tokenizer(tok, None)
    assert vars(tok) == {}


@pytest.mark.parametrize("run", [{"host": {"laws": {}}}, {}], ids=["entry", "none"])
def test_with_no_tokenizer_term_the_tokenizer_is_left_as_it_is(
    monkeypatch, tmp_path, rt, run
):
    _run_file(monkeypatch, tmp_path, run)
    tok = _Tokenizer()
    compass_run.tokenizer(tok, None)
    assert vars(tok) == {} and _charges(tok, rt) == (0.0, 0.0)


def test_a_term_fitted_on_another_backend_is_refused(run_file):
    tok = _Tokenizer()
    tok.is_fast = False
    with pytest.raises(
        ValueError,
        match="fitted on the fast backend and the server loaded the slow one",
    ):
        compass_run.tokenizer(tok, None)


@pytest.mark.parametrize(
    "term",
    [
        {k: v for k, v in TERM.items() if k != "fingerprint"},
        TERM | {"backend": "rust"},
        TERM | {"encode": {"fixed_s": 3.0e-4}},
        TERM | {"decode": {"fixed_s": 1.5e-4, "tokens_per_s": 0.0}},
        TERM | {"derate": 1.0},
    ],
    ids=["no-fingerprint", "other-backend-name", "no-rate", "zero-rate", "derate"],
)
def test_a_tokenizer_term_a_charge_would_misread_is_refused(
    monkeypatch, tmp_path, term
):
    _run_file(monkeypatch, tmp_path, {"host": {"tokenizer": term}})
    with pytest.raises(ValueError, match="host's tokenizer is"):
        compass_run.spec()


@pytest.mark.parametrize("backend, ok", [("slow", True), ("fast", False)])
def test_a_slow_tokenizer_term_states_no_fingerprint(
    monkeypatch, tmp_path, backend, ok
):
    """A slow tokenizer loads no tokenizer.json (Kimi-K3.1's tiktoken one), so the
    record names none and the host law fitted on it states a null fingerprint,
    which a run takes; a fast tokenizer's term must name its tokenizer.json."""
    term = TERM | {"backend": backend, "fingerprint": None}
    _run_file(monkeypatch, tmp_path, {"host": {"tokenizer": term}})
    if ok:
        assert compass_run.spec()["host"]["tokenizer"]["fingerprint"] is None
    else:
        with pytest.raises(ValueError, match="host's tokenizer is"):
            compass_run.spec()


def test_each_kind_of_call_is_charged_its_own_term_a_flat_decode_inside_its_tokens(
    monkeypatch, tmp_path, rt
):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    several = {"fixed_s": 1.0e-3, "tokens_per_s": 1.0e4}
    flat = {"fixed_s": 2.0e-5, "tokens": [1, 9]}
    term = TERM | {"encode_batch": several, "decode": flat}
    _run_file(monkeypatch, tmp_path, {"host": {"tokenizer": term}})
    tok = _Tokenizer()
    tok._tokenizer = Tokenizer(WordLevel({"a": 0}, unk_token="a"))
    tok._tokenizer.pre_tokenizer = Whitespace()
    compass_run.tokenizer(tok, None)

    def cost(call, *args):
        start = rt.now
        call(*args)
        return rt.now - start

    one = cost(tok._tokenizer.encode_batch, ["a a"])
    assert one == pytest.approx(TERM["encode"]["fixed_s"] + 2 / 1.7e6)
    batch = cost(tok._tokenizer.encode_batch, ["a a", "a a a"])
    assert batch == pytest.approx(1.0e-3 + 5 / 1.0e4)
    assert cost(tok.decode, [0] * 9) == pytest.approx(2.0e-5)
    assert cost(tok.decode, [0] * 10) == 0.0
    assert rt.refusals == [
        "tokenizer:decode of 10 tokens, outside the 1 to 9 tokens its decode was "
        + "fitted on"
    ]


def test_a_segment_tokenizer_call_is_charged_its_own_work_over_the_ids_it_encoded(
    monkeypatch, tmp_path, rt
):
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from atom.model_engine import segment_tokenizer

    cls = segment_tokenizer.SegmentTokenizer
    monkeypatch.setattr(cls, "_encode_cached", vars(cls)["_encode_cached"])
    # Every prompt takes the cache, and none is checked with a plain encode.
    monkeypatch.setattr(segment_tokenizer, "_MIN_CACHED_CHARS", 0)
    monkeypatch.setattr(segment_tokenizer, "_VERIFY_FIRST", 0)
    several = {"fixed_s": 1.0e-3, "tokens_per_s": 1.0e4}
    term = FULL | {"encode_batch": several}
    _run_file(monkeypatch, tmp_path, {"host": {"tokenizer": term}})
    backend = Tokenizer(WordLevel({"a": 0, "b": 1, "c": 2}, unk_token="a"))
    backend.pre_tokenizer = Whitespace()
    backend.add_special_tokens([AddedToken("<sep>", special=True)])
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    seg = cls.maybe_create(tok, 1 << 20)  # the engine is built before the wrap
    compass_run.tokenizer(tok, None)

    def cost(prompt):
        start = rt.now
        assert seg.encode(prompt).tolist() == backend.encode(prompt).ids
        return rt.now - start

    own, one = term["segment"], term["encode"]
    # Two segments of five ids in one encode_batch, then none, then one of one id.
    assert cost("a a a<sep>b b") == pytest.approx(
        several["fixed_s"] + 5 / 1.0e4 + own["fixed_s"] + 5 / own["tokens_per_s"]
    )
    assert cost("a a a<sep>b b") == pytest.approx(own["fixed_s"])
    assert cost("a a a<sep>b b<sep>c") == pytest.approx(
        one["fixed_s"] + 1 / one["tokens_per_s"] + own["fixed_s"] + 1 / 4.0e6
    )


def test_a_segment_tokenizer_call_is_charged_each_stored_prompt_its_search_compares(
    monkeypatch, tmp_path, rt
):
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from atom.model_engine import segment_tokenizer

    cls = segment_tokenizer.SegmentTokenizer
    monkeypatch.setattr(cls, "_encode_cached", vars(cls)["_encode_cached"])
    monkeypatch.setattr(
        segment_tokenizer, "_shared_chars", segment_tokenizer._shared_chars
    )
    # Every prompt takes the cache unchecked, and its first two characters bucket it.
    monkeypatch.setattr(segment_tokenizer, "_MIN_CACHED_CHARS", 0)
    monkeypatch.setattr(segment_tokenizer, "_VERIFY_FIRST", 0)
    monkeypatch.setattr(segment_tokenizer, "_PREFIX_KEY_CHARS", 2)
    # Only the search costs anything.
    free = {"fixed_s": 0.0, "tokens_per_s": 1e30}
    term = TERM | {"encode": free, "encode_batch": free}
    term["segment"] = free | {"chars_per_s": 100.0}
    _run_file(monkeypatch, tmp_path, {"host": {"tokenizer": term}})
    backend = Tokenizer(WordLevel({"a": 0, "b": 1, "c": 2, "d": 3}, unk_token="a"))
    backend.pre_tokenizer = Whitespace()
    backend.add_special_tokens([AddedToken("<sep>", special=True)])
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    seg = cls.maybe_create(tok, 1 << 20)  # the engine is built before the wrap
    compass_run.tokenizer(tok, None)

    def cost(prompt):
        start = rt.now
        assert seg.encode(prompt).tolist() == backend.encode(prompt).ids
        return rt.now - start

    # Each prompt is compared with every prompt this run's own tokenizer stored
    # in its bucket, "a a<sep>" (8 characters) shared with each: none, one, two;
    # and none in another bucket.
    prompts = ("a a<sep>b<sep>", "a a<sep>c<sep>", "a a<sep>d", "b b<sep>a<sep>")
    assert [cost(p) for p in prompts] == pytest.approx([0, 8 / 100, 16 / 100, 0])


@pytest.mark.parametrize(
    "term",
    [
        FULL | {"segment": FULL["segment"] | {"chars_per_s": 0.0}},
        FULL | {"encode": FULL["encode"] | {"chars_per_s": 2.5e9}},
    ],
    ids=["zero-search-rate", "search-rate-off-segment"],
)
def test_a_search_rate_is_a_segment_term_s_and_positive(monkeypatch, tmp_path, term):
    _run_file(monkeypatch, tmp_path, {"host": {"tokenizer": term}})
    with pytest.raises(ValueError, match="host's tokenizer is"):
        compass_run.spec()


class _LoadedFrom(_Tokenizer):
    """A fast tokenizer loaded from a model directory, as ``from_pretrained``
    records it."""

    def __init__(self, directory):
        self.name_or_path = str(directory)


def _model_dir(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "tokenizer.json").write_text('{"version": "1.0"}')
    return model, "sha256:" + hashlib.sha256(b'{"version": "1.0"}').hexdigest()


def test_a_tokenizer_json_other_than_the_fitted_one_warns(run_file, tmp_path):
    model, loaded = _model_dir(tmp_path)
    with pytest.warns(FingerprintMismatch) as caught:
        compass_run.tokenizer(_LoadedFrom(model), None)
    message = str(caught[0].message)
    print(f"\n{message}")
    assert TERM["fingerprint"] in message and loaded in message


def test_the_fitted_tokenizer_json_is_silent(monkeypatch, tmp_path):
    model, loaded = _model_dir(tmp_path)
    term = TERM | {"fingerprint": loaded}
    _run_file(monkeypatch, tmp_path, {"host": {"tokenizer": term}})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compass_run.tokenizer(_LoadedFrom(model), None)


def test_a_server_charges_the_entry_fitted_under_its_engine_config(
    monkeypatch, tmp_path, rt
):
    # Two entries, one per engine config; this server's config keys the second.
    slow = {"fixed_s": 1.0, "tokens_per_s": 1.0}
    intake = {"fixed_s": 2.0e-3, "per_byte_s": 4.0e-9}
    hosts = [
        {"key": {"engine": {"side": "P"}}, "tokenizer": TERM | {"encode": slow}},
        {"key": {"engine": {"side": "D"}}, "tokenizer": TERM, "http_intake": intake},
    ]
    _run_file(monkeypatch, tmp_path, {"host": hosts})
    monkeypatch.setattr(compass_run, "_frontend_host", None)
    with pytest.raises(ValueError, match="none was resolved for this server's"):
        compass_run.http_intake()
    monkeypatch.setattr(step_grid, "keyed", lambda config: {"side": "D"})
    tok = _Tokenizer()
    compass_run.tokenizer(tok, None)
    encoded, _ = _charges(tok, rt)
    assert encoded == pytest.approx(
        TERM["encode"]["fixed_s"] + PROMPT_TOKENS / TERM["encode"]["tokens_per_s"]
    )
    assert compass_run.http_intake() == (2.0e-3, 4.0e-9, 2.0e-3)


@pytest.mark.parametrize(
    "host, named",
    [
        (None, ["http_intake", "tokenizer"]),
        ({"tokenizer": SEARCHED}, ["http_intake"]),
        (
            {"tokenizer": {k: v for k, v in SEARCHED.items() if k != "encode_batch"}},
            ["http_intake", "tokenizer.encode_batch"],
        ),
        ({"tokenizer": TERM}, ["http_intake", "tokenizer.segment"]),
        (
            {"tokenizer": FULL, "http_intake": {"fixed_s": 0.0, "per_byte_s": 0.0}},
            ["tokenizer.segment.chars_per_s"],
        ),
        (
            {"tokenizer": SEARCHED, "http_intake": {"fixed_s": 0.0, "per_byte_s": 0.0}},
            [],
        ),
    ],
    ids=["no-entry", "no-intake", "no-batch", "no-segment", "no-search", "both"],
)
def test_the_summary_names_each_term_the_run_charged_nothing_for(
    monkeypatch, tmp_path, host, named
):
    run = {
        "admission_s": 0.54e-3,
        "ipc_s": 0.001,
        "stream_s": 0.002,
        "clock_endpoint": "inproc:unused",
        "out_dir": str(tmp_path),
    }
    run = _run_file(monkeypatch, tmp_path, run | ({"host": host} if host else {}))
    authority = compass_run._RecordingAuthority(run)
    authority.started = authority.finished = time.monotonic()
    monkeypatch.setattr(compass_run, "_authority", authority)
    compass_run._hand_in(run, compass_run.ENGINE.name, [])
    frontend = LPRuntime(compass_run.FRONTEND, compass_run.channel_table(run), None)
    frontend.now = math.inf
    frontend.loop = SimpleNamespace(executor=SimpleNamespace(refusals=[]))
    monkeypatch.setattr(clock, "_installed", frontend)
    assert compass_run.frontend_done(SimpleNamespace(close=lambda: None))
    summary = json.loads((tmp_path / compass_run.SUMMARY_FILE).read_text())
    print(f"\n  uncharged: {summary['uncharged_host_terms']}")
    assert summary["uncharged_host_terms"] == named


@pytest.mark.parametrize(
    "law", sorted(p.name for p in (REPO / "scripts/compass/laws").glob("*.json.xz"))
)
def test_every_committed_law_file_charges_both_terms(monkeypatch, tmp_path, law):
    host = read_json(REPO / "scripts/compass/laws" / law)["host"]
    _run_file(monkeypatch, tmp_path, {"host": host})
    compass_run.spec()
    assert compass_run.http_intake() is not None
    assert host["tokenizer"]["backend"] == "fast"


def test_the_server_wraps_its_tokenizer_after_the_delta_reuse_probe():
    """The probe decodes at startup, before the run has traffic; a charged
    decode there waits on a clock that no request will advance."""
    tree = ast.parse((REPO / "atom/entrypoints/openai/api_server.py").read_text())

    def body(name):
        f = next(
            f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name
        )
        return [ast.unparse(s) for s in f.body]

    def first(text, name="main"):
        return next(i for i, s in enumerate(body(name)) if text in s)

    # The probe runs where the stream dispatcher is set up.
    assert first("enable_delta_reuse(", "_setup_stream_dispatch") >= 0
    assert first("_setup_stream_dispatch(") < first("compass_run.tokenizer(")
