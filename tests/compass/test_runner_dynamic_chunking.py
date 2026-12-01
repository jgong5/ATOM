# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated run keeps `--enable-dynamic-chunking` on (#2567): every device
time ATOM's `DynamicChunkingWorker` reads, each startup sweep forward and each
sampled prefill, is the installed backend's price of the forward it brackets,
a sweep forward's priced as running no attention (`skips_attention`).

The run is the PP head of a pipeline of two, its TP rank 0 on a step stub
pricing half the stack: `CompassModelRunner` over the ATOM `ModelRunner`
methods it reaches, composed from source as `test_dp_step_max` composes it,
since importing the engine's runner needs a driver. ATOM's own `Scheduler`
schedules for it, and ATOM's own `EngineCore._poll_dynamic_chunking_calibration`
polls it, one batch in flight as the head's loop runs them. No device.
"""

import ast
from dataclasses import astuple
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import MockConfig
from test_runner_non_allocating import ATOM_RUNNER, PACKAGE, _classes

from atom.compass.backends.shape import NO_ATTENTION, BatchView, RequestShape
from atom.compass.backends.step_linear import StepLinearBackend, StepLinearLaw
from atom.compass.backends.step_stub import Coefficients, StepStubBackend
from atom.compass.runner.overrides import (
    HostEvent,
    NonAllocatingRunner,
    RunnerRefusal,
    install_cost_backend,
)
from atom.compass.runner.step_output import DeferredTokenStream
from atom.model_engine.dynamic_chunking import (
    DYNAMIC_CHUNKING_POLL_STEPS,
    ChunkSizePredictor,
    chunk_alignment,
)
from atom.model_engine.dynamic_chunking_worker import DynamicChunkingWorker
from atom.model_engine.engine_core import EngineCore
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

BLOCK, BUDGET, MIN_CHUNK, PROMPT, SMOOTH = 16, 2048, 256, 8192, 0.75
#: The whole model's terms, in ATOM's latency form: the cached query term is
#: twice the query square, as `2 L x + x^2` reads a prefix twice.
STUB = Coefficients(
    prefill_step=2.0e-3,
    prefill_token=4.0e-6,
    prefill_query_square=1.0e-10,
    prefill_query_cached=2.0e-10,
)
#: The head's share of the stack's layers, then of its paged layers.
SHARE = (0.5, 0.5)
#: ATOM's predictor on the stub's terms for the head, in milliseconds.
TERMS = ChunkSizePredictor(
    quadratic_coeff=STUB.prefill_query_square * SHARE[1] * 1000,
    linear_coeff=STUB.prefill_token * SHARE[0] * 1000,
    constant_coeff=STUB.prefill_step * SHARE[0] * 1000,
)
#: ATOM's `ModelRunner` methods the head reaches: the two dynamic-chunking RPCs
#: and the PP flush its sweep drains through.
REACHED = ("profile_dynamic_chunking", "take_dynamic_chunking_fit", "flush_pp_send")
#: A step linear law of the stub's terms and a history term, its four features
#: inside its held-out hull wherever they lie in [0, 1e12].
BOX = {"facets": [[-(i == j) for j in range(4)] + [0] for i in range(4)]}
BOX["facets"] += [[i == j for j in range(4)] + [-1e12] for i in range(4)]
LAW = {
    "provenance": "the stub's terms",
    "prefill": {
        "coefficients": {
            "step": STUB.prefill_step,
            "tokens": STUB.prefill_token,
            "query_square": STUB.prefill_query_square,
            "query_cached": STUB.prefill_query_cached,
            "history": 1.0e-9,
        },
        "hull": BOX,
        "held_out": {"hull": BOX},
    },
    "decode": {},
}


def _compass_runner_class():
    atom_runner = _classes(ATOM_RUNNER)["ModelRunner"]
    atom_runner.body = [
        n
        for n in atom_runner.body
        if isinstance(n, ast.FunctionDef) and n.name in REACHED
    ]
    namespace = {"NonAllocatingRunner": NonAllocatingRunner}
    compass_runner = _classes(PACKAGE / "model_runner.py")["CompassModelRunner"]
    exec(ast.unparse(atom_runner), namespace)  # noqa: S102
    exec(ast.unparse(compass_runner), namespace)  # noqa: S102
    return namespace["CompassModelRunner"]


CompassModelRunner = _compass_runner_class()


@pytest.fixture(autouse=True)
def on_host(monkeypatch):
    """The device events a runner on the host makes (`start_on_host`)."""
    monkeypatch.setattr(torch.cuda, "Event", HostEvent)


def head(backend=None):
    """TP rank 0 of the PP head of two, its sweep sized at the token budget,
    which is what `warmup_max_tokens` answers at DP 1. Its send to the next
    stage, which needs the model's output keys, is `test_pp_launch_send`'s."""
    r = object.__new__(CompassModelRunner)
    r.config = MockConfig(
        pipeline_parallel_size=2,
        enable_dynamic_chunking=True,
        max_model_len=2 * PROMPT,
        parallel_config=SimpleNamespace(
            data_parallel_size=1, data_parallel_rank=0, pipeline_parallel_rank=0
        ),
    )
    r.rank, r.label, r.block_size = 0, "pp0", BLOCK
    r.capture_sizes_np, r.enforce_eager = np.array([0], dtype=np.int32), True
    r.running_tokens_per_dp_rank = np.zeros(1, dtype=np.int32)
    r.tbo_decode_graphs = False
    r.attn_metadata_builder = SimpleNamespace(step_needs_eager=lambda batch: False)
    r._token_stream = DeferredTokenStream([7], deferred=False)
    r.hf_text_config = SimpleNamespace(vocab_size=1000)
    r.warmup_max_tokens = lambda: BUDGET
    r._pp_pending_send = None
    r._pp_send = lambda batch, seconds: None
    r._dynamic_chunking = DynamicChunkingWorker(r)
    install_cost_backend(r, backend or StepStubBackend(STUB, stage_share=SHARE))
    return r


def serve(r, requests):
    """`requests` prompts of `PROMPT` tokens served one after another by
    ATOM's scheduler on `r`, each a sole prefill; the scheduler and every
    chunk as (history, tokens, the predictor installed when it was sized)."""
    scheduler = Scheduler(
        MockConfig(
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=2 * PROMPT // BLOCK,
            max_num_batched_tokens=BUDGET,
            max_model_len=2 * PROMPT,
            pipeline_parallel_size=2,
            enable_dynamic_chunking=True,
            dynamic_chunking_smooth_factor=SMOOTH,
            dynamic_chunking_min_chunk_size=MIN_CHUNK,
            parallel_config=SimpleNamespace(data_parallel_rank=0),
        )
    )
    engine = SimpleNamespace(
        label="pp0",
        scheduler=scheduler,
        _dynamic_chunking_enabled=True,
        _dynamic_chunking_poll_countdown=DYNAMIC_CHUNKING_POLL_STEPS,
        runner_mgr=SimpleNamespace(
            call_func=lambda name, *args, wait_out=False: getattr(r, name)(*args)
        ),
    )
    chunks = []
    for i in range(requests):
        prompt = list(range(100 * i, 100 * i + PROMPT))
        params = SamplingParams(max_tokens=1)
        scheduler.add(Sequence(prompt, BLOCK, sampling_params=params))
        while not scheduler.is_finished():
            batch, seqs = scheduler.schedule()
            history, tokens = batch.num_cached_tokens[0], batch.num_scheduled_tokens[0]
            chunks.append((history, tokens, scheduler.dynamic_chunk_predictor))
            out = r.forward(batch)
            scheduler.mark_pp_inflight(batch)
            EngineCore._poll_dynamic_chunking_calibration(engine)
            scheduler.release_pp_inflight(batch)
            if batch.produces_output():
                scheduler.postprocess(list(seqs.values()), out, batch=batch)
    return scheduler, chunks


def test_a_step_stub_pp2_run_chunks_as_atoms_predictor_on_the_stubs_terms():
    """The named result. The startup fit, over sweep forwards priced without
    attention and charged to no host, is the stub's per-token and step terms;
    the fit the head installs is the stub's terms, both to rounding; every
    chunk after it is the size ATOM's predictor on those terms gives, and the
    feature stays on. At history 0 the equal-latency chunk is the budget
    itself, so `predict`'s truncation turns on a fit's last bit there."""
    r = head()
    r.compass_host = "a host no sweep forward reaches"

    fit = r.profile_dynamic_chunking()
    del r.compass_host
    scheduler, chunks = serve(r, 8)

    assert fit == pytest.approx(
        {"linear_coeff": TERMS.linear_coeff, "constant_coeff": TERMS.constant_coeff},
        rel=1e-9,
    )
    installed = scheduler.dynamic_chunk_predictor
    assert installed is not None and scheduler.dynamic_chunking_active
    assert astuple(installed) == pytest.approx(astuple(TERMS), rel=1e-9, abs=1e-15)
    sized = [(h, n) for h, n, model in chunks if model is not None]
    expected = []
    for history, _ in sized:
        limit = TERMS.predict(
            history_len=history,
            base_chunk_size=BUDGET,
            smooth_factor=SMOOTH,
            alignment=chunk_alignment(BLOCK),
            max_chunk_size=BUDGET,
            min_chunk_size=MIN_CHUNK,
        )
        expected.append((history, min(PROMPT - history, limit or BUDGET)))
    assert [c for c in sized if c[0]] == [c for c in expected if c[0]]
    step = chunk_alignment(BLOCK)
    assert {n for h, n in sized if not h} <= {BUDGET, BUDGET - step}
    assert len({n for _, n in sized}) > 3 and min(n for _, n in sized) < BUDGET


@pytest.mark.parametrize(
    "backend",
    [StepStubBackend(STUB), StepLinearBackend(StepLinearLaw(LAW))],
    ids=["step-stub", "step-linear"],
)
def test_a_view_that_skips_attention_counts_its_attention_features_zero(backend):
    """Its query square, cached query and history terms are 0 s, its others as
    priced with attention, and each notes the price as estimated."""
    row = (RequestShape(512, 4608, False),)

    attended = backend.price(BatchView(row)).terms
    swept = backend.price(BatchView(row, skips_attention=True)).terms

    zero = {"prefill.query_square", "prefill.query_cached", "prefill.history"}
    assert [t.name for t in swept] == [t.name for t in attended]
    assert [t.seconds for t in swept] == [
        0.0 if t.name in zero else t.seconds for t in attended
    ]
    assert all(t.seconds for t in attended)
    assert all(t.provenance.detail.endswith(f"; {NO_ATTENTION}") for t in swept)
    assert not any(NO_ATTENTION in t.provenance.detail for t in attended)
    assert not any(t.provenance.validated for t in swept)
    linear = isinstance(backend, StepLinearBackend)
    assert all(t.provenance.validated == linear for t in attended)


def test_another_backend_refuses_a_sweep_forward():
    """Checked beside the stage share: a backend that does not read
    `skips_attention` would price the sweep's attention, which no forward of
    it runs."""

    class StageOnly(StepStubBackend):
        reads_skips_attention = False

    r = head(StageOnly(STUB, stage_share=SHARE))

    with pytest.raises(RunnerRefusal) as refused:
        r.profile_dynamic_chunking()
    assert str(refused.value) == (
        "--enable-dynamic-chunking fits its chunk overhead to a startup sweep of "
        "dummy prefills, which run no attention, and StageOnly prices no forward "
        "without attention"
    )
    assert not r._sweeping
