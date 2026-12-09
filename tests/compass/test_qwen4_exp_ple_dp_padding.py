# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""PLE metadata of a decode the DP group pads past what this rank scheduled.

Under data parallelism a rank that decodes beside a prefilling peer cannot
replay a request graph (`ForwardMode.decide`: the group replays only when every
rank decodes), so it decodes eagerly at the group's ladder rung, `running_bs`.
Its GDN state slots cover only the requests it scheduled
(`prepare_gdn_metadata`), and the PLE windows share those slots, so PLE has to
address the same requests. Seen in a Qwen3.8 DP2 run: rank 0 decoded 138
requests at rung 256 beside rank 1's two-request prefill and raised
"PLE ngram_context must be [requests, ngram_size - 1]". A group whose every rank
decodes eagerly pads the same way, and an idle rank's dummy decode holds no
slot at all.

The Triton launches are replaced with no-ops: every check covered here runs on
the host before a launch, so the test needs no GPU.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("triton")
pytest.importorskip("aiter.ops.enum", exc_type=ImportError)


def _import_engine_modules():
    """Import the builder, the PLE ops and the model on a host with no driver.

    aiter resolves the GPU arch and its FP8 dtype when its modules are
    imported. A host with no driver has neither: the arch probe falls back to
    jax, and the FP8 dtype comes out as uint8, whose finfo the QSA module
    takes at import. Nothing here launches a kernel, so lend MI355X's (gfx950)
    arch and FP8 dtype for the imports and put both back afterwards.
    """
    from aiter.ops.triton.utils._triton import arch_info
    from aiter.utility import dtypes

    fp8 = dtypes.fp8
    lent_arch = arch_info._CACHED_ARCH is None
    lent_fp8 = not fp8.is_floating_point
    if lent_arch:
        arch_info._CACHED_ARCH = "gfx950"
    if lent_fp8:
        dtypes.fp8 = torch.float8_e4m3fn
    try:
        from atom.model_ops.attentions import qwen4_exp_attn
        from atom.model_ops.attentions.token_layout import batch_ids
        from atom.model_ops.qwen4_exp.ops import ple
        from atom.models import qwen4_exp

        return qwen4_exp_attn, batch_ids.build_cu_seqlens, ple, qwen4_exp
    finally:
        if lent_arch:
            arch_info._CACHED_ARCH = None
        if lent_fp8:
            dtypes.fp8 = fp8


qwen4_exp_attn, build_cu_seqlens, ple_ops, qwen4_exp = _import_engine_modules()

from atom.utils.forward_context import ForwardMode  # noqa: E402

NGRAM = 3  # Qwen3.8-Flash-Next's ngram_size: a two-token history window
HEADS = 8
EOS = 2
MTP_K = 2  # --num-speculative-tokens 2: a decode runs q = 3 rows a request
Q = MTP_K + 1
MAX_BS = 256
PAD = -1
CHANNELS, KERNEL, DILATION = 4, 4, 1
HIDDEN = 16
LADDER = [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 48, 64, 128, 256]
EAGER = [0]  # `ModelRunner.capture_sizes` under --enforce-eager


class _NoLaunch:
    """A Triton kernel whose launch (`kernel[grid](...)`) only counts."""

    def __init__(self):
        self.launches = 0

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches += 1

        return launch


@pytest.fixture
def launches(monkeypatch):
    kernels = {}
    for name in (
        "_advance_ngram_state_kernel",
        "_ngram_ids_kernel",
        "_conv",
        "_update",
    ):
        kernels[name] = _NoLaunch()
        monkeypatch.setattr(ple_ops, name, kernels[name])
    return kernels


def _builder():
    builder = object.__new__(qwen4_exp_attn.Qwen4ExpMetadataBuilder)
    builder.ngram_context_len = NGRAM - 1
    history = (KERNEL - 1) * DILATION
    builder.model_runner = SimpleNamespace(
        ple_ngram_state=torch.full((2 * MAX_BS, NGRAM - 1 + MTP_K), EOS),
        ple_conv_state=torch.zeros(2 * MAX_BS, CHANNELS, history + MTP_K),
        forward_vars={
            "ple_has_initial_state": SimpleNamespace(
                gpu=torch.ones(MAX_BS, dtype=torch.bool)
            )
        },
    )
    return builder


def _cu_seqlens(lengths, running_bs):
    """`prepare_query_metadata`'s `cu_seqlens_q`: the rows past the scheduled
    requests repeat the last offset."""
    cu = np.zeros(MAX_BS + 1, dtype=np.int32)
    build_cu_seqlens(np.asarray(lengths, dtype=np.int32), running_bs, out=cu)
    return torch.from_numpy(cu)


def _decode_metadata(scheduled, running_bs):
    """An MTP decode's metadata as `prepare_gdn_metadata` leaves it: state slots
    and accepted counts sliced to the scheduled requests, the query prefix
    published out to `running_bs`."""
    slots = torch.full((MAX_BS, MTP_K + 1), PAD, dtype=torch.int32)
    slots[:scheduled] = torch.arange(scheduled * (MTP_K + 1), dtype=torch.int32).view(
        scheduled, MTP_K + 1
    )
    return SimpleNamespace(
        cu_seqlens_q=_cu_seqlens([MTP_K + 1] * scheduled, running_bs),
        gdn_metadata=SimpleNamespace(
            spec_state_indices_tensor=slots[:scheduled],
            non_spec_state_indices_tensor=None,
            non_spec_state_indices_in_tensor=None,
            num_accepted_tokens=torch.ones(MAX_BS, dtype=torch.int32)[:scheduled],
        ),
    )


def _prefill_metadata(query_lens, running_bs):
    """A prefill's: non-spec slots for its requests, the query prefix out to
    `running_bs` for the draft pass that follows."""
    scheduled = len(query_lens)
    slots = torch.full((MAX_BS,), PAD, dtype=torch.int32)
    slots[:scheduled] = torch.arange(10, 10 + scheduled, dtype=torch.int32)
    return SimpleNamespace(
        cu_seqlens_q=_cu_seqlens(query_lens, running_bs),
        gdn_metadata=SimpleNamespace(
            spec_state_indices_tensor=None,
            non_spec_state_indices_tensor=slots[:scheduled],
            non_spec_state_indices_in_tensor=slots[:scheduled],
            num_accepted_tokens=None,
        ),
    )


def _run_ple_ops(ple, num_tokens):
    """`Qwen4ExpPLELayer.forward_with_state`'s PLE ops, up to their launches."""
    input_ids = torch.arange(num_tokens, dtype=torch.int64)
    context = ple_ops.advance_ngram_state(
        input_ids,
        ple.query_start_loc,
        ple.ngram_state,
        ple.state_indices_in,
        ple.state_indices_out,
        ple.has_initial_state,
        EOS,
        history_width=NGRAM - 1,
        num_accepted_tokens=ple.num_accepted_tokens,
    )
    heads = (NGRAM - 1) * HEADS
    ngram_ids = ple_ops.compute_ngram_ids(
        input_ids,
        ple.query_start_loc,
        context,
        torch.ones(NGRAM, dtype=torch.int64),
        torch.full((heads,), 1000, dtype=torch.int64),
        torch.arange(heads, dtype=torch.int64) * 1000,
        NGRAM,
        HEADS,
        EOS,
    )
    conv = ple_ops.dilated_causal_conv1d(
        torch.zeros(num_tokens, CHANNELS),
        torch.zeros(CHANNELS, KERNEL),
        ple.conv_state,
        ple.query_start_loc,
        ple.state_indices_in,
        ple.state_indices_out,
        ple.has_initial_state,
        DILATION,
        ple.num_accepted_tokens,
    )
    return context, ngram_ids, conv


def _decide(monkeypatch, scheduled, peer, capture_sizes=LADDER, enforce_eager=False):
    """`ForwardMode.decide` for this rank's decode of `scheduled` requests at
    q = 3, beside a DP2 peer whose row of the step's sync is `peer`: its
    tokens, requests, prefill flag, eager flag and final prefill requests."""
    peer = torch.tensor(peer, dtype=torch.int32)

    def all_gather(gathered, local, group=None):
        gathered[0].copy_(local)
        gathered[1].copy_(peer)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    batch = SimpleNamespace(
        has_prefill=False,
        total_tokens_num=scheduled * Q,
        total_seqs_num=scheduled,
        final_prefill_requests=lambda: 0,
    )
    return ForwardMode.decide(
        batch=batch,
        dp_size=2,
        dp_group=None,
        enforce_eager=enforce_eager,
        step_needs_eager=False,
        capture_sizes=np.asarray(capture_sizes, dtype=np.int32),
        is_block_drafter=False,
        tbo_on=False,
        local_tbo=(False, False, 0, 0),
        max_seqlen_q=Q,
        running_tokens_per_dp_rank=np.zeros(2, dtype=np.int32),
    )


class _PLELayer:
    """The decoder layer's PLE as `Qwen4ExpDecoderLayer._apply_ple` calls it,
    running the PLE ops' own checks with the launches stubbed: with state over
    the metadata it is handed, or without state over one request's rows and
    context, as `Qwen4ExpPLELayer.forward` builds its windows."""

    short_conv_dilation = NGRAM
    ple_embedding = SimpleNamespace(eos_token_id=EOS)

    def __init__(self):
        self.paths = []

    def forward_with_state(self, hidden_states, input_ids, metadata):
        self.paths.append("state")
        _run_ple_ops(metadata, hidden_states.shape[0])
        return torch.zeros_like(hidden_states)

    def __call__(self, hidden_states, input_ids, query_start_loc, ngram_context):
        self.paths.append("stateless")
        num_tokens = hidden_states.shape[0]
        requests = query_start_loc.numel() - 1
        slots = torch.arange(requests, dtype=torch.int32)
        heads = (NGRAM - 1) * HEADS
        ple_ops.compute_ngram_ids(
            input_ids,
            query_start_loc,
            ngram_context,
            torch.ones(NGRAM, dtype=torch.int64),
            torch.full((heads,), 1000, dtype=torch.int64),
            torch.arange(heads, dtype=torch.int64) * 1000,
            NGRAM,
            HEADS,
            EOS,
        )
        ple_ops.dilated_causal_conv1d(
            torch.zeros(num_tokens, CHANNELS),
            torch.zeros(CHANNELS, KERNEL),
            torch.zeros(requests, CHANNELS, (KERNEL - 1) * DILATION),
            query_start_loc,
            slots,
            slots,
            torch.zeros(requests, dtype=torch.bool),
            DILATION,
        )
        return torch.zeros_like(hidden_states)


def _apply_ple(monkeypatch, ple_metadata, num_tokens):
    """`Qwen4ExpDecoderLayer._apply_ple` over `num_tokens` rows, the step's
    forward context holding `ple_metadata`; returns the PLE paths it ran."""
    context = SimpleNamespace(attn_metadata=SimpleNamespace(ple_metadata=ple_metadata))
    monkeypatch.setattr(qwen4_exp, "get_forward_context", lambda: context)
    layer = SimpleNamespace(ple=_PLELayer())
    hidden_states = torch.zeros(num_tokens, HIDDEN)
    out = qwen4_exp.Qwen4ExpDecoderLayer._apply_ple(
        layer, hidden_states, torch.zeros(num_tokens, dtype=torch.int64)
    )
    assert out.shape == hidden_states.shape
    return layer.ple.paths


@pytest.mark.parametrize(
    "scheduled,running_bs",
    [
        (138, 256),  # the DP2 run's rank 0, beside its peer's 2-request prefill
        (3, 4),
        (1, 2),
        (4, 4),  # on its own rung, as every TP-only eager decode is
    ],
)
def test_eager_decode_padded_to_the_dp_rung_addresses_its_scheduled_requests(
    launches, scheduled, running_bs
):
    builder = _builder()
    num_tokens = scheduled * (MTP_K + 1)

    ple = builder._finish_ple(_decode_metadata(scheduled, running_bs), running_bs)
    # Before the fix this raised the run's ValueError from `compute_ngram_ids`.
    context, ngram_ids, conv = _run_ple_ops(ple, num_tokens)

    requests = ple.state_indices_out.numel()
    assert requests == scheduled
    assert ple.query_start_loc.numel() == requests + 1
    assert ple.state_indices_in.numel() == requests
    assert ple.has_initial_state.numel() == requests
    assert ple.num_accepted_tokens.numel() == requests
    # Every row this rank runs belongs to an addressed request; the requests
    # left out were zero long, on PAD slots.
    assert int(ple.query_start_loc[-1]) == num_tokens
    assert int(ple.state_indices_out.min()) >= 0
    assert context.shape == (requests, NGRAM - 1)
    assert ngram_ids.shape == (num_tokens, (NGRAM - 1) * HEADS)
    assert conv.shape == (num_tokens, CHANNELS)
    assert launches["_ngram_ids_kernel"].launches == 1
    assert launches["_update"].launches == 1


def test_the_dp2_step_decide_settles_then_ple_addresses(monkeypatch, launches):
    """The failing step end to end on the host: rank 0 decodes 138 requests
    (q = 3) while rank 1 prefills two (8 + 59 tokens). `ForwardMode.decide`
    runs rank 0 eagerly at the group's rung 256; PLE must still address 138."""
    scheduled = 138
    mode = _decide(monkeypatch, scheduled, peer=[67, 2, 1, 0, 2])
    assert not mode.is_prefill and not mode.use_cudagraph
    assert (mode.running_bs, mode.running_tokens) == (256, scheduled * Q)

    ple = _builder()._finish_ple(
        _decode_metadata(scheduled, mode.running_bs), mode.running_bs
    )
    context, ngram_ids, _ = _run_ple_ops(ple, mode.running_tokens)
    assert context.shape == (scheduled, NGRAM - 1)
    assert ngram_ids.shape[0] == mode.running_tokens


@pytest.mark.parametrize(
    "capture_sizes,enforce_eager",
    [(EAGER, True), (LADDER[:6], False)],  # --enforce-eager; past the top size
)
def test_an_all_decode_step_run_eagerly_addresses_this_ranks_requests(
    monkeypatch, launches, capture_sizes, enforce_eager
):
    """Every rank decodes, but the group runs eagerly at its largest batch:
    this rank's 3 requests run 21 rows beside its peer's 7. PLE addresses the 3
    with state; the rows past them are padding."""
    scheduled = 3
    mode = _decide(
        monkeypatch, scheduled, [7 * Q, 7, 0, 0, 0], capture_sizes, enforce_eager
    )
    assert not mode.is_prefill and not mode.use_cudagraph
    assert (mode.running_bs, mode.running_tokens) == (7, 7 * Q)

    ple = _builder()._finish_ple(
        _decode_metadata(scheduled, mode.running_bs), mode.running_bs
    )

    assert _apply_ple(monkeypatch, ple, mode.running_tokens) == ["state"]
    assert ple.query_start_loc.tolist() == [0, Q, 2 * Q, 3 * Q]
    assert ple.state_indices_out.numel() == scheduled


def test_an_idle_ranks_eager_dummy_decode_runs_ple_without_state(
    monkeypatch, launches
):
    """Under --enforce-eager an idle rank decodes a dummy batch of the group's
    3 requests' rows, 9, beside its decoding peer. GDN holds no slot for it, so
    the layer runs PLE over those rows without state, as on a dummy prefill."""
    mode = _decide(monkeypatch, 0, [3 * Q, 3, 0, 0, 0], EAGER, enforce_eager=True)
    assert not mode.is_prefill and not mode.use_cudagraph
    assert (mode.running_bs, mode.running_tokens) == (3, 3 * Q)

    ple = _builder()._finish_ple(_decode_metadata(0, mode.running_bs), mode.running_bs)

    # With zero-request metadata this raised "PLE nonempty tokens require at
    # least one request" from `compute_ngram_ids`.
    assert _apply_ple(monkeypatch, ple, mode.running_tokens) == ["stateless"]
    assert ple is None


def test_the_prefilling_peers_prefix_cached_chunks_were_consistent(launches):
    """The peer's batch in that step -- two prefix-cached continuations of 8 and
    59 new tokens at `running_bs` 256 -- addresses its two requests."""
    builder = _builder()
    query_lens = [8, 59]

    ple = builder._finish_ple(_prefill_metadata(query_lens, 256), len(query_lens))

    assert ple.state_indices_out.numel() == len(query_lens)
    assert ple.query_start_loc.tolist() == [0, 8, 67]
    context, ngram_ids, _ = _run_ple_ops(ple, sum(query_lens))
    assert context.shape == (len(query_lens), NGRAM - 1)
    assert ngram_ids.shape[0] == sum(query_lens)


def test_a_captured_decode_keeps_its_full_width(launches):
    """Capture builds every slot view at the graph's batch: the padding rows
    stay addressed, on PAD slots, as before."""
    builder = _builder()
    bs, scheduled = 8, 5
    md = _decode_metadata(scheduled, bs)
    # `_build_gdn_capture_metadata`: the slot views are `[:bs]`.
    full = torch.full((MAX_BS, MTP_K + 1), PAD, dtype=torch.int32)
    full[:scheduled] = md.gdn_metadata.spec_state_indices_tensor
    md.gdn_metadata.spec_state_indices_tensor = full[:bs]
    md.gdn_metadata.num_accepted_tokens = torch.ones(bs, dtype=torch.int32)

    ple = builder._finish_ple(md, bs)

    assert ple.state_indices_out.numel() == bs
    assert ple.query_start_loc.numel() == bs + 1
    assert ple.state_indices_out[scheduled:].tolist() == [PAD] * (bs - scheduled)
