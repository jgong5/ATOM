# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step roofline over Qwen4-Exp's (Qwen3.8-Flash-Next's) modules and its
MTP drafter (#4187): query-sparse attention, the hyper-connections' kernels
over the streams, the grouped and gated norms, the PLE layer, and the drafter
`Qwen4ExpMTP` laid out as a serial drafter (#3984).

`qsa_attention` and `hc_mix` are each checked against a count by hand, on a
machine with no kernel floor, once memory-bound and once compute-bound.
Qwen3.8-Flash-Next's config is its FP8 checkpoint's
(`qwen3_8_flash_next_config.json`), cut to its first four layers (three GDN,
one QSA; the PLE on the second), built at TP 1 with MTP 2, an fp8 KV cache,
bf16 index keys and 64-token blocks on
`tests/compass/machines/mi355x-node1.json`, in a process of its own as
`test_run_modules_mtp` builds its models: every module of the target and the
drafter is classified, and a decode and a prefill price their QSA and stream
terms as counted by hand from the config. Above TP 1, where ATOM shards a
large forward's tokens over the ranks, the model is refused by name.
"""

import dataclasses
import json
import os
import pickle
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from test_backend_step_roofline_v4 import BOUND, _module, machine, view
from test_run_modules_mtp import BUILD, HERE, MI355X, TREE, later, serial, verify

from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView, RequestShape, sum_tokens
from compass.cost.spec import MachineSpec
from compass.cost.work import Work, elementwise
from compass.engines.atom.run import NOW_ENV
from compass.pricing.roofline.step_roofline import (
    UNCLASSIFIED,
    Module,
    StepRooflineBackend,
)

CONFIG = HERE / "qwen3_8_flash_next_config.json"
MACHINE = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
LAYERS = 4
#: The build's ATOM arguments but the model and TP.
ARGS = [
    "--kv_cache_dtype", "fp8", "--index-cache-dtype", "bf16", "--block-size", "64",
    "--method", "mtp", "--num-speculative-tokens", "2",
]  # fmt: skip


def _cost(modules, step, spec):
    cost = StepRooflineBackend(spec, modules).price(step)
    return {t.name: t.seconds for t in (*cost.terms, *cost.draft_terms)}


@BOUND
def test_qsa_scores_every_complete_group_and_attends_at_most_its_selection(spec):
    # 2 heads of 8 over 1 KV head, a budget of 4 tokens in groups of 2, so a
    # selection 5 wide; an indexer of 3 heads of 4 scoring bf16 keys; fp8 K/V.
    qsa = Module("attn", "qsa_attention", (2, 1, 8, 4, 2, 3, 4), "fp8", index="bf16")
    rows = [(3, 10, False), (1, 7, True)]
    keys = scored = 0
    for q, kv, _ in rows:
        for p in range(kv - q + 1, kv + 1):
            keys += min(p, 5)
            scored += p // 2
    # Q read and O written in bf16; each row's K and V from its first query's
    # selection on, a byte an element and a 4-byte scale a token and KV head.
    read = min(10, 3 + 5 - 1) + min(7, 1 + 5 - 1)
    attention = Work({"bf16": 4 * 2 * 8 * keys}, 4 * 2 * 8 * 2 * 2 + read * 2 * 12)
    # Each row's complete groups' compressed keys read once in bf16.
    index = Work({"bf16": 2 * 3 * 4 * scored}, (10 // 2 + 7 // 2) * 4 * 2)

    assert (keys, scored, read) == (20, 16, 12)
    assert _cost([qsa], view(*rows), spec)["roofline.qsa_attention"] == (
        pytest.approx(_module(attention + index, spec))
    )


@BOUND
def test_qsa_under_a_bf16_cache_reads_no_scale_and_is_dense_below_its_budget(spec):
    qsa = Module("attn", "qsa_attention", (2, 1, 8, 4, 2, 3, 4), "bf16", index="bf16")
    # Contexts within the selection's width attend every key before them.
    rows = [(2, 4, False)]
    attention = Work({"bf16": 4 * 2 * 8 * (3 + 4)}, 2 * 2 * 8 * 2 * 2 + 4 * 2 * 8 * 2)
    index = Work({"bf16": 2 * 3 * 4 * (1 + 2)}, 2 * 4 * 2)
    assert _cost([qsa], view(*rows), spec)["roofline.qsa_attention"] == (
        pytest.approx(_module(attention + index, spec))
    )


@BOUND
def test_a_stream_kernel_moves_its_elements_on_the_rows_it_runs(spec):
    mix = Module("hc.mix", "hc_mix", (20, 5))
    logits = dataclasses.replace(mix, name="mixer.mix", logits=True)
    head = dataclasses.replace(mix, name="drafter.mixer.mix", head=True)
    decode = BatchView(
        (RequestShape(3, 9, True), RequestShape(3, 5, True)), produces_output=True
    )
    chunk = BatchView((RequestShape(7, 7, False),), produces_output=False)
    last = BatchView((RequestShape(7, 7, False),), produces_output=True)

    def moved(tokens):
        return _module(Work({}, tokens * 25 * 2), spec)

    assert _cost([mix], decode, spec)["roofline.hc_mix"] == pytest.approx(moved(6))
    assert _cost([mix], chunk, spec)["roofline.hc_mix"] == pytest.approx(moved(7))
    # In compute_logits: every row of a step that samples, none of a chunk.
    assert _cost([logits], decode, spec)["roofline.hc_mix"] == pytest.approx(moved(6))
    assert _cost([logits], last, spec)["roofline.hc_mix"] == pytest.approx(moved(7))
    assert _cost([logits, mix], chunk, spec)["roofline.hc_mix"] == (
        pytest.approx(moved(7))
    )
    # A head's input: the rows the LM head samples, a prefill's last.
    assert _cost([head], last, spec)["roofline.hc_mix"] == pytest.approx(moved(1))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Qwen3.8-Flash-Next's first four layers and its MTP2 drafter on meta at
    TP 1: the walk's modules and the installed backend."""
    root = tmp_path_factory.mktemp("qwen38")
    hf = json.loads(CONFIG.read_text())
    text = hf["text_config"]
    text["num_hidden_layers"] = LAYERS
    text["layer_types"] = text["layer_types"][:LAYERS]
    (root / "model").mkdir()
    (root / "model" / "config.json").write_text(json.dumps(hf))
    argv = [str(root), str(MI355X), str(HERE), "1", *ARGS]
    env = {k: v for k, v in os.environ.items() if k != NOW_ENV}
    done = subprocess.run(
        [sys.executable, "-c", BUILD, *argv],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env={**env, "PYTHONPATH": str(TREE)},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return pickle.loads((root / "built.pkl").read_bytes())


def text():
    return json.loads(CONFIG.read_text())["text_config"]


def test_the_target_and_its_drafter_classify_every_module(built):
    hf, modules = text(), built["modules"]
    h, c = hf["hidden_size"], hf["hc_count"]
    target = [m for m in modules if not m.passes]
    drafted = [m for m in modules if m.passes]
    qsa = [m for m in modules if m.kind == "qsa_attention"]
    by = {m.name: m for m in modules}

    assert built["drafter"] == "Qwen4ExpMTP"
    assert [m.name for m in modules if m.kind == UNCLASSIFIED] == []
    assert {m.passes for m in drafted} == {2}
    dims = (hf["num_attention_heads"], hf["num_key_value_heads"], hf["head_dim"])
    dims += (hf["indexer_budget"], hf["indexer_compress_ratio"])
    dims += (hf["indexer_n_heads"], hf["indexer_head_dim"])
    # One QSA layer in the target's four, at the served fp8 K/V; the drafter's
    # QSA layer keeps bf16 caches of its own.
    assert [(m.name, m.dims, m.fmt, m.index) for m in qsa] == [
        ("model.layers.3.self_attn", dims, "fp8", "bf16"),
        ("drafter.model.layers.0.self_attn", dims, "bf16", "bf16"),
    ]
    # Each layer's two mixes, five kernels each; the drafter's layer mixes and
    # combines apart; the target's last mixer combines and then mixes in
    # compute_logits; the drafter's mixes its head's input.
    layered = [m for m in target if m.layer >= 0 and "hyper_connection" in m.name]
    assert len(layered) == LAYERS * 2 * 5
    assert by["model.layers.0.attn_hyper_connection.input_mix_weight_down"].dims == (
        hf["hc_lowrank"] + c,
        c * h,
    )
    assert by["drafter.model.layers.0.mlp_hyper_connection.hc_norm"].kind == "norm"
    mixer = [m for m in target if m.name.startswith("model.hyper_connection_mixer")]
    assert [m.logits for m in mixer] == [False] + [True] * 5
    head = [m for m in drafted if "hyper_connection_mixer" in m.name]
    assert len(head) == 5 and all(m.head for m in head)
    # The drafter's hidden projection runs on each stream of each token.
    assert by["drafter.model.fc_hidden"].dims == (h, h, c)
    # The PLE layer, its lookup at its embedding width.
    assert by["model.layers.1.ple.ple_embedding"].dims == (hf["ple_embed_dim"],)
    assert by["model.layers.1.ple.conv1d"].kind == "conv"
    # The model's embedding once, though the root holds it twice.
    assert [m.name for m in target if m.kind == "embedding" and m.layer < 0] == [
        "model.embed_tokens"
    ]
    assert type(built["installed"]) is StepRooflineBackend


def _qsa_by_hand(rows, fmt):
    """The QSA layer's kernel bound over `rows` from the config, `fmt` its
    K/V's format."""
    hf = text()
    heads, kv, d = hf["num_attention_heads"], hf["num_key_value_heads"], hf["head_dim"]
    width = hf["indexer_budget"] + hf["indexer_compress_ratio"] - 1
    ratio, ih = hf["indexer_compress_ratio"], hf["indexer_n_heads"]
    idim = hf["indexer_head_dim"]
    keys = scored = read = entries = 0
    for r in rows:
        for p in range(r.context_tokens - r.query_tokens + 1, r.context_tokens + 1):
            keys += min(p, width)
            scored += p // ratio
        read += min(r.context_tokens, r.query_tokens + width - 1)
        entries += r.context_tokens // ratio
    element = 1 if fmt == "fp8" else 2
    scale = 4 if fmt == "fp8" else 0
    moved = sum_tokens(rows) * 2 * heads * d * 2 + read * 2 * kv * (d * element + scale)
    work = Work({"bf16": 4 * heads * d * keys}, moved)
    work += Work({"bf16": 2 * ih * idim * scored}, entries * idim * 2)
    return serial(work, MACHINE)


def _streams_by_hand(tokens, sampled):
    """Every `hc_mix` kernel of the four-layer target over `tokens` rows, its
    last mixer's in compute_logits on them too where `sampled`, each priced
    alone as the roofline prices a module."""
    hf = text()
    h, c, r = hf["hidden_size"], hf["hc_count"], hf["hc_lowrank"]
    wide = c * h

    def one(reads, writes, rows=tokens):
        return serial(elementwise(rows * (reads + writes), reads=1, writes=0), MACHINE)

    # A layer's mix: the pending combine and norm, the scaled SiLU, the mean.
    # The first layer's attention mix and the PLE layer's have no combine
    # pending: their norm reads the streams and writes the normed copy.
    rest = one(r, r) + one(2 * wide, h)
    pending, alone = one(wide + h + c, 2 * wide) + rest, one(wide, wide) + rest
    total = (LAYERS * 2 - 2) * pending + 2 * alone
    # The PLE layer: the pending combine, its gate, its sum, the stream add.
    total += one(wide + h + c, wide) + one(2 * wide + h, wide) + 2 * one(2 * wide, wide)
    total += one(wide + h + c, wide)  # the last mixer's combine
    if sampled:
        total += one(r, r) + one(2 * wide, h)  # its mix in compute_logits
    return total


@pytest.mark.parametrize(
    "step",
    [verify(2), BatchView((RequestShape(3000, 9000, False),), produces_output=True)],
    ids=["decode", "prefill"],
)
def test_a_decode_and_a_prefill_price_qsa_and_the_streams_by_hand(built, step):
    """Qwen3.8-Flash-Next's first four layers and their MTP 2 drafter, TP 1 on
    MI355X: the target and the drafter both price, the QSA and stream terms
    as counted by hand."""
    installed = built["installed"]
    cost = installed.price(step)
    terms = {t.name: t.seconds for t in (*cost.terms, *cost.draft_terms)}
    tokens = sum_tokens(step.requests)
    drafted = BatchView(later(step), produces_output=True)
    print(
        f"\nQwen3.8-Flash-Next 4 layers MTP2 TP1 on MI355X, {tokens} tokens: target "
        f"{cost.target_seconds:.9g} s, draft {cost.draft_seconds:.9g} s; "
        + ", ".join(f"{n} {s * 1e6:.2f} us" for n, s in sorted(terms.items()))
    )
    assert cost.draft_seconds > 0
    assert terms["roofline.qsa_attention"] == pytest.approx(
        _qsa_by_hand(step.requests, "fp8"), rel=1e-12
    )
    # The drafter's QSA: its first pass over the step's rows, its second a
    # row a request, over its bf16 caches.
    assert terms["draft roofline.qsa_attention"] == pytest.approx(
        _qsa_by_hand(step.requests, "bf16") + _qsa_by_hand(drafted.requests, "bf16"),
        rel=1e-12,
    )
    assert terms["roofline.hc_mix"] == pytest.approx(
        _streams_by_hand(tokens, True), rel=1e-12
    )


def test_an_image_inside_a_row_is_stored_twice_for_the_fp32_state_pool(built):
    """Each image copies three GDN layers' fp32 state and bf16 window to its
    slot, and the PLE layer's 9 bf16 rows and 2 token ids. Inside a row, each
    recurrence stores that state once more first."""
    gdn = [m for m in built["modules"] if m.kind in ("linear_attention", "image_copy")]
    spec, state = machine(1e18), 48 * 128 * 128 * 4  # bound by bytes

    def priced(*saves):
        step = BatchView((RequestShape(8192, 8192, False),), checkpoint_offsets=saves)
        return _cost(gdn, step, spec)

    image = state + 3 * (2 * 16 * 128 + 48 * 128) * 2
    ple, plain = 9 * 4 * 2560 * 2 + 2 * 8, priced()
    for saves, inside in ((8192,), 0), ((4096,), 1), ((4096, 2048), 2):
        copied = [Work({}, 2 * len(saves) * n) for n in (image, ple)]
        gdn_copies, ple_copies = (_module(w, spec) for w in copied)
        found = {**plain, "roofline.image_copy": 3 * gdn_copies + ple_copies}
        again = Work({}, inside * state)
        found["roofline.linear_attention"] += 3 * _module(again, spec)
        assert priced(*((0, n) for n in saves)) == pytest.approx(found)


@pytest.mark.parametrize("replays", [1, 0])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16", None])
def test_a_row_moves_its_state_at_its_pool_s_format(built, monkeypatch, dtype, replays):
    """The format is the config's `mamba_ssm_dtype`, fp32 without one. A decode
    writes its state, or under ReplaySSM a record of k, u and an fp32 g a token
    and head."""
    from compass.engines.atom.run import modules

    monkeypatch.setenv("ATOM_ENABLE_REPLAYSSM", str(replays))
    heads = {"num_v_heads": 48, "num_k_heads": 16, "head_k_dim": 128, "head_v_dim": 128}
    heads |= {"impl": SimpleNamespace(tp_size=1), "A_log": torch.ones(1).bfloat16()}
    layer = _stub(
        "Qwen4ExpLinearAttention",
        "atom.models.qwen4_exp",
        config=SimpleNamespace(**({"mamba_ssm_dtype": dtype} if dtype else {})),
        conv_kernel_size=4,
        attn=_stub("LinearAttention", "atom.model_ops.base_attention", **heads),
    )
    gdn = modules.walk(layer)[0]
    if dtype == "float32" and replays:  # as the served checkpoint's own walk
        served = [m for m in built["modules"] if m.kind == "linear_attention"]
        assert {(m.dims, m.fmt) for m in served} == {(gdn.dims, gdn.fmt)}
    state, record = 48 * 128 * 128 * (2 if dtype == "bfloat16" else 4), 48 * 516
    token = (2 * 16 * 128 + 2 * 48 * 128 + 2 * 48) * 2
    q = 4 if replays else 1  # a verify of three drafts, or a plain decode
    decode = 64 * (q * token + state + (q * record if replays else state))
    for rows, moved in (
        (((q, 9000, True),) * 64, decode),
        (((8192, 108192, False),), 8192 * token + 2 * state),
    ):
        found = _cost([gdn], view(*rows), machine(1e18))["roofline.linear_attention"]
        assert found == pytest.approx(_module(Work({}, moved), machine(1e18)))


@pytest.mark.parametrize("held, stored", [(8, 0), (12, 1)])
def test_a_replaying_row_reads_its_records_and_stores_a_filled_buffer(
    built, held, stored
):
    """A verify of three drafts: 36,928 bytes a token, the state read, a record
    a token written; then the records it holds, and its state once they fill
    the buffer. A view that states neither keeps its price."""
    gdn = [m for m in built["modules"] if m.kind == "linear_attention"]
    spec, state, record = machine(1e18), 48 * 128 * 128 * 4, 48 * 516
    moved = 4 * (2 * 16 * 128 + 2 * 48 * 128 + 2 * 48) * 2 + state + 4 * record

    def priced(step, **totals):
        step = dataclasses.replace(step, **totals)
        return _cost(gdn, step, spec)["roofline.linear_attention"]

    row = view((4, 9000, True))
    assert priced(row) == pytest.approx(len(gdn) * _module(Work({}, moved), spec))
    moved += held * record + stored * state
    assert priced(row, replayssm=(held, stored)) == (
        pytest.approx(len(gdn) * _module(Work({}, moved), spec))
    )


def test_a_step_that_samples_nothing_runs_no_logits_mix(built):
    chunk = BatchView((RequestShape(512, 512, False),), produces_output=False)
    terms = {t.name: t.seconds for t in built["installed"].price(chunk).terms}
    assert terms["roofline.hc_mix"] == pytest.approx(
        _streams_by_hand(512, False), rel=1e-12
    )


def test_qsa_under_a_cache_format_no_class_prices_is_refused_by_name():
    from compass.engines.atom.run.modules import _qsa

    attention = type("Qwen4ExpAttention", (), {})()
    attention.kv_format, attention.index_format = "fp8", "fp4"
    assert "fp4 index-key cache" in _qsa(attention, "model.layers.3.self_attn")


def _stub(qualname, module, **attrs):
    """An instance of a module class named as ATOM's `module`.`qualname`."""
    found = type(qualname, (torch.nn.Module,), {"__module__": module})()
    for k, v in attrs.items():
        setattr(found, k, v)
    return found


@pytest.mark.parametrize(
    "tp, least, refused", [(2, "1024", True), (2, "0", False), (1, "1024", False)]
)
def test_above_tp_1_a_model_that_shards_its_tokens_is_refused_by_name(
    monkeypatch, tp, least, refused
):
    """At TP 2 ATOM runs the streams of a forward of at least
    `ATOM_QWEN4_EXP_SP_MIN_TOKENS` tokens on each rank's share of them, the
    target's and the drafter's, which nothing prices: every step is refused,
    naming it. With the sharding off, or at TP 1, none is."""
    from compass.engines.atom.run import modules

    monkeypatch.setattr(modules, "_tp_width", lambda: tp)
    monkeypatch.setenv("ATOM_QWEN4_EXP_SP_MIN_TOKENS", least)
    hf = text()
    h, c = hf["hidden_size"], hf["hc_count"]
    model = _stub(
        "Qwen4ExpModel",
        "atom.models.qwen4_exp",
        sp_start_layer=2,
        end_layer=hf["num_hidden_layers"],
    )
    predictor = _stub(
        "Qwen4ExpMultiTokenPredictor",
        "atom.models.qwen4_exp_mtp",
        hc_count=c,
        hidden_size=h,
    )
    found = modules.walk(model)
    drafted = modules._qwen(predictor, "drafter.model", None, None)
    step = BatchView((RequestShape(2048, 2048, False),), produces_output=True)
    if not refused:
        assert not found
        assert drafted[0].dims == (c * h + h, c * h)
        return
    why = (
        f"each TP rank's share of a forward of {least} tokens or more "
        "(ATOM_QWEN4_EXP_SP_MIN_TOKENS), which no roofline class prices"
    )
    assert [(m.name, m.kind) for m in found] == [
        (f"Qwen4ExpModel at the root ({why})", UNCLASSIFIED)
    ]
    assert drafted == why
    with pytest.raises(CostRefused, match=r"unclassified modules: Qwen4ExpModel"):
        StepRooflineBackend(MACHINE, found).price(step)


@pytest.mark.parametrize(
    "fused, tuned, one_row, normed, lone",
    [
        (1, 0, 1, 1, 2),
        (1, 0, 1, 0, 3),
        (1, 0, 0, 1, 4),
        (1, 1, 1, 1, 4),
        (0, 0, 1, 1, 4),
    ],
    ids=["its own", "routed before", "no kernel", "gfx942", "shared apart"],
)
def test_a_lone_row_launches_two_kernels_where_more_rows_launch_four(
    monkeypatch, fused, tuned, one_row, normed, lone
):
    """`moe_decode_single_token` routes in the first of its two kernels, where the
    top experts' weights are normalized. Other rows take the top k, a sort, a
    quantization and the experts."""
    from compass.engines.atom.run import modules

    experts = Module("experts", "moe", (8, 8, 2, 4, 4, 1, 1, 0, 48), "fp8", kernels=3)
    monkeypatch.setattr(modules, "_moe", lambda *_: experts)
    block = _stub("Qwen4ExpSparseMoeBlock", "atom.models.qwen4_exp")
    block.fuse_shared, block.use_gfx942_tuned_moe = bool(fused), bool(tuned)
    block._single_token_supported = lambda: bool(one_row)
    moe = _stub("FusedMoE", "atom.model_ops.moe", renormalize=bool(normed))
    found = modules._classify(moe, "experts", block)
    found = [found] if isinstance(found, Module) else found[:-1]

    def launches(step):
        seconds = sum(_cost(found, step, MACHINE).values())
        return pytest.approx(seconds / MACHINE.value("device.kernel_floor_s"))

    row = RequestShape(1, 9, True)
    assert lone == launches(BatchView((row,), graph_rows=1))
    assert 4 == launches(BatchView((row, row), graph_rows=2))
    # A padded row and a verify's draft are rows too.
    assert 4 == launches(BatchView((row,), graph_rows=2))
    assert 4 == launches(BatchView((RequestShape(2, 9, True),), graph_rows=1))
