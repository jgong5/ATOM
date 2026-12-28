# SPDX-License-Identifier: MIT
"""`compass measure ops` on an MoE leaf: the router's top-k expert ids it reads
are drawn independently and uniformly per copy, and their loads recorded; under
expert parallelism it takes its layer's expert mask, and under MORI every row it
holds as received. Under a reach table, a decode point of that leaf draws them
within each rank's pool, at a key of its own."""

import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_bench_ops import TREE, _Runner

from atom.model_ops.fused_moe.expert_layout import determine_expert_map
from atom.utils import forward_context as fctx
from compass.cost.artifacts import ArtifactStore
from compass.cost.spec import MachineSpec
from compass.engines.atom.bench import ops
from compass.engines.atom.bench.routing import Reach
from compass.engines.atom.capture.forward import decode, prefill

I32, F32 = "torch.int32", "torch.float32"


class _Experts(torch.nn.Module):
    """An MoE layer as the stub reads one: its routed experts and top-k."""

    def __init__(self, experts, top_k):
        super().__init__()
        self.global_num_experts, self.top_k = experts, top_k


def _stub(*layers):
    runner = _Runner()
    for experts, top_k in layers:
        runner.model.append(_Experts(experts, top_k))
    stub = ops.Stub(runner, 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]
    return stub


def _spec(shape, dtype=I32, role="activation"):
    stride = list(torch.empty(shape).stride())
    return {"shape": shape, "dtype": dtype, "stride": stride, "role": role}


MOE = {
    "op": "aiter.fused_moe_.default",
    "args": {
        "hidden_states": _spec([4, 3], F32),
        "topk_weight": _spec([4, 2], F32),
        "topk_ids": _spec([4, 2]),
        "token_ids": _spec([4]),
    },
}


def _timed(stub, op, n):
    """`op` through `_time` over `n` copies, and the copies its cold graph
    cycled over."""
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append(calls)
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        record = stub._time(op, "sig", [{}], n)
    return record, [kwargs for kwargs, _ in graphs[0][: record["copies"]]]


def test_each_copy_draws_each_token_s_experts_distinct_and_records_their_loads():
    record, copies = _timed(_stub((16, 2)), MOE, 8)

    ids = [c["topk_ids"] for c in copies]
    for t in ids:
        assert t.dtype == torch.int32 and t.shape == (4, 2)
        assert all(len(set(row)) == 2 for row in t.tolist())
        assert 0 <= t.min() and t.max() < 16
    assert len({tuple(t.flatten().tolist()) for t in ids}) == 8
    assert record["routing"] == {
        "seed": ops.SEED,
        "experts": 16,
        "activated": [len(t.unique()) for t in ids],
        "max_load": [int(t.flatten().bincount().max()) for t in ids],
    }
    # A token id and the router's weights are no expert ids.
    assert all(not c["token_ids"].any() for c in copies)
    assert all(c["topk_weight"].dtype == torch.float32 for c in copies)


@pytest.mark.parametrize("past", ["the cold copies", "the copies"])
def test_a_copy_on_another_copy_s_inputs_draws_experts_of_its_own(past):
    # Copy 1 takes copy 0's hidden states: past the cold copies (one passes the
    # cache), or past the copies with the second of the leaf's two weights.
    stub = _stub((16, 2))
    w = {"w": _spec([3, 3], F32, "weight")}
    moe = {"op": MOE["op"], "args": MOE["args"] | w, "occurrences": 2}
    if past == "the cold copies":
        stub.cold_copies = {"sig": 1}

    record, copies = _timed(stub, moe, 2 if past == "the cold copies" else 1)

    assert copies[1]["hidden_states"] is copies[0]["hidden_states"]
    assert not torch.equal(copies[0]["topk_ids"], copies[1]["topk_ids"])
    assert len(record["routing"]["activated"]) == 2


def test_a_leaf_records_only_its_own_draws():
    stub = _stub((16, 2))
    _timed(stub, MOE, 3)

    record, copies = _timed(stub, MOE, 2)

    assert record["routing"]["activated"] == [
        len(c["topk_ids"].unique()) for c in copies
    ]


def test_the_draw_is_seeded_by_the_copy_and_the_seed():
    def ids(seed):
        with patch.object(ops, "SEED", seed):
            return [c["topk_ids"].tolist() for c in _timed(_stub((16, 2)), MOE, 3)[1]]

    assert ids(0) == ids(0)
    assert ids(0) != ids(1)


def test_a_leaf_after_another_under_the_model_s_default_dtype_draws_as_alone():
    # ATOM's runner leaves the model's dtype as torch's default; a draw at
    # bfloat16 ties within a row, so its top-k ids depend on how ties break.
    moe = {"op": MOE["op"], "args": {"topk_ids": _spec([256, 6])}}

    def ids(stub):
        return [c["topk_ids"].tolist() for c in _timed(stub, moe, 3)[1]]

    alone = ids(_stub((256, 6)))
    stub = _stub((256, 6))
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        other = {"op": MOE["op"], "args": {"topk_ids": _spec([64, 6])}}
        assert _timed(stub, other, 2)[0]["routing"]  # another leaf draws first
        after = ids(stub)
    finally:
        torch.set_default_dtype(default)

    assert after == alone


def test_a_dense_model_draws_nothing():
    record, [copy] = _timed(_stub(), MOE, 1)

    assert not copy["topk_ids"].any() and record["routing"] is None


@pytest.mark.parametrize("tokens", [8, 16, 128])
def test_activated_experts_match_the_uniform_expectation(tokens):
    # DeepSeek-V4-Pro routes 6 of 384 experts per token.
    experts, k, copies = 384, 6, 256
    stub = _stub((experts, k))

    for c in range(copies):
        stub._route(_spec([tokens, k]), c)

    got = torch.tensor(ops._routing(stub.loads)["activated"], dtype=torch.float64)
    expected = experts * (1 - (1 - k / experts) ** tokens)
    assert abs(got.mean() - expected) < 4 * got.std() / copies**0.5
    assert sum(stub.loads[0]) == tokens * k


def test_a_model_of_two_routings_refuses_by_name():
    stub = _stub((16, 2), (8, 2))

    with pytest.raises(ValueError, match=r"route \(experts, top-k\) \[\(8, 2\)"):
        stub._copy(MOE, "sig", [{}], 0)


# ATOM's ids buffer as `init_aiter_topK_meta_data` builds it for 16 routed
# experts, top-2, over 6 rows: without EP two fused shared experts, ids 16 and
# 17 on every row; under EP rank 1 of 2 one shared expert plus one column, ids
# 16 and 17 on the rows rank 1 owns and the fake expert 17 on the others. The
# top-k columns are the router's, here -1.
FUSED = {
    "without EP": [[-1, -1, 16, 17]] * 6,
    "under EP": [[-1, -1, 17, 17], [-1, -1, 16, 17]] * 3,
}


def _fused(monkeypatch, buffer):
    topk = SimpleNamespace(aiter_topK_meta_data=(None, torch.tensor(buffer)))
    monkeypatch.setitem(sys.modules, "atom.model_ops.topK", topk)
    return _stub((16, 2))


def _moe(width):
    return {"op": MOE["op"], "args": MOE["args"] | {"topk_ids": _spec([4, width])}}


@pytest.mark.parametrize("ep", FUSED)
def test_fused_shared_expert_ids_draw_routed_columns_and_keep_atom_s_shared_ones(
    monkeypatch, ep
):
    record, copies = _timed(_fused(monkeypatch, FUSED[ep]), _moe(4), 8)

    ids = [c["topk_ids"] for c in copies]
    for t in ids:
        assert t.dtype == torch.int32 and t.shape == (4, 4)
        assert all(len(set(row)) == 2 for row in t[:, :2].tolist())
        assert 0 <= t[:, :2].min() and t[:, :2].max() < 16
        assert t[:, 2:].tolist() == [row[2:] for row in FUSED[ep][:4]]
    assert len({tuple(t[:, :2].flatten().tolist()) for t in ids}) == 8
    assert record["routing"]["activated"] == [len(t[:, :2].unique()) for t in ids]


@pytest.mark.parametrize("width", [3, 5])
def test_ids_wider_than_top_k_that_atom_s_buffer_does_not_explain_draw_nothing(
    monkeypatch, width
):
    # Width 3 with no fused shared experts; width 5 past a buffer 4 wide.
    stub = _fused(monkeypatch, FUSED["under EP"]) if width == 5 else _stub((16, 2))

    record, [copy] = _timed(stub, _moe(width), 1)

    assert not copy["topk_ids"].any() and record["routing"] is None


def test_ids_and_weights_viewed_in_atom_s_top_k_buffers_draw_ids_and_read_weights(
    monkeypatch,
):
    # DeepSeek-V4 on gfx942 fuses its shared expert: its fused-MoE leaf reads
    # views of ATOM's top-k buffers, which the capture holds as metadata.
    weights = torch.full((6, 4), 0.5)
    topk = SimpleNamespace(
        aiter_topK_meta_data=(
            weights,
            torch.tensor(FUSED["without EP"], dtype=torch.int32),
        )
    )
    monkeypatch.setitem(sys.modules, "atom.model_ops.topK", topk)
    runner = _Runner()
    runner.model.append(_Experts(16, 2))
    stub = ops.Stub(runner, 10_000)
    viewed = {
        "topk_weight": _spec([4, 4], F32, "metadata"),
        "topk_ids": _spec([4, 4], role="metadata"),
    }
    # a weight of 9 occurrences: copy 8 is copy 0's call on the ninth weight
    viewed["w"] = _spec([3, 3], F32, "weight")
    moe = {"op": MOE["op"], "args": MOE["args"] | viewed, "occurrences": 9}
    stub.leaves = {"sig": (moe, [{}])}
    stub._prepare((0, 0))

    record, copies = _timed(stub, moe, 8)

    ids = [c["topk_ids"] for c in copies]
    for t in ids:
        assert all(len(set(row)) == 2 for row in t[:, :2].tolist())
        assert 0 <= t[:, :2].min() and t[:, :2].max() < 16
        assert t[:, 2:].tolist() == [[16, 17]] * 4
    assert len({tuple(t[:, :2].flatten().tolist()) for t in ids}) == 9
    assert record["routing"]["activated"] == [len(t[:, :2].unique()) for t in ids]
    assert torch.equal(copies[0]["topk_weight"], weights[:4])
    assert stub.placed[0][1]["sig", "topk_weight"][0] == "topk_weights"
    assert stub.placed[0][1]["sig", "topk_ids"][0] == "topk_ids"


@pytest.mark.parametrize("width", [2, 4])
def test_a_block_table_as_wide_as_top_k_or_atom_s_ids_buffer_keeps_its_blocks(
    monkeypatch, width
):
    # Top-k 2, and ATOM's ids buffer 4 wide: integer metadata of either width
    # that is not a view of the ids buffer is read live, never drawn.
    topk = SimpleNamespace(
        aiter_topK_meta_data=(
            None,
            torch.tensor(FUSED["without EP"], dtype=torch.int32),
        )
    )
    monkeypatch.setitem(sys.modules, "atom.model_ops.topK", topk)
    runner = _Runner()
    runner.model.append(_Experts(16, 2))
    stub = ops.Stub(runner, 10_000)
    tables = {
        "q": _spec([4, 3], F32),
        "block_tables": _spec([4, width], role="metadata"),
    }
    attention = {"op": "aiter.some_attention.default", "args": tables}
    stub.leaves = {"sig": (attention, [{}])}
    stub._prepare((5, 0))

    record, copies = _timed(stub, attention, 4)

    assert stub.placed[0][1]["sig", "block_tables"][0] == "block_tables"
    assert all(c["block_tables"].eq(5).all() for c in copies)
    assert record["routing"] is None


class _EpExperts(_Experts):
    """An MoE layer of rank `rank` of `ep` under expert parallelism, its expert
    mask as ATOM's layer builds it: ones on the experts ATOM's map gives the
    rank, none on the sentinel id past them."""

    def __init__(self, experts, top_k, ep, rank):
        super().__init__(experts, top_k)
        _, owned = determine_expert_map(ep, rank, experts)
        owned = torch.cat((owned, torch.tensor([-1], dtype=torch.int32)))
        self.expert_mask = (owned > -1).to(torch.int32)


def _masked(mask):
    """MOE with an expert mask of `mask` entries and a weight the step holds
    three of, so copies past the first take weights of their own."""
    stated = {"expert_mask": _spec([mask], role="weight")}
    stated["w1"] = _spec([4, 3, 3], F32, "weight")
    return {"op": MOE["op"], "args": MOE["args"] | stated, "occurrences": 3}


def test_under_expert_parallelism_every_copy_takes_the_layer_s_mask_of_the_rank():
    # Rank 1 of 4 owns experts 4 to 7 of 16. aiter computes a route only where
    # the mask holds a one: a mask of zeros leaves the leaf nothing to compute.
    runner = _Runner()
    runner.model.append(_EpExperts(16, 2, 4, 1))
    stub = ops.Stub(runner, 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]

    record, copies = _timed(stub, _masked(17), 1)

    assert len(copies) == 3
    for copy in copies:
        mask = copy["expert_mask"]
        assert mask.dtype == torch.int32 and mask.device == runner.device
        assert mask.tolist() == [0] * 4 + [1] * 4 + [0] * 9
    assert len(record["routing"]["activated"]) == 3


def test_an_expert_mask_no_moe_layer_holds_refuses_by_name():
    # A model without expert parallelism holds no mask, and one of 16 experts
    # under it holds none of 33 entries.
    for layer in (_Experts(16, 2), _EpExperts(16, 2, 4, 1)):
        runner = _Runner()
        runner.model.append(layer)
        stub = ops.Stub(runner, 10_000)
        stub.placed = [(fctx.ForwardContext(), {})]

        with pytest.raises(ValueError, match=r"holds an expert mask of \[33\]"):
            stub._copy(_masked(33), "sig", [{}], 0)


def test_mori_s_received_row_count_is_every_row_the_leaf_holds():
    # Under MORI, aiter's fused MoE sorts only the rows the dispatch counts as
    # received: a count of zero leaves it no row to compute.
    moe = {"op": MOE["op"], "args": MOE["args"] | {"num_local_tokens": _spec([1])}}

    _, copies = _timed(_stub((16, 2)), moe, 3)

    assert [c["num_local_tokens"].tolist() for c in copies] == [[4]] * 3


# A reach table of 16 experts over 4 ranks, top-2: at 4 to 8 routed rows live
# reaches half of uniform's experts per rank. At 8 rows, 4 routes a rank,
# uniform reaches 2.73 of a rank's 4 and a pool of one expert 1, nearest 1.37.
TABLE = {
    "experts": 16,
    "top_k": 2,
    "ep": 4,
    "drafts": 0,
    "measured": {"command": "", "sha": "", "prompts": ""},
    "bins": [{"rows": [4, 8], "live": 1.0, "uniform": 2.0, "steps": 100}],
}


class _RankExperts(_EpExperts):
    """`_EpExperts` as `_reach` reads ATOM's layer: its EP width."""

    def __init__(self, experts, top_k, ep, rank):
        super().__init__(experts, top_k, ep, rank)
        self.use_ep, self.ep_size = True, ep


def _reaching(monkeypatch, tmp_path, **stated):
    """A stub of rank 1 of 4 under `TABLE`, its model's config.json digest
    among what the table states, over `stated`; and the table."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    digest = "sha256:" + hashlib.sha256(b"{}").hexdigest()
    text = json.dumps(TABLE | {"model": digest} | stated)
    (tmp_path / "reach.json").write_text(text)
    monkeypatch.setenv(ops.REACH, str(tmp_path / "reach.json"))
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    runner = _Runner()
    runner.config.model, runner.config.speculative_config = str(model), None
    runner.model.append(_RankExperts(16, 2, 4, 1))
    return ops.Stub(runner, 10_000), Reach(text)


def _expert_leaf(rows):
    """aiter's fused MoE over `rows` routed rows, its layer's expert mask in it."""
    leaf = _masked(17) | {"out": []}
    return leaf | {"args": leaf["args"] | {"topk_ids": _spec([rows, 2])}}


def _pointed(stub, shape, op):
    """`stub`'s record of `op` at `shape`, its leaf `op`'s signature, and the
    copies its cold graph cycled over."""
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append(calls)
        return [1.0] * ops.REPEATS

    placed = SimpleNamespace(
        block_size=16, batch=lambda view, block, slot: (block, slot)
    )
    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        [record] = stub.point(placed, shape, 20, {ops.signature(op): (op, [{}])})
    copies = [kwargs for kwargs, _ in graphs[0][: record["copies"]]] if graphs else []
    return record, copies


def _published(tmp_path, monkeypatch, record):
    """`record` as `measure ops` publishes it, and the store and `keys` it
    published at, on a MI308X run of one layout."""
    machine = TREE / "tests/compass/machines/mi308x-node2.json"
    spec = MachineSpec.from_mapping(json.loads(machine.read_text()))
    run = {
        "device": [{"index": 0, "name": spec.value("device.name")}],
        "stack": spec.value("device.software_pinned_to"),
        "ptl": spec.values.get("device.ptl", "disabled"),
        "host_key": {"model": "sha256:" + "0" * 64, "host_cpu": "cpu", "atom": "a"},
        "source": {"revision_kind": "tree", "revision": "a" * 40},
    }
    run["device"][0]["arch"] = spec.value("device.arch")
    layout = {"dp": 1, "pp": 1, "pcp": 1, "tp": 4, "decode_context_parallel_size": 1}
    layout |= {"enable_expert_parallel": True, "enable_dp_attention": False}
    monkeypatch.setattr("compass.engines.atom.run.memory.key_fields", lambda c: layout)
    monkeypatch.setattr(
        "compass.engines.atom.run.step_grid.keyed", lambda c: {"level": 0}
    )
    store, key = ArtifactStore(str(tmp_path / "store")), ops.keys(None, run)
    ops.publish(store, key, None, run, "compass measure ops", [record], tmp_path)
    return store, key


def test_an_ep_decode_point_s_expert_leaf_draws_within_each_rank_s_pool(
    monkeypatch, tmp_path
):
    stub, reach = _reaching(monkeypatch, tmp_path)
    leaf = _expert_leaf(8)

    record, copies = _pointed(stub, decode(2), leaf)

    assert record["reach"] == reach.digest == ops.at_reach(reach, decode(2), leaf)
    drawn = record["routing"]["reach"]
    assert (drawn["bin"], drawn["pool"], drawn["ep"]) == ([4, 8], 1, 4)
    assert 0 < drawn["reached"] <= 1
    for copy in copies:
        ids = copy["topk_ids"]
        assert all(len(set(row)) == 2 for row in ids.tolist())
        # each rank's routes all land on the one expert of its pool
        assert all(len(ids[ids // 4 == r].unique()) <= 1 for r in range(4))
    assert len({tuple(c["topk_ids"].flatten().tolist()) for c in copies}) > 1
    # published at a key holding the table's digest, not the uniform point's
    store, key = _published(tmp_path, monkeypatch, record)
    point = "decode B=2", 20, ops.signature(leaf)
    assert store.directory_for(key(*point, False, reach.digest)).exists()
    assert not store.directory_for(key(*point)).exists()


def test_prefill_mori_and_untabled_points_keep_their_uniform_ids_and_keys(
    monkeypatch, tmp_path
):
    stub, reach = _reaching(monkeypatch, tmp_path)
    expert = _expert_leaf(8)
    mori = {"op": "mori.ops.dispatch_combine:dispatch", "args": MOE["args"]}

    record, copies = _pointed(stub, prefill(8, 2), expert)

    assert "reach" not in record and "reach" not in record["routing"]
    assert [c["topk_ids"].tolist() for c in copies] == [
        ops.uniform_ids(8, 16, 2, ops.SEED * ops.CALLS + c, "cpu").tolist()
        for c in range(len(copies))
    ]
    assert ops.at_reach(reach, prefill(8, 2), expert) is None
    assert ops.at_reach(reach, decode(2), mori) is None
    assert ops.at_reach(reach, decode(2), expert | {"drafted": True}) is None
    assert ops.at_reach(None, decode(2), expert) is None


def test_rows_no_bin_holds_refuse_the_point_naming_them(monkeypatch, tmp_path):
    stub, _ = _reaching(monkeypatch, tmp_path)

    record, _ = _pointed(stub, decode(2), _expert_leaf(12))

    assert "no bin of the reach table holds 12 rows" in record["refused"]


def test_a_table_of_another_model_ep_width_or_drafts_refuses_the_run(
    monkeypatch, tmp_path
):
    with pytest.raises(ValueError) as refused:
        _reaching(monkeypatch, tmp_path, model="sha256:0", ep=8, drafts=1)

    for told in ("model sha256:0, the run sha256:", "ep 8, the run 4", "drafts 1"):
        assert told in str(refused.value)


# DeepSeek-V4.1's DPA4 with expert parallelism off, as a reach table in the
# routings form states it: the target's MoE, top-6 of 384, drawn uniformly at
# rung 2, and its DSpark drafter's, top-3 of 128, each at c128 rung 8's live
# share of uniform's reach (pools of 180 and 46).
ROUTINGS = {
    "ep": 1,
    "drafts": 5,
    "measured": {"command": "", "scripts": {}, "captures": []},
    "routings": [
        {
            "experts": 384,
            "top_k": 6,
            "decode": [{"rows": [6, 768], "live": 0.537, "uniform": 1.0, "steps": 9}],
            "uniform": [2],
        },
        {
            "experts": 128,
            "top_k": 3,
            "decode": [{"rows": [5, 640], "live": 0.392, "uniform": 1.0, "steps": 9}],
        },
    ],
}


def _off(monkeypatch, tmp_path, table=ROUTINGS, drafter=(128, 3)):
    """A stub of one DP-attention rank of 4 with expert parallelism off, its
    model routing top-6 of 384 and its drafter `drafter`, under `table`; and
    the table."""
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text("{}")
    digest = "sha256:" + hashlib.sha256(b"{}").hexdigest()
    text = json.dumps(table | {"model": digest})
    (tmp_path / "reach.json").write_text(text)
    monkeypatch.setenv(ops.REACH, str(tmp_path / "reach.json"))
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    runner = _Runner()
    runner.config.model = str(model)
    runner.config.speculative_config = SimpleNamespace(num_speculative_tokens=5)
    runner.config.parallel_config = SimpleNamespace(data_parallel_size=4)
    runner.model.append(_Experts(384, 6))
    runner.drafter = SimpleNamespace(model=torch.nn.Sequential(_Experts(*drafter)))
    return ops.Stub(runner, 10_000), Reach(text)


def _expert(rows, k, drafted=False):
    """aiter's fused MoE over `rows` routed rows of top-`k` ids, no expert mask
    in it, as with expert parallelism off; a drafter's where `drafted`."""
    args = MOE["args"] | {"topk_ids": _spec([rows, k])}
    args |= {"w1": _spec([4, 3, 3], F32, "weight")}
    leaf = {"op": MOE["op"], "args": args, "occurrences": 3, "out": []}
    return leaf | ({"drafted": True} if drafted else {})


def _drafted_point(stub, shape, *leaves):
    """`stub`'s records of `leaves` at `shape` under five drafts, and the
    copies each leaf's first graph cycled over, by leaf, told by the rows of
    its ids."""
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append(calls)
        return [1.0] * ops.REPEATS

    rule = SimpleNamespace(
        block_size=16, drafts=5, batch=lambda view, block, slot: (block, slot)
    )
    found = {ops.signature(leaf): (leaf, [{}]) for leaf in leaves}
    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        records = stub.point(rule, shape, 20, found)
    copies = []
    for leaf, record in zip(leaves, records):
        rows = leaf["args"]["topk_ids"]["shape"][0]
        [g, *_] = [g for g in graphs if len(g[0][0]["topk_ids"]) == rows]
        copies.append([kwargs for kwargs, _ in g[: record["copies"]]])
    return records, copies


def _rows_routed(ids):
    """The rows of `ids` routed to an expert."""
    return [i for i, row in enumerate(ids.tolist()) if row[0] >= 0]


def test_with_expert_parallelism_off_a_decode_point_draws_target_and_drafter_pooled(
    monkeypatch, tmp_path
):
    # c128's rung 8: 126 real rows of the 192 the target's MoE gathers over 4
    # ranks, and the drafter's pass of 160 rows routing ceil(126 / 6) = 21
    # requests' 5 rows each, the 55 others to no expert, as ATOM routes them
    stub, reach = _off(monkeypatch, tmp_path)
    shape = decode(8)._replace(real=126)
    target, drafter = _expert(192, 6), _expert(160, 3, drafted=True)

    records, copies = _drafted_point(stub, shape, target, drafter)

    for record, leaf in zip(records, (target, drafter)):
        assert "refused" not in record
        assert record["reach"] == reach.digest == ops.at_reach(reach, shape, leaf)
    drawn = [
        (r["routing"]["reach"]["pool"], r["routing"]["reach"]["bin"]) for r in records
    ]
    assert drawn == [(180, [6, 768]), (46, [5, 640])]
    spread = [range(32), range(48, 80), range(96, 127), range(144, 175)]
    requests = [range(r * 40, r * 40 + 5 * n) for r, n in enumerate([6, 5, 5, 5])]
    for kwargs in copies[0]:
        assert _rows_routed(kwargs["topk_ids"]) == [i for r in spread for i in r]
        assert len(kwargs["topk_ids"][:, :6].unique()) <= 180 + 1  # and -1
    for kwargs in copies[1]:
        ids = kwargs["topk_ids"]
        assert _rows_routed(ids) == [i for r in requests for i in r]
        assert len(ids[ids >= 0].unique()) <= 46 and int(ids.max()) < 128
    # each published at a key holding the table's digest, not the uniform one's
    store, key = _published(tmp_path, monkeypatch, records[1])
    point = "decode B=8 R=126", 20, ops.signature(drafter)
    assert store.directory_for(key(*point, False, reach.digest)).exists()
    assert not store.directory_for(key(*point)).exists()


def test_a_rung_a_routing_lists_uniform_and_a_routing_the_table_leaves_out_draw_uniformly(
    monkeypatch, tmp_path
):
    # rung 2: the target's routing lists it in uniform; the drafter's routing
    # left out of the table
    table = ROUTINGS | {"routings": ROUTINGS["routings"][:1]}
    stub, reach = _off(monkeypatch, tmp_path, table)
    shape = decode(2)._replace(real=30)
    target, drafter = _expert(48, 6), _expert(40, 3, drafted=True)

    records, copies = _drafted_point(stub, shape, target, drafter)

    for record, leaf, rows, k, experts in zip(
        records, (target, drafter), (48, 40), (6, 3), (384, 128)
    ):
        assert "reach" not in record and "reach" not in record["routing"]
        assert ops.at_reach(reach, shape, leaf) is None
        assert record["routing"]["experts"] == experts
    for c, kwargs in enumerate(copies[0]):
        ids = kwargs["topk_ids"]
        drawn = ops.uniform_ids(48, 384, 6, ops.SEED * ops.CALLS + c, "cpu")
        assert torch.equal(ids[ids[:, 0] >= 0], drawn[ids[:, 0] >= 0])
    store, key = _published(tmp_path, monkeypatch, records[1])
    assert store.directory_for(key(str(shape), 20, ops.signature(drafter))).exists()
    # rung 8 the target's routing draws at the table
    assert ops.at_reach(reach, decode(8), target) == reach.digest


def test_prefill_other_leaves_and_a_drafter_s_point_stating_no_real_rows_keep_uniform(
    monkeypatch, tmp_path
):
    _, reach = _off(monkeypatch, tmp_path)
    target, drafter = _expert(192, 6), _expert(160, 3, drafted=True)
    other = {"op": "aiter.some_router.default", "args": MOE["args"]}

    assert ops.at_reach(reach, prefill(8, 2), target) is None
    assert ops.at_reach(reach, decode(8), other) is None
    assert ops.at_reach(reach, decode(8), drafter) is None
    assert ops.at_reach(reach, decode(8)._replace(real=126), drafter) == reach.digest
    # a leaf whose ids aiter widens with a fused shared expert states its top-k
    shared = target | {"args": target["args"] | {"topk_ids": _spec([192, 7])}}
    assert ops.at_reach(reach, decode(8), shared) is None
    stated = shared | {"stated": {"top_k": 6, "fused_shared_experts": 1}}
    assert ops.at_reach(reach, decode(8), stated) == reach.digest


def test_a_table_stating_a_routing_the_run_does_not_take_refuses_the_run(
    monkeypatch, tmp_path
):
    with pytest.raises(ValueError, match=r"routing \(128, 3\), which the run's MoE"):
        _off(monkeypatch, tmp_path, drafter=(256, 2))
