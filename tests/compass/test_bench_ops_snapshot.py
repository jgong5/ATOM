# SPDX-License-Identifier: MIT
"""`compass measure ops`' snapshot of a point's placements beside DeepSeek-V4.1's
score workspace, which ATOM sizes by the batched tokens and `max_model_len`
and passes whole to `unit_table`, its tile table's writer."""

from types import SimpleNamespace

import torch
from test_bench_ops import _graph, _leaf, _Runner, _t

from atom.compass.bench import ops
from atom.compass.ir.nodes import Reduced
from atom.utils import forward_context as fctx

I32 = "torch.int32"
UNIT_TABLE = "atom.model_ops.deepseek_v41.unit_table:unit_table"
TOKENS, BLOCK, PLACEMENTS = 4, 128, 3


class _Scored(_Runner):
    """`_Runner` whose forward context holds V4.1's paged cache and its score
    workspace: a ratio's tile table, `TOKENS` rows of one tile a block of
    `max_model_len`, whose first row each preparation rewrites with the
    batch's blocks, as `unit_tiles` writes a pass's table."""

    def __init__(self, max_model_len):
        super().__init__()
        columns = max_model_len // BLOCK
        tiles = torch.zeros(TOKENS * columns, dtype=torch.int32)
        self.workspace = SimpleNamespace(_tiles={1: tiles})

    def prepare_model(self, batch):
        prepared = super().prepare_model(batch)
        tiles = self.workspace._tiles[1]
        tiles[: tiles.numel() // TOKENS].fill_(batch[0])
        cache = SimpleNamespace(workspace=self.workspace)
        fctx.get_forward_context().attn_metadata.cache = cache
        return prepared


def _placed(max_model_len):
    """A stub's placements of a point whose leaves are `unit_table`, taking the
    score workspace whole as the capture records it, and a reader of the
    batch's block tables, beside a `_Scored` runner at `max_model_len`."""
    runner = _Scored(max_model_len)
    tiles = runner.workspace._tiles[1]
    held = Reduced("builtins:dict", ((1, _t([tiles.numel()], "metadata", dtype=I32)),))
    workspace = Reduced("types:SimpleNamespace", (("_tiles", held),))
    stub = ops.Stub(runner, 10_000)
    stub.leaves = ops.leaves(
        _graph(
            _leaf(UNIT_TABLE, ("workspace", workspace), ("ratio", 1)),
            _leaf("aten.add.Tensor", ("self", _t([4, 8], "metadata", dtype=I32))),
            layers=1,
        )["region"]
    )
    for p in range(PLACEMENTS):
        stub._prepare((4 * p + 1, 2 * p))
    return runner, stub


def _cloned(runner, stub) -> int:
    """Bytes of the storages the stub's placements hold apart from the
    runner's own buffers: what its snapshot cloned."""
    live = [*runner.forward_vars.values(), runner.positions]
    live = {
        t.untyped_storage().data_ptr()
        for t in [*live, *runner.workspace._tiles.values()]
    }
    held = {}
    for snap, views in stub.placed:
        tensors = [v for _, v in views.values() if torch.is_tensor(v)]
        tensors += [snap.attn_metadata.block_tables, snap.context.positions]
        for t in tensors:
            storage = t.untyped_storage()
            if storage.data_ptr() not in live:
                held[storage.data_ptr()] = storage.nbytes()
    return sum(held.values())


def test_a_snapshot_clones_none_of_the_score_workspace_max_model_len_widens():
    # a tile table 16 times as wide
    short, long = (_cloned(*_placed(n)) for n in (1 << 14, 1 << 18))

    assert short == long > 0


def test_unit_table_writes_atom_s_workspace_and_a_reader_keeps_its_placement_s_blocks():
    runner, stub = _placed(1 << 14)
    by_op = {op["op"]: (sig, op, inst) for sig, (op, inst) in stub.leaves.items()}
    sig, op, instances = by_op[UNIT_TABLE]

    kwargs, _ = stub._copy(op, sig, instances, 0)

    live = runner.workspace._tiles[1]
    assert kwargs["workspace"]._tiles[1].data_ptr() == live.data_ptr()
    sig, op, _ = by_op["aten.add.Tensor"]
    for p, (_, views) in enumerate(stub.placed):
        name, view = views[sig, "self"]
        assert name == "block_tables" and set(view.flatten().tolist()) == {4 * p + 1}
