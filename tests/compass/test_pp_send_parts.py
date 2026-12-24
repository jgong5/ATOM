# SPDX-License-Identifier: MIT
"""A simulated PP send's parts are what ATOM's `async_send_intermediate_tensors`
sends: the stage output's `_PP_PROXY_KEYS`, split by `_split_tensor_dict`."""

import json
import logging
import pickle
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from test_pp_launch_send import _runner, pp_comm

from atom.models.utils import get_pp_indices, make_empty_intermediate_tensors_factory
from compass.engines.atom.runner.overrides import UnbuiltModel

N, TOPK = 8, 4
#: A small Kimi-K3's stack, its AttnRes banking a snapshot every third layer.
LAYERS, BLOCK = 10, 3
#: Kimi-K3's AttnRes site on each layer of a stack argv's depth, its window
#: banked every argv's block (`AttnRes.maybe_close_block`, which
#: `KimiDecoderLayer.forward` calls), from the first stage's empty window; the
#: window's depth below each layer, as JSON. ATOM's AttnRes imports aiter,
#: which imports on a declared arch.
BANK = """
import json, sys, torch
from compass.engines.atom.drive.on_arch import declare
declare("gfx950")
from atom.model_ops.attention_residual import AttnRes
block, layers = map(int, sys.argv[1:])
bank, depth = torch.full((1, -(-layers // block), 8), float("nan")), [0]
for layer in range(layers):
    site = AttnRes(torch.nn.Identity(), torch.nn.Identity(), block_size=block, layer_idx=layer)
    site.maybe_close_block(torch.zeros(1, 8), bank)
    depth.append(int((~bank[0].isnan().any(-1)).cumprod(0).sum()))
print(json.dumps(depth))
"""


def _stage(monkeypatch, extra=None, aux=()):
    """Stage 0 of 2, TP rank 1 (no host recurrence charge), carrying the
    sparse indices and, for each tap in `aux`, a drafter's aux hidden states
    ATOM's relay sends on; `extra` is added to its output under the key
    ``extra``."""
    stage = _runner(monkeypatch, 0, lambda: 0.0)
    stage.rank, stage._pp_send_needs_sparse, stage._pp_index_topk = 1, True, TOPK
    stage.pp_aux_relay = (
        SimpleNamespace(outgoing_ids=aux, spec=SimpleNamespace(hidden_size=8))
        if aux
        else None
    )
    if extra is not None:
        output = stage._pp_output
        stage._pp_output = lambda n: {**output(n), "extra": extra}
    return stage


def _parts(stage):
    return stage._pp_send(SimpleNamespace(total_tokens_num=N), 0.25)[2]


def test_a_send_carries_every_key_atom_sends_split_as_atom_splits_it(monkeypatch):
    """With every optional key Compass sizes carried, the send splits exactly
    ATOM's keys but Kimi-K3's block window, in ATOM's order: the size, the
    metadata's pickle, then each tensor."""
    comm, split = pp_comm(monkeypatch), []
    stage = _stage(monkeypatch, aux=(-1, 3))
    real = comm._split_tensor_dict
    monkeypatch.setattr(
        comm, "_split_tensor_dict", lambda d: split.append(d) or real(d)
    )
    parts = _parts(stage)
    [sent] = split
    assert tuple(sent) == tuple(k for k in comm._PP_PROXY_KEYS if k != "block_residual")
    meta = real(sent)[0]
    assert parts == [
        ("gloo", 8),
        ("gloo", len(pickle.dumps(meta))),
        ("rccl", N * 8 * 2),
        ("rccl", N * 8 * 2),
        ("rccl", N * TOPK * 4),
        ("rccl", N * 2 * 8 * 2),
    ]


def _kimi(monkeypatch, pp=2, rank=0, block=BLOCK):
    """Stage `rank` of `pp` of a small Kimi-K3, its AttnRes banking every
    `block` layers, as a simulated run builds it: its model an `UnbuiltModel`
    whose tree makes the intermediate tensors `KimiLinearModel` makes, its
    language model's stack ending where `make_layers` ends it."""
    stage = _stage(monkeypatch)
    stage.config.pipeline_parallel_size = pp
    stage.config.parallel_config.pipeline_parallel_rank = rank
    stage.hf_text_config = SimpleNamespace(
        hidden_size=8, num_hidden_layers=LAYERS, attn_res_block_size=block
    )
    stage.model = UnbuiltModel(object)
    stage.model.tree = torch.nn.Module()
    stage.model.tree.make_empty_intermediate_tensors = (
        make_empty_intermediate_tensors_factory(["hidden_states", "block_residual"], 8)
    )
    _, end = get_pp_indices(LAYERS, rank, pp)
    stack = SimpleNamespace(end_layer=end)
    stage.model.tree.language_model = SimpleNamespace(model=stack)
    return stage


@pytest.fixture(scope="module")
def banked():
    """By layer, the depth of the window Kimi-K3's AttnRes sites have banked
    over the layers below it: the leading slots of the bank, allocated once a
    forward (#3577), that they have written."""
    done = subprocess.run(
        [sys.executable, "-c", BANK, str(BLOCK), str(LAYERS)],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.splitlines()[-1])


@pytest.mark.parametrize("pp, rank", [(2, 0), (3, 0), (3, 1)])
def test_a_kimi_k3_stage_sends_the_window_its_layers_banked(
    monkeypatch, banked, pp, rank
):
    _, end = get_pp_indices(LAYERS, rank, pp)
    window = _kimi(monkeypatch, pp, rank)._pp_output(N)["block_residual"]
    assert window.shape == (N, banked[end], 8)


@pytest.mark.parametrize("block, depth", [(BLOCK, 2), (None, 0)])
def test_a_kimi_k3_stage_sends_its_hidden_states_and_window_and_no_residual(
    monkeypatch, block, depth
):
    """Stage 0 of 2 ends at layer 5, so a window banked every third layer
    holds layers 0 and 3; with no AttnRes the stage sends none."""
    parts = _parts(_kimi(monkeypatch, block=block))
    window = [("rccl", N * depth * 8 * 2)] if depth else []
    assert parts[2:] == [("rccl", N * 8 * 2), *window, ("rccl", N * TOPK * 4)]


def test_a_kimi_k3_stage_sends_without_partitioning_its_stack_again(
    monkeypatch, caplog
):
    """ATOM's partitioner logs a split it cannot make even at every call; ten
    layers over three stages is one, logged once as the stage is built."""
    stage = _kimi(monkeypatch, 3, 1)
    with caplog.at_level(logging.INFO, logger="atom.models.utils"):
        caplog.clear()
        for _ in range(3):
            _parts(stage)
    assert not [r for r in caplog.records if r.name == "atom.models.utils"]


def test_a_key_in_the_output_and_in_atoms_keys_is_priced(monkeypatch):
    comm = pp_comm(monkeypatch)
    base = _parts(_stage(monkeypatch))
    monkeypatch.setattr(comm, "_PP_PROXY_KEYS", (*comm._PP_PROXY_KEYS, "extra"))
    parts = _parts(_stage(monkeypatch, torch.empty(3, device="meta")))
    assert parts[2:] == [*base[2:], ("rccl", 12)]
    assert parts[1][1] > base[1][1]


def test_a_key_only_in_the_output_is_not_priced(monkeypatch):
    base = _parts(_stage(monkeypatch))
    assert _parts(_stage(monkeypatch, torch.empty(3, device="meta"))) == base


def test_a_key_atom_sends_that_compass_does_not_size_is_refused_by_name(monkeypatch):
    comm = pp_comm(monkeypatch)
    monkeypatch.setattr(comm, "_PP_PROXY_KEYS", (*comm._PP_PROXY_KEYS, "extra"))
    with pytest.raises(RuntimeError, match=r"cannot size.*\['extra'\]"):
        _parts(_stage(monkeypatch))
