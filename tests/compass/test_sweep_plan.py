# SPDX-License-Identifier: MIT
"""A JIT sweep's points, planned from a cell's engine files and workload, and
their coverage read off a step record's lines."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.prefix_hash import hash_block_size_for
from atom.model_engine.state_runtime import StateTransfer
from atom.utils.tbo.ubatching import prefill_tbo_vote, sync_dp_metadata
from compass.engines.atom.drive.sweep_plan import Point, covered, hit, plan
from compass.engines.atom.features import tbo_split as _split

SAMPLING = {"ignore_eos": True, "temperature": 0}
#: The server's ATOM_TBO_PREFILL_MIN_TOKENS.
TBO_MIN = 512


@pytest.fixture(autouse=True)
def tbo(monkeypatch):
    """ATOM's two-batch overlap rule as the server runs it: split at the token
    midpoint once a rank reaches `TBO_MIN`."""
    monkeypatch.setenv("ATOM_TBO_PREFILL_MIN_TOKENS", str(TBO_MIN))


def _engine(**fields):
    return {
        "ladder": [1, 2, 4],
        "kv_cache_block_size": 16,
        "data_parallel_size": 2,
        "enable_dp_attention": True,
        "enable_tbo": False,
        "enable_prefix_caching": True,
        "max_num_seqs": 64,
        "max_num_batched_tokens": 512,
        "max_model_len": 4096,
        "num_kvcache_blocks": 100000,
    } | fields


def _write(directory, *engines):
    for rank, engine in enumerate(engines):
        (directory / f"dp{rank}.engine.json").write_text(json.dumps(engine))
    return directory


def _workload(longest):
    # The longest prompt is a subagent's, nested in its trace.
    trace = {"requests": [{"in": 40, "out": 9}, {"requests": [{"in": longest}]}]}
    return {"traces": [trace, {"requests": [{"in": 7}]}], "sampling": SAMPLING}


def _tokens(point):
    return sum(q for q, _ in point.rows)


def test_a_walks_every_count_once_on_the_rank_its_count_chooses(tmp_path):
    points = plan(_write(tmp_path, _engine(), _engine()), _workload(300))
    a = [p for p in points if p.split is None]
    assert [_tokens(p) for p in a] == list(range(1, 513))
    assert [(p.rank, p.step) for p in a[:4]] == [(0, 0), (1, 0), (0, 1), (1, 1)]
    # One row and no parked decode up to the longest prompt; past it, rows of
    # at most its length behind one parked decode.
    assert {(len(p.rows), p.held) for p in a[:300]} == {(1, 0)}
    assert {(len(p.rows), p.held) for p in a[300:]} == {(2, 1)}
    assert max(c for p in a for _, c in p.rows) == 300
    assert all(p.body == SAMPLING | {"max_tokens": 2} for p in points)
    # B's steps follow A's rounds, one point a rank.
    b = [p for p in points if p.split is not None]
    assert b[0].step == 256 and [p.rank for p in b[:4]] == [0, 1, 0, 1]
    # Without DP attention a rank's budget is its share of the group's.
    no_dpa = _engine(enable_dp_attention=False)
    points = plan(_write(tmp_path, no_dpa, no_dpa), _workload(300))
    assert max(_tokens(p) for p in points if p.split is None) == 256


def test_b_takes_every_offset_and_parked_count_and_splits_each_tbo_step(tmp_path):
    engine = _engine(enable_tbo=True, max_num_batched_tokens=1024)
    points = plan(_write(tmp_path, engine, engine), _workload(3000))
    two = [p for p in points if p.split is not None and len(p.rows) == 2]
    unsplit = [p for p in two if not p.split]
    short = [p for p in two if p.rows[0][0] < p.rows[1][0]]
    # The second row's offset, the first row's length, mod 16, by parked decodes.
    pairs = {(p.rows[0][0] % 16, p.held) for p in unsplit}
    assert pairs == {(o, h) for o in range(16) for h in range(1, 17)}
    assert max(_tokens(p) for p in unsplit) < TBO_MIN
    steps = {}
    for p in two:
        steps.setdefault(p.step, []).append(p)
    assert {tuple(p.rank for p in s) for s in steps.values()} == {(0, 1)}
    # Each split step's first rank reaches the TBO minimum, the other does not.
    split = [s for s in steps.values() if s[0].split and s[0] in short]
    assert len(split) == 128 and set(unsplit) <= set(short)
    assert {tuple(_tokens(p) >= TBO_MIN for p in s) for s in split} == {(True, False)}
    # Swapped, every first row reaches the minimum and the split falls inside
    # it, at every residue mod 16 by parked decodes.
    long = [p for p in two if p not in short]
    assert all(p.split and _tokens(p) // 2 < p.rows[0][0] for p in long)
    assert {(_tokens(p) // 2 % 16, p.held) for p in long} == {
        (r, h) for r in range(16) for h in range(1, 17)
    }
    # Too small a budget for a split step of two rows plans none.
    small = engine | {"max_num_batched_tokens": TBO_MIN + 16 * 17}
    points = plan(_write(tmp_path, small, small), _workload(3000))
    assert not any(p.split for p in points if len(p.rows) == 2)


def _synced(monkeypatch, tokens, decoding=()):
    """The split ATOM agrees over ranks that schedule `tokens`, 0 for an idle
    one, the ranks of `decoding` as decodes."""
    rows = [
        (t, t > 0, t > 0 and r not in decoding, 0, 0)
        + prefill_tbo_vote(0 if r in decoding else t)
        for r, t in enumerate(tokens)
    ]

    def gather(out, local, group):
        for rank, row in zip(out, rows):
            rank.copy_(torch.tensor(row, dtype=torch.int32))

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    return sync_dp_metadata(
        dp_group=None,
        dp_size=len(tokens),
        scheduled_tokens=0,
        scheduled_bs=0,
        is_prefill=True,
        tbo_on=True,
        running_tokens_per_dp_rank=np.zeros(len(tokens), dtype=np.int32),
    ).ub_tokens_across_dp


@pytest.mark.parametrize(
    "tokens, decoding, split",
    [
        ((700, 701, 0), (), ((350, 350, 1), (350, 351, 1))),
        ((700, 300, 0), (), ((350, 150, 1), (350, 150, 1))),
        ((300, 301, 0), (), None),
        ((700, 1, 0), (), None),
        ((700, 9, 0), (1,), None),
    ],
    ids=["idle", "short", "under-the-minimum", "one-token", "decoding"],
)
def test_an_idle_rank_splits_with_its_group_as_atom_splits_it(
    monkeypatch, tokens, decoding, split
):
    def read(idle):
        rows = [[(t, t, r in decoding)] for r, t in enumerate(tokens)]
        return _split([{"rows": own} for own in rows[:-1]] + [idle])

    dummy = {"rows": [(1, 1, False)], "is_dummy_run": True}
    assert _synced(monkeypatch, tokens, decoding) == split
    # The plan's idle rank, and a record's, whose `moe_tokens` leaves it out.
    scheduled = sum(tokens)
    assert read({"rows": []}) == read(dummy | {"moe_tokens": scheduled}) == split
    # A record of an older ATOM, whose dummy scheduled its one token and so kept
    # the step whole: `moe_tokens` counts that token, or is not stated.
    assert read(dummy | {"moe_tokens": scheduled + 1}) is read(dummy) is None


@pytest.mark.parametrize("ranks, rounds", [(2, 769), (8, 138)])
def test_steps_split_by_atoms_rule_and_a_row_of_one_token_keeps_a_round_whole(
    tmp_path, monkeypatch, ranks, rounds
):
    engine = _engine(
        enable_tbo=True, max_num_batched_tokens=1024, data_parallel_size=ranks
    )
    steps = {}
    for p in plan(_write(tmp_path, *[engine] * ranks), _workload(3000)):
        steps.setdefault(p.step, []).append(p)
    tokens = {
        n: [_tokens(p) for p in s] + [0] * (ranks - len(s)) for n, s in steps.items()
    }
    splits = {n: _synced(monkeypatch, t) is not None for n, t in tokens.items()}
    a = [n for n, s in steps.items() if s[0].split is None]
    # ATOM runs every A round whole. One reaching the minimum would split, so it
    # holds a row of one token beside its counts, behind no parked decode; every
    # count runs once.
    assert len(a) == rounds and not any(splits[n] for n in a)
    past = [[t for t in tokens[n] if t] for n in a if max(tokens[n]) >= TBO_MIN - 1]
    assert past[0][-2:] == [511, 1] and {t[-1] for t in past} == {1}
    assert not any(p.held for n in a for p in steps[n])
    counts = [t for n in a for t in tokens[n] if t > 1]
    assert counts == list(range(2, 1025))
    # A B step is planned split where ATOM splits it, one with an idle rank and
    # a chunked row's among them.
    b = [n for n in steps if n not in a]
    assert [steps[n][0].split for n in b] == [splits[n] for n in b]
    assert any(splits[n] for n in b if steps[n][0].cached == ("chunk",))


def test_b_rows_on_a_context_take_each_query_size_over_chunk_cuts_and_prefixes(
    tmp_path,
):
    engine = _engine(data_parallel_size=1)
    points = plan(_write(tmp_path, engine), _workload(3000))
    contexts = {}
    for p in points:
        if p.cached[0]:
            assert (p.held, p.split, len(p.rows)) == (1, False, 1)
            ((q, c),) = p.rows
            contexts.setdefault(p.cached[0], set()).add((q, c - q))
    # Each query size and the 15 past it, or up to the budget, and from the
    # alignment up each multiple of 16 below it past it, on chunk cuts from the
    # scheduler's alignment, 64 at 16-token blocks, below the budget, then
    # whole budgets, then the last cut a budget fits behind in the longest
    # prompt.
    queries = {
        *range(1, 32),
        *(s + r for s in (32, 64, 128, 256, 497) for r in range(16)),
        *(s + r for s in (64, 128, 256) for r in (16, 32, 48)),
    }
    cuts = [64, 128, 256, 512, 1024, 2048, 2432]
    want = {(q, c) for q in queries for c in cuts if q + c <= 3000}
    assert contexts["chunk"] == want
    # Prefixes from one KV block, where no chunk row already takes them.
    assert {c for _, c in contexts["prefix"]} == {16, 32, 2480}
    no_prefix = engine | {"enable_prefix_caching": False}
    points = plan(_write(tmp_path, no_prefix), _workload(3000))
    assert {p.cached for p in points} == {("",), ("", ""), ("chunk",)}


def test_a_steps_chunked_rows_take_as_many_earlier_chunks_each(tmp_path):
    engine = _engine(enable_prefix_caching=False)
    earlier = {}
    for p in plan(_write(tmp_path, engine, engine), _workload(3000)):
        if p.cached == ("chunk",):
            ((q, c),) = p.rows
            earlier.setdefault(p.step, set()).add(-(-(c - q) // 512))
    assert {len(chunks) for chunks in earlier.values()} == {1}
    assert set().union(*earlier.values()) == {1, 2, 4, 5}


@pytest.mark.parametrize("dcp", [1, 2])
def test_a_final_chunk_under_the_last_forwards_rows_is_planned_where_atom_runs_it(
    tmp_path, dcp
):
    # DeepSeek-V4.1's 128-token blocks, under no minimum and then under its
    # decoder SWA bounded replay's, its 128-row window.
    engine = _engine(
        data_parallel_size=1,
        enable_prefix_caching=False,
        kv_cache_block_size=128,
        max_num_batched_tokens=1024,
        **({"decode_context_parallel_size": dcp} if dcp > 1 else {}),
    )
    designed = plan(_write(tmp_path, engine), _workload(3000))
    v41 = engine | {"min_final_prefill_rows": 128}
    points = [p for p in plan(_write(tmp_path, v41), _workload(3000)) if p.cached[0]]
    # Each designed final chunk as ATOM's own `replay_start` starts it, once.
    manager = SimpleNamespace(
        min_final_prefill_rows=128, hash_block_size=hash_block_size_for(128, dcp)
    )
    ran = []
    for p in designed:
        if p.cached == ("chunk",):
            ((q, c),) = p.rows
            seq = SimpleNamespace(has_per_req_cache=True, num_tokens=c)
            ran.append(
                (c - BlockManager.replay_start(manager, seq, c - q, hit=False), c)
            )
    assert [p.rows[0] for p in points] == list(dict.fromkeys(ran))
    assert len(points) < len(ran) and min(q for p in points for q, _ in p.rows) == 128
    if dcp == 1:
        # A 1-token tail runs as [129, 129] at context 128, [129, 257] at 256.
        assert {((129, 129),), ((129, 257),)} <= {p.rows for p in points}
    # A line of the row ATOM runs covers a moved point.
    tail = next(p for p in points if p.rows not in {d.rows for d in designed})
    line = {"rows": [[*tail.rows[0], False], [1, 9, True]], "is_dummy_run": False}
    assert covered([tail], {0: [line]}) == ([tail], [])


@pytest.mark.parametrize("budget", [1024, 1000])
@pytest.mark.parametrize("dcp", [1, 2])
def test_a_prefix_row_is_planned_where_atom_starts_it_at_the_hit_the_sweep_sends(
    tmp_path, dcp, budget
):
    # DeepSeek-V4.1's 128-token blocks, so at DCP 1 on a budget of whole
    # blocks a prefix's hits are the chunk cuts and its designs the chunk rows
    # unmoved; a budget off the blocks moves ATOM's hits below its contexts.
    # Then its 128-row minimum and its encoder SWA bounded replay, a `replay`
    # state transfer.
    engine = _engine(
        data_parallel_size=1,
        kv_cache_block_size=128,
        max_num_batched_tokens=budget,
        **({"decode_context_parallel_size": dcp} if dcp > 1 else {}),
    )
    designed = plan(_write(tmp_path, engine), _workload(3000))
    v41 = engine | {"min_final_prefill_rows": 128, "replays_state": True}
    points = plan(_write(tmp_path, v41), _workload(3000))
    hbs = hash_block_size_for(128, dcp)
    manager = SimpleNamespace(
        min_final_prefill_rows=128,
        hash_block_size=hbs,
        state=SimpleNamespace(transfer=StateTransfer.replay()),
    )

    def ran(q, c):
        # ATOM on a prompt's last `q` tokens behind `c` another request
        # computed: its hit, whole hash blocks short of the prompt's last
        # (`_walk_prefix`), then its own `replay_start`.
        at = min(c // hbs, -(-(c + q) // hbs) - 1) * hbs
        seq = SimpleNamespace(has_per_req_cache=True, num_tokens=c + q)
        return c + q - BlockManager.replay_start(manager, seq, at, hit=True), c + q

    # Each row is ATOM's at the hit the sweep sends, on every whole hash
    # block a design's context holds, and within the budget.
    prefix = [p.rows[0] for p in points if p.cached == ("prefix",)]
    assert all(ran(c - hit(v41, (q, c)), hit(v41, (q, c))) == (q, c) for q, c in prefix)
    # The contexts: from a hash block doubling, the budget doubling, and a
    # budget below the longest prompt.
    contexts = (128 * dcp, 256, 512, budget, 2 * budget, 3000 - budget)
    assert {hit(v41, r) for r in prefix} == {c // hbs * hbs for c in contexts}
    assert len(prefix) > 100 and max(q for q, _ in prefix) <= budget
    assert hit(engine, (5, 640)) == 635
    if dcp == 1 and budget == 1024:
        # Each design as ATOM runs it, once, where no chunk point runs it:
        # query 128 at hit 512 as [256, 640], query 1 as the final chunk's
        # own row, [129, 513].
        chunks = {p.rows for p in points if p.cached == ("chunk",)}
        designs = [p.rows[0] for p in designed if p.cached == ("chunk",)]
        want = dict.fromkeys(ran(q, c - q) for q, c in designs)
        assert prefix == [r for r in want if (r,) not in chunks and r[0] <= budget]
        assert (256, 640) in prefix and ((129, 513),) in chunks
    # A line of the row ATOM runs covers a moved point.
    moved = next(p for p in points if p.cached == ("prefix",))
    line = {"rows": [[*moved.rows[0], False], [1, 9, True]], "is_dummy_run": False}
    assert covered([moved], {0: [line]}) == ([moved], [])


def test_no_point_leaves_the_engine_or_the_workload(tmp_path):
    engine = _engine(data_parallel_size=1, enable_prefix_caching=False, max_num_seqs=1)
    points = plan(_write(tmp_path, engine), _workload(100))
    # One sequence: A's counts up to the longest prompt, one row each, and no B.
    assert [p.rows for p in points] == [((t, t),) for t in range(1, 101)]
    # Two rows and 15 parked decodes fill 17 sequences.
    _write(tmp_path, engine | {"max_num_seqs": 17})
    assert max(p.held for p in plan(tmp_path, _workload(3000))) == 15
    # A prompt leaves room in the context for its two output tokens.
    _write(tmp_path, engine | {"max_num_seqs": 64, "max_model_len": 50})
    assert max(c for p in plan(tmp_path, _workload(100)) for _, c in p.rows) == 48
    # A drafter's tokens take KV blocks too: one block of 16 holds 14 prompt
    # tokens and the two output tokens, but only 9 with three drafts; a parked
    # decode needs more than one.
    one_block = engine | {"num_kvcache_blocks": 1}
    assert len(plan(_write(tmp_path, one_block), _workload(100))) == 14
    _write(tmp_path, one_block | {"speculative": ["mtp", 3]})
    assert len(plan(tmp_path, _workload(100))) == 9
    # The smallest rank's pool bounds every rank's points.
    two = plan(
        _write(
            tmp_path,
            engine | {"data_parallel_size": 2},
            one_block | {"data_parallel_size": 2},
        ),
        _workload(100),
    )
    assert max(_tokens(p) for p in two) == 14


def test_a_deployment_no_delayer_coalesces_plans_a_alone(tmp_path):
    points = plan(_write(tmp_path, _engine(), _engine()), _workload(300), True)
    assert len(points) == 512 and all(p.split is None for p in points)


@pytest.mark.parametrize(
    "second, refusal",
    [
        (
            {"enable_tbo": True},
            "dp0 and dp1 state two engines, which differ on enable_tbo",
        ),
        (None, "states no engine for DP rank 1 of 2"),
    ],
)
def test_ranks_that_state_two_engines_or_none_are_refused(tmp_path, second, refusal):
    engines = [_engine()] + ([_engine() | second] if second else [])
    with pytest.raises(ValueError, match=refusal):
        plan(_write(tmp_path, *engines), _workload(3000))


def test_an_engine_file_that_states_no_prefix_caching_is_refused(tmp_path):
    engine = _engine(data_parallel_size=1)
    del engine["enable_prefix_caching"]
    with pytest.raises(ValueError, match="dp0.engine.json states no enable_prefix"):
        plan(_write(tmp_path, engine), _workload(3000))


def test_a_line_covers_a_by_its_tokens_unsplit_and_b_by_its_rows_and_split():
    a = Point(1, ((8, 8),), ("",), 0, None, 0, {})
    b = Point(0, ((3, 3), (5, 5)), ("", ""), 2, False, 9, {})
    split = Point(1, ((3, 3), (5, 5)), ("", ""), 2, True, 10, {})
    line = {"rows": [[3, 3, False], [5, 5, False], [1, 9, True]], "is_dummy_run": False}
    # Any rank's unsplit step of 8 prefill tokens holds A's count 8.
    assert covered([a, b, split], {0: [line]}) == ([a, b], [split])
    tbo = line | {"tbo_tokens": [3, 5]}
    assert covered([a, b, split], {1: [tbo]}) == ([split], [a, b])
    swapped = line | {"rows": [[5, 5, False], [3, 3, False]]}
    dummy = line | {"is_dummy_run": True}
    assert covered([a, b, split], {0: [swapped, dummy]}) == ([a], [b, split])


def test_split_steps_cut_each_other_ranks_row_from_256_at_every_residue(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ATOM_TBO_PREFILL_MIN_TOKENS", "1024")
    engine = _engine(enable_tbo=True, max_num_batched_tokens=4096, data_parallel_size=4)
    steps = {}
    for p in plan(_write(tmp_path, *[engine] * 4), _workload(3000)):
        if p.split and p.cached == ("",):
            steps.setdefault(p.step, []).append(p)
    lines = [
        [{"rows": [(q, c, False) for q, c in p.rows]} for p in s]
        for s in steps.values()
    ]
    # Every step is full and splits by its first rank alone, past the minimum;
    # the others' rows are cut into halves of 256 to 511 tokens, the second
    # starting at every residue mod 16.
    halves = [_split(step) for step in lines]
    assert len(lines) == 6 and None not in halves
    tokens = [[_tokens(p) >= 1024 for p in s] for s in steps.values()]
    assert tokens == [[True, False, False, False]] * 6
    cuts = [(first[r], second[r]) for first, second in halves for r in (1, 2, 3)]
    assert {a % 16 for a, _ in cuts} == set(range(16))
    assert all(256 <= a <= b <= 511 for a, b in cuts)
