# SPDX-License-Identifier: MIT
"""``COMPASS_HOST_LAUNCH_HEADS_POP=1`` (#3720 S88 FHI): on ``COMPASS_HOST_LAUNCH_HEADS=1``'s path the heads' population price
``n (a + b (n - 1) + c L)`` over the fixed window ``[start - 50 ms, start + 100 ms]`` (expectation over the unseen heads), ``L`` the
stage's rank's Store loads in service (`launch_heads.pop_price`, `stage_stream.StreamCopies.in_service`); it replaces head_s's fixed
point. Unset, nothing changes."""

import math
from types import SimpleNamespace

import pytest

from atom.compass.kv import connector, launch_heads, mooncake_store, stage_stream
from atom.compass.kv.launch_heads import HEADS, POP, POP_AFTER_S, POP_BEFORE_S, pop_price, pop_term
from atom.compass.kv.stage_stream import Copy, StageTimeline, StreamCopies
from atom.compass.runner import overrides
from atom.compass.runner.overrides import HostDeviceRecurrence, launch_pool_entry

LAWS = {
    "middle": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.0247, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
    "prefill": {"E": [0.0, 0.0, 0.0], "W_pre": [0.0013, 0.0, 0.0], "W_launch": [0.0226, 0.0, 0.0],
                "W_post": [0.0001, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
}
TERM = {"W_launch": {"middle": 0.0239, "prefill": 0.0270}, "c1_s": 0.0023, "c2_s": 0.00083, "record_cap": 16,
        "centring": "mean"}
POPF = {"a_s": 0.007, "b_s": 0.003, "c_s": 0.006, "l_cap": 4}
PTERM = {**TERM, "head_s": 0.0, "head_rate_window_s": 10.0, "head_pop": POPF}


@pytest.fixture
def clean(monkeypatch):
    for env in (HEADS, POP, launch_heads.LAW, launch_heads.SHIFT, overrides.LAUNCH_POOL_ENV):
        monkeypatch.delenv(env, raising=False)
    connector._STORE_LOADS[0] = 0
    mooncake_store._STAGE_SHELL = None
    yield monkeypatch
    connector._STORE_LOADS[0] = 0
    mooncake_store._STAGE_SHELL = None


def batch(tasks=None, heads=None, rate=None, loads=None):
    b = SimpleNamespace(total_seqs_num_prefill=1, total_tokens_num=8192, total_seqs_num=1)
    b.produces_output = lambda: False
    for name, v in (("compass_pd_tasks", tasks), ("compass_pd_heads", heads), ("compass_pd_head_rate", rate),
                    ("compass_store_loads", loads)):
        if v is not None:
            setattr(b, name, v)
    return b


def run_forwards(batches, pool, stage=(1, 4)):
    clock = [0.0]
    rec = HostDeviceRecurrence(LAWS, (), lambda: clock[0], stage, launch_pool={**pool, "cap": 16})
    out = []
    for b in batches:
        charge = rec.charge(b, 0.05, 0.0)
        out.append((dict(rec.segments), rec.pool_tasks, rec.pool_heads, rec.pool_heads_exp, rec.pool_loads))
        clock[0] += charge
    return out


# -- the price ----------------------------------------------------------------------------------------------------------------


def test_the_price_counts_the_fixed_window_inclusive_and_adds_per_head_pair_and_load():
    start = 10.0
    heads = (start - POP_BEFORE_S - 1e-6, start - POP_BEFORE_S, start, start + POP_AFTER_S, start + POP_AFTER_S + 1e-6)
    n, t, e = pop_price(POPF, heads, start, 0.0, start - 0.03, 2)
    assert (n, e) == (3, 0.0)
    assert t == pytest.approx(3 * 0.007 + 3 * 2 * 0.003 + 2 * 3 * 0.006)
    assert pop_price(POPF, (), start, 0.0, start - 0.03, 9) == (0, 0.0, 0.0)  # no head: nothing, whatever the loads


def test_the_unseen_heads_are_priced_in_expectation_after_the_call_and_the_loads_capped():
    start, call, lam = 5.0, 4.97, 4.0
    e_want = lam * (start + POP_AFTER_S - call)
    n, t, e = pop_price(POPF, (start,), start, lam, call, 7)
    assert n == 1 and e == pytest.approx(e_want)
    m = 1 + e_want
    assert t == pytest.approx(0.007 * m + 0.003 * (0 + 2 * 1 * e_want + e_want ** 2) + 0.006 * 4 * m)
    early = pop_price(POPF, (), start, lam, start - 1.0, 0)  # a call long before: the expectation spans the whole window
    assert early[2] == pytest.approx(lam * (POP_BEFORE_S + POP_AFTER_S))


def test_the_price_refuses_bad_inputs():
    with pytest.raises(ValueError, match="Store loads"):
        pop_price(POPF, (), 1.0, 0.0, 1.0, -1)
    with pytest.raises(ValueError, match="rate"):
        pop_price(POPF, (), 1.0, float("nan"), 1.0, 0)


def test_the_term_field_is_checked():
    assert pop_term(PTERM) == POPF
    with pytest.raises(ValueError, match="head_pop"):
        pop_term(TERM)
    with pytest.raises(ValueError, match="b_s"):
        pop_term({**PTERM, "head_pop": {**POPF, "b_s": -1.0}})
    with pytest.raises(ValueError, match="l_cap"):
        pop_term({**PTERM, "head_pop": {**POPF, "l_cap": 0}})
    with pytest.raises(ValueError, match="head_s must be 0"):
        pop_term({**PTERM, "head_s": 0.01})
    no_rate = dict(PTERM)
    no_rate.pop("head_rate_window_s")
    with pytest.raises(ValueError, match="head_rate_window_s"):
        pop_term(no_rate)


# -- the launch -------------------------------------------------------------------------------------------------------------


def test_launch_pool_entry_reads_head_pop_only_with_heads_and_pop(clean):
    assert "head_pop" not in launch_pool_entry(PTERM, 16, heads=False)
    assert "head_pop" not in launch_pool_entry(PTERM, 16, heads=True)  # POP unset
    clean.setenv(POP, "1")
    assert launch_pool_entry(PTERM, 16, heads=True)["head_pop"] == POPF
    assert "head_pop" not in launch_pool_entry(PTERM, 16, heads=False)


def test_unset_a_term_with_head_pop_prices_as_the_term_alone(clean):
    spans = [(-1.0, 9.0, 4)]
    b = lambda: batch(spans, (0.0, 0.01), (0.0, 3.0), 2)
    plain = run_forwards([b(), b()], TERM)
    withp = run_forwards([b(), b()], PTERM)
    assert [(s["W_launch"], w, h, x, ld) for s, w, h, x, ld in plain] == [(s["W_launch"], w, h, x, ld) for s, w, h, x, ld in withp]
    assert all(ld is None for *_, ld in withp)


def test_on_the_launch_adds_the_population_price(clean):
    clean.setenv(HEADS, "1")
    clean.setenv(POP, "1")
    spans = [(-1.0, 9.0, 4)]
    base = TERM["W_launch"]["middle"] + TERM["c1_s"] * 4 + TERM["c2_s"] * 16
    start = 0.001  # prepared = W_pre
    heads = (start - 0.04, start + 0.02, start + 0.2)
    (seg, tasks, n, e, ld), = run_forwards([batch(spans, heads, (start - 0.02, 2.0), 3)], PTERM)
    want = pop_price(POPF, heads, start, 2.0, start - 0.02, 3)
    assert tasks == 4 and n == 2 and ld == 3 and e == pytest.approx(want[2])
    assert seg["W_launch"] == pytest.approx(base + want[1])
    with pytest.raises(ValueError, match="one is missing"):
        run_forwards([batch(spans, heads, (start, 2.0), None)], PTERM)
    with pytest.raises(ValueError, match="one is missing"):
        run_forwards([batch(spans, heads, None, 1)], PTERM)


def test_on_with_head_s_the_term_is_refused(clean):
    clean.setenv(HEADS, "1")
    clean.setenv(POP, "1")
    with pytest.raises(ValueError, match="head_s must be 0"):
        launch_pool_entry({**PTERM, "head_s": 0.02}, 16, heads=True)


# -- the loads in service ---------------------------------------------------------------------------------------------------


def test_in_service_counts_the_copies_a_worker_took_and_not_ended():
    sc = StreamCopies([{"load": 2, "save": 1}], [StageTimeline()], {"load": 0.0, "save": 0.0})
    for name in ("a", "b", "c"):
        sc.queue(Copy(0, "load", name, 1.0, [(0.2, 0.01, 0.0)], 8))
    sc.queue(Copy(0, "save", "s", 1.0, [(0.0, 0.02, 0.4)], 4))
    assert sc.in_service(0, "load", 0.9) == 0
    assert sc.in_service(0, "load", 1.1) == 2  # two workers; the third waits, not in service
    assert sc.in_service(0, "save", 1.1) == 1
    sc.advance(100.0)
    ends = sorted((c.req, c.start, c.end) for c in sc._done if c.kind == "load")
    assert [r for r, *_ in ends] == ["a", "b", "c"]
    third = ends[2]
    assert sc.in_service(0, "load", (third[1] + third[2]) / 2) == 1  # only the third, until done() drains it
    sc.done()
    assert sc.in_service(0, "load", (third[1] + third[2]) / 2) == 0


def test_loads_by_stage_reads_the_head_shell_and_a_later_stage_what_was_sent(clean):
    assert mooncake_store.loads_by_stage(1.0) is None
    assert connector.store_loads(1.0) == 0
    connector.set_store_loads(3)
    assert connector.store_loads(1.0) == 3  # a later stage: what the head sent
    sc = StreamCopies([{"load": 2}, {"load": 2}], [StageTimeline(), StageTimeline()], {"load": 0.0})
    sc.queue(Copy(1, "load", "x", 1.0, [(0.2, 0.01, 0.0)], 8))
    sc.queue(Copy(0, "load", "y", 1.0, [(0.2, 0.01, 0.0)], 8))
    sc.queue(Copy(0, "load", "z", 1.0, [(0.2, 0.01, 0.0)], 8))
    shell = SimpleNamespace()
    shell.__dict__.update(_stage=sc, _per_stage=1, _timelines=[None, None])
    mooncake_store._STAGE_SHELL = shell
    assert mooncake_store.loads_by_stage(1.05) == {0: 2, 1: 1}
    assert connector.store_loads(1.05) == 2  # the head: its own rank


def test_the_metadata_carries_the_counts_and_a_later_stage_reads_its_own():
    meta = SimpleNamespace(compass_store_loads={0: 2, 1: 5})
    assert stage_stream._loads_of(meta) == {0: 2, 1: 5}
    comp = SimpleNamespace(metas=[SimpleNamespace(), meta])
    assert stage_stream._loads_of(comp) == {0: 2, 1: 5}
    assert stage_stream._loads_of(SimpleNamespace()) is None


def test_pop_without_heads_is_refused_by_the_run(clean):
    from atom.compass import run as compass_run

    clean.setenv(POP, "1")
    clean.setenv(overrides.LAUNCH_POOL_ENV, "1")
    with pytest.raises(ValueError, match="COMPASS_HOST_LAUNCH_HEADS=1"):
        compass_run.host_launch_pool({"launch_pool": TERM}, SimpleNamespace(kv_transfer_config={}))


def test_the_placebo_reads_l_as_its_fixed_constant():
    pl = {**POPF, "l_fixed": 1.5}
    assert pop_term({**PTERM, "head_pop": pl})["l_fixed"] == 1.5
    with pytest.raises(ValueError, match="l_fixed"):
        pop_term({**PTERM, "head_pop": {**POPF, "l_fixed": -1}})
    a = pop_price(pl, (1.0,), 1.0, 0.0, 0.99, 0)
    b = pop_price(pl, (1.0,), 1.0, 0.0, 0.99, 4)
    assert a == b and a[1] == pytest.approx(0.007 + 0.006 * 1.5)


def test_in_service_reads_a_held_fence_s_return_event_too():
    sc = StreamCopies([{"load": 2}], [StageTimeline()], {"load": 0.0})
    sc.queue(Copy(0, "load", "a", 1.0, [(0.2, 0.01, 0.0)], 8))
    held = Copy(0, "load", "h", 1.0, [(0.2, 0.01, 0.0)], 8)
    held.start = 1.0
    sc._events.append((1.5, 99, held, 0, (1.2, 1.21, 0.0)))  # the 5-field form a PP IPC hold pushes
    assert sc.in_service(0, "load", 1.1) == 2
