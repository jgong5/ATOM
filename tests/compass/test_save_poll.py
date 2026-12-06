# SPDX-License-Identifier: MIT
"""wuhuikx/LLM-Booster#734 cell B (P at DP2, an offload-tier producer): the engine loop's poll after a forward applies the source-safe reports of
the Store saves earlier forwards handed out, and on every saved chunk rebuilds the set of the whole save's blocks
(`chunked_scheduler._source_group_finished`), so that poll grows with each save's tokens squared.

Under ``COMPASS_FIT_SAVE_POLL=1`` each sample carries `save_q12`, the squares of the tokens of the saves its rank's two
previous lines handed out (`step_labels.save_poll_q`: a line's kv ``save`` entries, each the request's context through
that line less the tokens already saved), and `fit_host` fits `prefill.E_out` as always, then the column ``save_q12`` on
what that law leaves. A run's runner keeps the saves it hands its worker (`OffloadDecisions`) and its batches' context
lengths, and prices the column from its two previous steps (`_save_poll_q`); a law with the column refuses a forward that
states none. Unset, nothing changes.
"""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_parity_recurrence import _labelled, record

from atom.compass.backends.resolver import CostRefused
from atom.compass.backends.shape import BatchView, RequestShape
from atom.compass.backends.step_labels import (
    SAVE_POLL_COLUMN,
    SAVE_POLL_ENV,
    Sample,
    save_poll_on,
    save_poll_q,
    save_tokens,
)
from atom.compass.backends.step_linear_fit import fit_host
from atom.compass.runner import overrides
from atom.compass.runner.overrides import (
    HOST_SEGMENTS,
    OUT_SEGMENT,
    HostDeviceRecurrence,
)

#: What the poll after a forward pays per 1e9 tokens^2 of the saves its two previous forwards handed out.
C = 0.2e-3


def test_the_switch_is_0_or_1_and_unset_is_off(monkeypatch):
    monkeypatch.delenv(SAVE_POLL_ENV, raising=False)
    assert not save_poll_on()
    for value, on in (("0", False), ("", False), ("1", True)):
        monkeypatch.setenv(SAVE_POLL_ENV, value)
        assert save_poll_on() is on
    monkeypatch.setenv(SAVE_POLL_ENV, "on")
    with pytest.raises(ValueError, match=SAVE_POLL_ENV):
        save_poll_on()


def _line(step, batch=(), kv=()):
    rows = [list(b) for b in batch]
    return {"step": step, "batch": rows, "kv": [list(e) for e in kv]}


def test_a_save_covers_its_request_through_the_forward_less_what_was_saved():
    context = {7: 40000, 8: 9000}
    kv = [(7, "save", 32768, 0), (8, "save", 0, 0), (9, "save", 0, 0)]
    kv += [(7, "load", 0, 64)]
    line = _line(3, kv=kv)
    assert save_tokens(line, context) == [40000 - 32768, 9000, 0]


def test_a_line_s_value_is_the_squared_save_tokens_of_its_two_previous_lines():
    lines = [
        _line(0, batch=[(7, 32768, 32768)], kv=[(7, "save", 0, 0)]),  # saves 32768
        _line(1, batch=[(7, 16384, 49152)], kv=[(7, "save", 32768, 0)]),  # saves 16384
        _line(2),  # a dummy: saves nothing
        # its whole context: 101000
        _line(3, batch=[(8, 1000, 101000)], kv=[(8, "save", 0, 0)]),
        _line(4),
    ]
    q = [32768**2 / 1e9, 16384**2 / 1e9, 0.0, 101000**2 / 1e9, 0.0]
    want = [0.0, q[0], q[0] + q[1], q[1] + q[2], q[2] + q[3]]
    assert save_poll_q(lines) == pytest.approx(want)


def test_a_sample_carries_its_line_s_value_only_under_the_switch(tmp_path, monkeypatch):
    steps = record()
    steps[1]["kv"] = [[7, "save", 0, 0]]
    monkeypatch.delenv(SAVE_POLL_ENV, raising=False)
    off = _labelled(tmp_path, steps)
    assert [s.save_q12 for s in off] == [0.0] * len(off)
    monkeypatch.setenv(SAVE_POLL_ENV, "1")
    on = _labelled(tmp_path, steps)
    # step 1's save covers request 7 through step 1 (its context 100): steps 2 and 3 carry it
    assert [round(s.save_q12 * 1e9) for s in on] == [0, 0, 100**2, 100**2, 0]
    assert [s.host for s in on] == [s.host for s in off]


def _sample(step, tokens, e_out, q, run="a"):
    view = BatchView((RequestShape(tokens, tokens, False),), produces_output=True)
    host = {g: 1e-4 for g in HOST_SEGMENTS} | {"E_out": e_out}
    provenance = {"source": "record", "run": run, "requests": [step], "config": {}}
    return Sample(step, 0, view, 0.01, None, host, False, provenance, save_q12=q)


def _cell(rng, run="a", n=300):
    """Output prefills whose E_out is 0.3 ms plus 5 ns a token, plus `C` per
    1e9 tokens^2 of saves for a third of them."""
    out = []
    for i in range(n):
        tokens = int(rng.integers(1000, 32000))
        q = float(rng.uniform(0, 60)) if i % 3 == 0 else 0.0
        e = (3e-4 + 5e-9 * tokens) * rng.uniform(0.99, 1.01) + C * q
        out.append(_sample(i, tokens, e, q, run))
    return out


def test_the_column_is_fitted_on_what_e_out_s_law_leaves_and_absent_unset(
    monkeypatch,
):
    cell = _cell(np.random.default_rng(734))
    monkeypatch.delenv(SAVE_POLL_ENV, raising=False)
    off, _ = fit_host(cell)
    assert SAVE_POLL_COLUMN not in json.dumps(off.get("columns", {}))
    bare = [dataclasses.replace(s, save_q12=0.0) for s in cell]
    same = json.dumps(fit_host(bare)[0], sort_keys=True, default=str)
    assert json.dumps(off, sort_keys=True, default=str) == same
    monkeypatch.setenv(SAVE_POLL_ENV, "1")
    on, report = fit_host(cell)
    # E_out's own law is the one fitted without the column; the column takes what it leaves
    assert on["laws"] == off["laws"]
    c = on["columns"]["prefill"]["E_out"][SAVE_POLL_COLUMN]
    assert 0 < c < 2 * C
    assert report["prefill.E_out"]["save_poll"]["samples"] == 100


def _host(columns):
    laws = {"prefill": {g: [1e-4, 0.0, 0.0] for g in (*HOST_SEGMENTS, OUT_SEGMENT)}}
    return HostDeviceRecurrence(laws, (), lambda: 0.0, columns=columns)


def _forward(**kw):
    return SimpleNamespace(
        total_seqs_num_prefill=1,
        total_tokens_num=8000,
        total_seqs_num=1,
        produces_output=lambda: True,
        **kw,
    )


def test_a_run_prices_the_column_its_batch_states_and_refuses_one_without():
    run = _host({"prefill": {"E_out": {SAVE_POLL_COLUMN: C}}})
    assert run.prices_save_poll() and not _host(None).prices_save_poll()
    with pytest.raises(CostRefused, match="prefill.E_out.save_q12"):
        run.charge(_forward(compass_launch={}), 0.01, 0.0)
    run.charge(_forward(compass_launch={SAVE_POLL_COLUMN: 50.0}), 0.01, 0.0)
    assert run.segments["E_out"] == pytest.approx(1e-4 + C * 50.0)
    run.charge(_forward(compass_launch={SAVE_POLL_COLUMN: 0.0}), 0.01, 0.0)
    assert run.segments["E_out"] == pytest.approx(1e-4)


class _Base:
    def process_kvconnector_output(self, meta):
        return "dispatched"


class _Runner(overrides.OffloadDecisions, _Base):
    rank = 0
    compass_host = _host({"prefill": {"E_out": {SAVE_POLL_COLUMN: C}}})


def _meta(*saves):
    def req(r, k):
        spec = SimpleNamespace(skip_leading_tokens=k)
        return SimpleNamespace(req_id=r, load_spec=None, save_spec=spec)

    none = SimpleNamespace(req_id=99, load_spec=None, save_spec=None)
    return SimpleNamespace(requests=[req(r, k) for r, k in saves] + [none])


def _batch(*rows):
    return SimpleNamespace(
        req_ids=[r for r, _ in rows],
        context_lens=[c for _, c in rows],
        is_dummy_run=False,
        total_seqs_num=len(rows),
    )


def test_a_runner_prices_the_saves_of_its_two_previous_steps():
    r = _Runner()
    host = r.compass_host
    # step 0: request 7's first chunk goes out with a save of it
    assert r.process_kvconnector_output(_meta((7, 0))) == "dispatched"
    assert overrides._save_poll_q(r, _batch((7, 32768)), host) == 0.0
    # step 1: its next chunk and a save of it
    r.process_kvconnector_output(_meta((7, 32768)))
    one = 32768**2 / 1e9
    assert overrides._save_poll_q(r, _batch((7, 49152)), host) == pytest.approx(one)
    # step 2: a dummy hands nothing out
    dummy = SimpleNamespace(
        req_ids=[], context_lens=[], is_dummy_run=True, total_seqs_num=0
    )
    both = (32768**2 + 16384**2) / 1e9
    assert overrides._save_poll_q(r, dummy, host) == pytest.approx(both)
    last = 16384**2 / 1e9
    assert overrides._save_poll_q(r, _batch((8, 100)), host) == pytest.approx(last)
    # a host without the column keeps nothing and asks nothing
    assert overrides._save_poll_q(r, _batch((8, 100)), _host(None)) is None
    other = _Runner()
    other.compass_host = _host(None)
    other.process_kvconnector_output(_meta((7, 0)))
    assert "_compass_saves" not in vars(other)
    # nor does a TP rank other than 0, which prices no step
    tp1 = _Runner()
    tp1.rank = 1
    tp1.process_kvconnector_output(_meta((7, 0)))
    assert "_compass_saves" not in vars(tp1)
