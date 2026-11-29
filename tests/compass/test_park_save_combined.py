# SPDX-License-Identifier: MIT
"""#734 cell B / C (P at DP2, an offload-tier producer): ``COMPASS_FIT_ADMIT_PARK=1`` (`admit` prices the Store loads a step
parks) and ``COMPASS_FIT_SAVE_POLL=1`` (`prefill.E_out` prices the poll over the saves the two previous forwards handed out)
on together. They read different kv entries of the same lines (loads / saves), label different segments (an admitting
forward's E / an output prefill's E_out) and a run's runner counts both off the same connector meta: on together, each
gives what it gives alone, and neither moves the other.
"""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_admission_e import ADMIT, _first
from test_admit_park import PARK, _parked_cell
from test_parity_recurrence import _labelled, record

from atom.compass.backends.resolver import CostRefused
from atom.compass.backends.shape import BatchView, RequestShape
from atom.compass.backends.step_labels import (
    ADMIT_PARK_ENV,
    SAVE_POLL_COLUMN,
    SAVE_POLL_ENV,
    Sample,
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


def _switches(monkeypatch, park, save):
    for env, on in ((ADMIT_PARK_ENV, park), (SAVE_POLL_ENV, save)):
        if on:
            monkeypatch.setenv(env, "1")
        else:
            monkeypatch.delenv(env, raising=False)


def test_a_sample_carries_each_switch_s_value_as_that_switch_alone_gives_it(
    tmp_path, monkeypatch
):
    steps = record()
    steps[1]["kv"] = [[7, "save", 0, 0]]
    steps[2]["kv"] = [[9, "load", 0, 4096], [9, "save", 0, 0]]
    got = {}
    for park in (False, True):
        for save in (False, True):
            _switches(monkeypatch, park, save)
            got[park, save] = _labelled(tmp_path, steps)
    both = got[True, True]
    assert [s.parked for s in both] == [s.parked for s in got[True, False]]
    assert [s.save_q12 for s in both] == [s.save_q12 for s in got[False, True]]
    assert [(s.step, s.parked) for s in both if s.parked] == [(2, 4096)]
    assert any(s.save_q12 for s in both)
    # Nothing else of a sample moves.
    for key, samples in got.items():
        assert [s.host for s in samples] == [s.host for s in got[False, False]], key
        assert [s.admitted for s in samples] == [s.admitted for s in got[False, False]]


def _save_sample(step, tokens, e_out, q, rng):
    """An output prefill of run ``s`` whose `E` follows `test_admission_e._cell`'s
    kind law and whose `E_out` is `e_out`."""
    view = BatchView((RequestShape(tokens, tokens, False),), produces_output=True)
    e = (6e-4 + 4e-9 * tokens) * rng.uniform(0.98, 1.02)
    host = {g: 1e-4 for g in HOST_SEGMENTS} | {"E": e, "E_out": e_out}
    provenance = {"source": "record", "run": "s", "requests": [step], "config": {}}
    return Sample(step, 0, view, 0.01, None, host, False, provenance, save_q12=q)


def _combined_cell(rng):
    """`test_admit_park._parked_cell`'s forwards, and output prefills whose
    E_out is 0.3 ms plus 5 ns a token, plus `C` per 1e9 tokens^2 of saves for a
    third of them."""
    out = _parked_cell(rng)
    for i in range(300):
        tokens = int(rng.integers(1000, 32000))
        q = float(rng.uniform(0, 60)) if i % 3 == 0 else 0.0
        e = (3e-4 + 5e-9 * tokens) * rng.uniform(0.99, 1.01) + C * q
        out.append(_save_sample(i, tokens, e, q, rng))
    return out


def test_on_together_the_fit_is_each_switch_s_own_part(monkeypatch):
    cell = _combined_cell(np.random.default_rng(734))
    fits = {}
    for park in (False, True):
        for save in (False, True):
            _switches(monkeypatch, park, save)
            fits[park, save] = fit_host(cell)[0]
    both, park_only, save_only, off = (
        fits[True, True],
        fits[True, False],
        fits[False, True],
        fits[False, False],
    )
    # admit is the park switch's alone; E_out's column the save switch's alone
    assert both["admit"] == park_only["admit"]
    assert both["admit"] == pytest.approx([*ADMIT, PARK], rel=0.1)
    assert len(off["admit"]) == len(ADMIT)
    assert both["columns"] == save_only["columns"]
    assert both["columns"]["prefill"]["E_out"][SAVE_POLL_COLUMN] > 0
    assert SAVE_POLL_COLUMN not in json.dumps(park_only.get("columns", {}))
    # and no kind law moves with either
    assert both["laws"] == park_only["laws"] == save_only["laws"] == off["laws"]


def _host():
    laws = {"prefill": {g: [1e-4, 0.0, 0.0] for g in (*HOST_SEGMENTS, OUT_SEGMENT)}}
    columns = {"prefill": {"E_out": {SAVE_POLL_COLUMN: C}}}
    return HostDeviceRecurrence(
        laws, (), lambda: 0.0, admit=[*ADMIT, PARK], columns=columns
    )


def test_a_run_prices_both_and_refuses_a_forward_lacking_either():
    run = _host()
    assert run.prices_parks() and run.prices_save_poll()
    first = _first()
    first.compass_launch = {SAVE_POLL_COLUMN: 50.0}
    with pytest.raises(CostRefused, match="admit.parked"):
        run.charge(first, 0.01, 0.0)
    first.compass_parked = 1_000_000
    first.compass_launch = {}
    with pytest.raises(CostRefused, match="prefill.E_out.save_q12"):
        run.charge(first, 0.01, 0.0)
    first.compass_launch = {SAVE_POLL_COLUMN: 50.0}
    run.charge(first, 0.01, 0.0)
    paid = np.dot([*ADMIT, PARK], (1, 8000, 100_000, 1_000_000))
    assert run.segments["E"] == pytest.approx(1e-4 + paid)
    assert run.segments["E_out"] == pytest.approx(1e-4 + C * 50.0)


class _Base:
    def process_kvconnector_output(self, meta):
        return "dispatched"


class _Runner(overrides.OffloadDecisions, _Base):
    rank = 0
    compass_host = _host()


def _meta(loads=(), saves=()):
    def load(h, t):
        spec = SimpleNamespace(hbm_cached_tokens=h, lmcache_cached_tokens=t)
        return SimpleNamespace(req_id=1, load_spec=spec, save_spec=None)

    def save(r, k):
        spec = SimpleNamespace(skip_leading_tokens=k)
        return SimpleNamespace(req_id=r, load_spec=None, save_spec=spec)

    return SimpleNamespace(
        requests=[load(h, t) for h, t in loads] + [save(r, k) for r, k in saves]
    )


def _batch(*rows):
    return SimpleNamespace(
        req_ids=[r for r, _ in rows],
        context_lens=[c for _, c in rows],
        is_dummy_run=False,
        total_seqs_num=len(rows),
    )


def test_a_runner_counts_its_parks_and_its_saves_off_the_same_meta():
    r = _Runner()
    host, one = r.compass_host, SimpleNamespace(sync=None)
    assert r.process_kvconnector_output(_meta(loads=[(0, 65536)], saves=[(7, 0)])) == (
        "dispatched"
    )
    assert overrides._group_parked(r, one, host) == 65536
    assert overrides._save_poll_q(r, _batch((7, 32768)), host) == 0.0
    r.process_kvconnector_output(_meta(loads=[(768, 1768)], saves=[(7, 32768)]))
    assert overrides._group_parked(r, one, host) == 1000
    assert overrides._save_poll_q(r, _batch((7, 49152)), host) == pytest.approx(
        32768**2 / 1e9
    )
    r.process_kvconnector_output(_meta())
    assert overrides._group_parked(r, one, host) == 0
    assert overrides._save_poll_q(r, _batch((7, 49153)), host) == pytest.approx(
        (32768**2 + 16384**2) / 1e9
    )
