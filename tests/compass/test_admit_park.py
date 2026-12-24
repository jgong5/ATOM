# SPDX-License-Identifier: MIT
"""wuhuikx/LLM-Booster#734 cell B (P at DP2, an offload-tier producer): a request parked for a Store load is walked and allocated in the
schedule of the step it parks at, not at its own first forward.

ATOM's scheduler parks a request whose prefix the offload tier holds (`Scheduler._early_load_tier_prefixes`, on any tick,
before the prefill delayer's DP all_reduce): it allocates the whole prompt and hands the load to the worker in that tick's
schedule, and the request's first forward later resumes it without a walk (`offload_resume`). The step line names the
load under `kv`, not in its `batch`. Under ``COMPASS_FIT_ADMIT_PARK=1`` each sample carries its step's parked tokens, the
most any DP rank parked there (`step_labels.group_parked`), and `admit` takes them as a fourth feature; a run reads the
loads off what it hands its workers (`OffloadDecisions`), takes the group's largest (`_group_parked`) and adds them to
the `E` of a forward that admits. Unset, nothing changes.
"""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_admission_e import ADMIT, _cell, _first
from test_parity_recurrence import _labelled, record

from compass.cost.resolver import CostRefused
from compass.engines.atom import run as compass_run
from compass.engines.atom.runner import overrides
from compass.engines.atom.runner.overrides import ADMIT_PARK_WIDTH, HostDeviceRecurrence
from compass.pricing.step.step_labels import (
    ADMIT_PARK_ENV,
    admit_park_on,
    group_parked,
    parked_tokens,
)
from compass.pricing.step.step_linear_fit import (
    ADMIT_FEATURES,
    ADMIT_PARK_FEATURES,
    fit_host,
    host_held_out,
)

#: What a forward that admits pays per token its group parked for a Store load.
PARK = 17e-9


def test_the_switch_is_0_or_1_and_unset_is_off(monkeypatch):
    monkeypatch.delenv(ADMIT_PARK_ENV, raising=False)
    assert not admit_park_on()
    for value, on in (("0", False), ("", False), ("1", True)):
        monkeypatch.setenv(ADMIT_PARK_ENV, value)
        assert admit_park_on() is on
    monkeypatch.setenv(ADMIT_PARK_ENV, "yes")
    with pytest.raises(ValueError, match=ADMIT_PARK_ENV):
        admit_park_on()


def _kv(step, *entries):
    return {"step": step, "kv": [list(e) for e in entries]}


def test_a_step_parks_what_its_loads_cover_and_the_group_the_most_any_rank_parked():
    # A load covers the tier's tokens past HBM's; saves and empty loads park nothing.
    line = _kv(
        5,
        (11, "load", 0, 65536),
        (12, "load", 29952, 89088),
        (13, "save", 0, 0),
        (14, "load", 768, 768),
    )
    assert parked_tokens(line) == 65536 + 59136
    assert parked_tokens({"step": 6}) == 0
    ranks = [
        [_kv(5, (11, "load", 0, 1000)), _kv(6), _kv(7, (20, "load", 0, 300))],
        [
            _kv(5, (31, "load", 0, 400), (32, "load", 0, 400)),
            _kv(6),
            _kv(7, (40, "load", 100, 2100)),
        ],
    ]
    assert group_parked(ranks) == {5: 1000, 7: 2000}


def test_a_sample_carries_its_step_s_parked_tokens_only_under_the_switch(
    tmp_path, monkeypatch
):
    steps = record()
    steps[2]["kv"] = [[9, "load", 0, 4096], [9, "save", 0, 0]]
    monkeypatch.delenv(ADMIT_PARK_ENV, raising=False)
    off = _labelled(tmp_path, steps)
    assert [s.parked for s in off] == [0] * len(off)
    monkeypatch.setenv(ADMIT_PARK_ENV, "1")
    on = _labelled(tmp_path, steps)
    assert [(s.step, s.parked) for s in on if s.parked] == [(2, 4096)]
    # Nothing else of a sample moves.
    assert [s.host for s in on] == [s.host for s in off]
    assert [s.admitted for s in on] == [s.admitted for s in off]


def _parked_cell(rng, run="a"):
    """`test_admission_e._cell`'s forwards, each admitting one with `PARK` per token its group parked on top."""
    out = []
    for s in _cell(rng, run=run):
        if s.admitted[0]:
            parked = int(rng.integers(0, 2_000_000)) if rng.uniform() < 0.7 else 0
            host = {**s.host, "E": s.host["E"] + PARK * parked}
            s = dataclasses.replace(s, host=host, parked=parked)
        out.append(s)
    return out


def test_admit_fits_the_parked_tokens_under_the_switch_and_is_as_before_unset(
    monkeypatch,
):
    cell = _parked_cell(np.random.default_rng(734))
    monkeypatch.setenv(ADMIT_PARK_ENV, "1")
    host, _ = fit_host(cell)
    assert len(host["admit"]) == len(ADMIT_PARK_FEATURES) == ADMIT_PARK_WIDTH
    assert host["admit"] == pytest.approx([*ADMIT, PARK], rel=0.1)
    # Unset, the fit ignores `parked`: three coefficients, the same entry as on samples that carry none.
    monkeypatch.delenv(ADMIT_PARK_ENV)
    off, _ = fit_host(cell)
    bare = [dataclasses.replace(s, parked=0) for s in cell]
    assert len(off["admit"]) == len(ADMIT_FEATURES)
    same = json.dumps(fit_host(bare)[0], sort_keys=True, default=str)
    assert json.dumps(off, sort_keys=True, default=str) == same
    # The kinds' E laws do not move with the switch: admit is fitted after them.
    assert off["laws"] == host["laws"]


def test_the_held_out_report_prices_parks_with_a_four_feature_admit(monkeypatch):
    rng = np.random.default_rng(11)
    monkeypatch.setenv(ADMIT_PARK_ENV, "1")
    errors = host_held_out(_parked_cell(rng) + _parked_cell(rng, run="b"))
    assert np.median(np.abs(errors["host admit E"])) < 0.02


def _host(admit):
    laws = {"prefill": {g: [1e-4, 0.0, 0.0] for g in overrides.HOST_SEGMENTS}}
    return HostDeviceRecurrence(laws, (), lambda: 0.0, admit=admit)


def test_a_run_adds_the_group_s_parks_to_an_admitting_forward_and_refuses_one_without():
    run = _host([*ADMIT, PARK])
    assert run.prices_parks() and not _host(list(ADMIT)).prices_parks()
    first = _first()
    with pytest.raises(CostRefused, match="no law for admit.parked"):
        run.charge(first, 0.01, 0.0)
    first.compass_parked = 1_000_000
    run.charge(first, 0.01, 0.0)
    paid = np.dot([*ADMIT, PARK], (1, 8000, 100_000, 1_000_000))
    assert run.segments["E"] == pytest.approx(1e-4 + paid)
    # A forward that admits nothing pays no parks and needs none.
    run.charge(_first((0, 0, 0)), 0.01, 0.0)
    assert run.segments["E"] == pytest.approx(1e-4)
    # A three-coefficient admit ignores them.
    three = _host(list(ADMIT))
    three.charge(first, 0.01, 0.0)
    paid = np.dot(ADMIT, (1, 8000, 100_000))
    assert three.segments["E"] == pytest.approx(1e-4 + paid)


class _Base:
    def process_kvconnector_output(self, meta):
        return "dispatched"


class _Runner(overrides.OffloadDecisions, _Base):
    compass_host = _host([*ADMIT, PARK])


def _meta(*loads):
    def req(h, t):
        spec = SimpleNamespace(hbm_cached_tokens=h, lmcache_cached_tokens=t)
        return SimpleNamespace(req_id=1, load_spec=spec, save_spec=None)

    saving = SimpleNamespace(req_id=2, load_spec=None, save_spec=None)
    return SimpleNamespace(requests=[req(h, t) for h, t in loads] + [saving])


def test_a_runner_sums_the_loads_it_hands_its_worker_until_a_priced_step_takes_them():
    r = _Runner()
    reply = r.process_kvconnector_output(_meta((0, 65536), (29952, 89088)))
    assert reply == "dispatched"
    r.process_kvconnector_output(_meta((768, 768)))
    one = SimpleNamespace(sync=None)
    assert overrides._group_parked(r, one, _host([*ADMIT, PARK])) == 65536 + 59136
    assert overrides._group_parked(r, one, _host([*ADMIT, PARK])) == 0
    # A host that prices no parks takes nothing and leaves them.
    r.process_kvconnector_output(_meta((0, 10)))
    assert overrides._group_parked(r, one, _host(list(ADMIT))) is None
    assert overrides._group_parked(r, one, None) is None
    assert vars(r)["_compass_parked"] == 10
    # A runner whose own host prices none keeps no count at all.
    r.compass_host = _host(list(ADMIT))
    vars(r).pop("_compass_parked")
    assert r.process_kvconnector_output(_meta((0, 65536))) == "dispatched"
    assert "_compass_parked" not in vars(r)


@pytest.mark.parametrize(
    "admit, ok",
    [([*ADMIT], True), ([*ADMIT, PARK], True), ([*ADMIT, PARK, 0.0], False)],
)
def test_a_run_file_takes_three_or_four_admit_coefficients(tmp_path, admit, ok):
    host = {"laws": {}, "admit": admit}
    if ok:
        compass_run._check_host(tmp_path / "run.json", host)
    else:
        with pytest.raises(ValueError, match="four with its DP group's parked"):
            compass_run._check_host(tmp_path / "run.json", host)
