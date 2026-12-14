# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The run file's ``store_paired`` (`atom.compass.run.STORE_PAIRED`), and LP
mooncake_store answering its calls under it.

What each group defends:

* **The key.** It marks LP mooncake_store as answering in pairs, rides the
  decode lead and needs a Store entry; the run commands write it on with the
  decode lead and a Store entry unless ``--no-store-paired``, and off
  otherwise unless ``--store-paired``.
* **The launched LP.** `test_mooncake_store_lp`'s end-to-end run, a put whose
  lane ends at 0.5 s, a query, then a query and a renewal, under an authority
  whose table declares the Store's calls answered in pairs: the same replies
  at the same times, and none refused as an orphan.
"""

import dataclasses
import json

import pytest
import test_mooncake_store_lp as store_lp
from test_decode_lead_run import _run
from test_drive_runfile import build

from atom.compass import run as compass_run
from atom.compass.backends.step_stub import Coefficients
from atom.compass.clock import ClockAuthority, LpId
from atom.compass.kv import mooncake_store_server as store

STORE = LpId("mooncake_store")


# --- the key ------------------------------------------------------------------


def test_the_key_marks_the_store_as_answering_in_pairs():
    run = _run(**{store.ENTRY: store_lp._entry()})
    assert not compass_run.channel_table(run).paired(STORE)
    table = compass_run.channel_table(run | {compass_run.STORE_PAIRED: True})
    assert table.paired(STORE)
    call = "engine-P->mooncake_store:lookup#dp1"
    assert table.reaction_delay(call, table.reverse(call)) == 0.0
    put = "engine-P->mooncake_store:transfer#dp1"  # a call too, answered
    assert table.reverse(put) == "mooncake_store->engine-P:transfer#dp1"
    assert table.reaction_delay(put, table.reverse(put)) == 0.0


@pytest.mark.parametrize(
    "more, error, named",
    [
        ({compass_run.STORE_PAIRED: 1}, TypeError, "store_paired is 1"),
        (
            {compass_run.STORE_PAIRED: True, compass_run.DECODE_LEAD: False},
            ValueError,
            "rides its decode_lead",
        ),
    ],
    ids=["int", "no-decode-lead"],
)
def test_the_key_is_a_bool_that_rides_the_decode_lead(more, error, named):
    run = _run(**{store.ENTRY: store_lp._entry()}) | more
    with pytest.raises(error, match=named):
        compass_run.channel_table(run)


def test_the_key_needs_a_store_entry():
    with pytest.raises(ValueError, match="no mooncake_store entry"):
        compass_run.channel_table(_run(**{compass_run.STORE_PAIRED: True}))


@pytest.mark.parametrize(
    "flags, on",
    [
        (("--decode-lead", "--mooncake-store"), True),
        (("--decode-lead", "--mooncake-store", "--no-store-paired"), False),
        (("--decode-lead",), False),
        (("--mooncake-store",), False),
        (("--decode-lead", "--store-paired"), True),
    ],
    ids=["lead-and-store", "turned-off", "no-store", "no-lead", "asked-for"],
)
def test_the_key_is_on_with_the_lead_and_a_store_unless_the_command_says(
    tmp_path, flags, on
):
    stub, entry = tmp_path / "stub.json", tmp_path / "store.json"
    stub.write_text(json.dumps(dataclasses.asdict(Coefficients())))
    entry.write_text(json.dumps(store_lp._entry()))
    named = []
    for flag in flags:
        named += [flag, str(entry)] if flag == "--mooncake-store" else [flag]
    run = build(tmp_path, "--step-stub", str(stub), *named)
    assert run[compass_run.STORE_PAIRED] is on


# --- the launched LP ----------------------------------------------------------


class _Paired(ClockAuthority):
    """The authority of `store_lp`'s end-to-end run, its table declaring LP
    mooncake_store's calls answered in pairs under a lead's terms."""

    def __init__(self, table, **kw):
        table.mark_paired(STORE)
        table.decode_lead = True
        super().__init__(table, ceilings=True, wide_ceilings=True, **kw)


def test_the_launched_lp_answers_in_pairs_on_the_run_s_clock(tmp_path, monkeypatch):
    monkeypatch.setattr(store_lp, "ClockAuthority", _Paired)
    store_lp.test_the_launched_lp_answers_an_engine_on_the_run_s_clock(
        tmp_path, monkeypatch
    )
