# SPDX-License-Identifier: MIT
"""COMPASS_FIT_RELAY_JOIN: the relay term fitted over exactly joined requests (opt-in; off = fit_relay)."""

import json

import pytest

from atom.compass.backends import step_linear_fit as slf

FIXED, PER_BYTE = 0.005, 12e-9


def _record(tmp_path, n=40):
    """Request k: prefill seq n-1-k (prefill numbered them in another order), decode seq k (decode numbers its
    requests as they come in, and they come in k's order)."""
    p, d = tmp_path / "prefill" / "steps", tmp_path / "decode" / "steps"
    p.mkdir(parents=True)
    d.mkdir(parents=True)
    steps, pw, dw, hand, lines = [], [], [], [], []
    t = 10**12
    for k in range(n):
        prompt, ps = 1000 + 997 * k, n - 1 - k
        nbytes = int(8.75 * prompt)
        enter, exit_ = t, t + 50_000_000
        steps.append(
            {
                "step": k,
                "is_dummy_run": False,
                "batch": [[ps, 4, prompt]],
                "t_enter_ns": enter,
                "t_exit_ns": exit_,
                "t_launch_ns": [enter + 10, enter + 1_000_000],
            }
        )
        pw.append({"request_id": ps, "transfer_id": k, "write_nonce": 1000 + k})
        app = exit_ + int((FIXED + nbytes * PER_BYTE) * 1e9)
        dw.append(
            {
                "request_id": k,
                "write_nonce": 1000 + k,
                "t_load_ns": app + 1,
                "t_write_done_ns": app + 2,
            }
        )
        hand.append({"t_recv_ns": app + 5, "prompt_tokens": prompt})
        lines.append(f"{app} 1 app {app} 0 1 1")
        lines.append(f"{app + 100} 1 body {app + 50} {nbytes} 1 1")
        t += 1_000_000_000
    (p / "dp0.jsonl").write_text("\n".join(map(json.dumps, steps)) + "\n")
    (p / "dp0.tp0.writes.jsonl").write_text("\n".join(map(json.dumps, pw)) + "\n")
    (d / "dp0.tp0.writes.jsonl").write_text("\n".join(map(json.dumps, dw)) + "\n")
    (d / "dp0.handoff.jsonl").write_text("\n".join(map(json.dumps, hand)) + "\n")
    (p / "intake.stamps").write_text("")
    (d / "intake.stamps").write_text("\n".join(lines) + "\n")
    return p / "intake.stamps", d / "intake.stamps"


def test_joined_recovers_the_law(tmp_path):
    term, report = slf.fit_relay_joined([_record(tmp_path)])
    assert term["fixed_s"] == pytest.approx(FIXED, rel=1e-3)
    assert term["per_byte_s"] == pytest.approx(PER_BYTE, rel=1e-3)
    assert report["joined"]["requests"] == 40


def test_switch(monkeypatch):
    monkeypatch.delenv(slf.RELAY_JOIN_ENV, raising=False)
    assert slf.relay_join_on() is False
    monkeypatch.setenv(slf.RELAY_JOIN_ENV, "1")
    assert slf.relay_join_on() is True
    monkeypatch.setenv(slf.RELAY_JOIN_ENV, "2")
    with pytest.raises(ValueError):
        slf.relay_join_on()


def test_prompt_mismatch_is_left_out(tmp_path):
    p, d = _record(tmp_path)
    hand = d.parent / "dp0.handoff.jsonl"
    rows = [json.loads(x) for x in hand.read_text().splitlines()]
    rows[0]["prompt_tokens"] += 1
    hand.write_text("\n".join(map(json.dumps, rows)) + "\n")
    _, report = slf.fit_relay_joined([(p, d)])
    assert report["joined"]["left_prompt"] == 1 and report["joined"]["requests"] == 39
