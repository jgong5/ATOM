"""COMPASS_CLIENT_DISPATCH (#3720 item 52): aiperf's dispatch of one instant's sends on the traffic LP's clock
(`compass_harness.dispatch`, `compass_harness.traffic_lp.TrafficLP._stamp_sends`)."""

import json
from importlib import metadata
from types import SimpleNamespace

import pytest


def _missing() -> str | None:  # as test_harness_traffic_lp.py: the harness needs aiperf
    try:
        metadata.version("compass-harness")
        import compass_harness  # noqa: F401
    except metadata.PackageNotFoundError as e:
        return f"{e.name} is not installed"
    except RuntimeError as e:
        return str(e)
    return None


if _why := _missing():
    pytest.skip(f"needs agentx-harness and compass-harness: {_why}", allow_module_level=True)

from compass_harness import dispatch  # noqa: E402
from compass_harness.dispatch import Dispatch  # noqa: E402

TERMS = {"credit_gap_s": 1e-3, "cold": {"fixed_s": 0.0, "per_byte_s": 1e-8}, "warm": {"fixed_s": 1e-3, "per_byte_s": 0.0}}


def test_off_unless_a_fit_report_is_named(monkeypatch):
    monkeypatch.delenv(dispatch.ENV, raising=False)
    assert Dispatch.from_env() is None and not dispatch.enabled()
    monkeypatch.setenv(dispatch.ENV, "")
    assert Dispatch.from_env() is None and not dispatch.enabled()


def test_the_fit_report_is_read(tmp_path, monkeypatch):
    f = tmp_path / "fit.json"
    f.write_text(json.dumps(TERMS))
    monkeypatch.setenv(dispatch.ENV, str(f))
    d = Dispatch.from_env()
    assert dispatch.enabled() and d.gap == 1e-3 and d.build == {"cold": (0.0, 1e-8), "warm": (1e-3, 0.0)}


@pytest.mark.parametrize("bad", [{**TERMS, "credit_gap_s": -1}, {**TERMS, "cold": 3}, {k: v for k, v in TERMS.items() if k != "warm"}])
def test_bad_terms_are_refused(bad):
    with pytest.raises(ValueError):
        Dispatch(bad)


def test_credits_go_round_robin_and_each_worker_builds_in_turn():
    d = Dispatch(TERMS)
    # 4 cold requests of 1 MB (10 ms each) over 2 workers, credits 1 ms apart:
    # worker 0 takes credits 0 and 2, worker 1 credits 1 and 3
    got = d.offsets([("a", 1_000_000), ("b", 1_000_000), ("c", 1_000_000), ("d", 1_000_000)], workers=2)
    assert got == pytest.approx([0.010, 0.011, 0.020, 0.021])


def test_a_conversations_first_send_is_cold_and_later_ones_warm():
    d = Dispatch(TERMS)
    assert d.offsets([("a", 1_000_000)], 4) == pytest.approx([0.010])  # cold: 10 ms
    assert d.offsets([("a", 1_000_000)], 4) == pytest.approx([0.001])  # warm: fixed 1 ms
    assert d.offsets([("b", 2_000_000), ("a", 2_000_000)], 4) == pytest.approx([0.020, 0.002])


def test_a_request_with_no_body_builds_nothing():
    d = Dispatch(TERMS)
    assert d.offsets([("a", None), ("b", 0)], 1) == pytest.approx([0.0, 0.001])


def _lp(dispatch_on):
    from compass_harness.traffic_lp import TrafficLP

    lp = TrafficLP.__new__(TrafficLP)
    sent = []
    lp.rt = SimpleNamespace(now=5.0, table=SimpleNamespace(lookahead=lambda ch: 0.5))
    lp.http, lp.also, lp.seed, lp.jitter_median, lp.ingress = "h", (), None, 0, None
    lp.dispatch, lp.workers = (Dispatch(TERMS) if dispatch_on else None), 2
    lp._bodies, lp._arrivals, lp.open = {}, {}, {}
    seqs = iter(range(100))

    def stamp(at=None):
        return (lp.rt.now + 0.5 if at is None else at), next(seqs)

    lp._stamp = stamp
    lp._pub = SimpleNamespace(send_pyobj=sent.append)
    return lp, sent


def test_without_dispatch_one_instants_sends_are_stamped_together():
    lp, sent = _lp(False)
    lp._unstamped = [(("p", "b", 0), ("k2",)), (("p", "a", 0), ("k1",))]
    lp._stamp_sends()
    assert [(s[0], s[1]) for s in sent] == [(("k1",), 5.5), (("k2",), 5.5)]
    assert lp._unsized() == []  # no body size is waited for


def test_with_dispatch_each_send_arrives_after_its_build_past_the_lookahead():
    lp, sent = _lp(True)
    lp._unstamped = [(("p", "b", 0), ("k2",)), (("p", "a", 0), ("k1",))]
    assert lp._unsized() == [("k2",), ("k1",)]  # the hold waits for both sizes
    lp._bodies = {("k1",): 1_000_000, ("k2",): 3_000_000}
    lp._stamp_sends()
    # credit order = rank order (no seed): k1 (conversation a) on worker 0, k2 (b) on worker 1
    assert [(s[0], round(s[1], 6)) for s in sent] == [(("k1",), 5.51), (("k2",), 5.531)]
    assert lp._arrivals == {("k1",): pytest.approx(5.51), ("k2",): pytest.approx(5.531)}
