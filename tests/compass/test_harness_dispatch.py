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
    lp._unstamped = [((1, "profiling", "b", 0, ""), ("k2",)), ((1, "profiling", "a", 0, ""), ("k1",))]
    lp._stamp_sends()
    assert [(s[0], s[1]) for s in sent] == [(("k1",), 5.5), (("k2",), 5.5)]
    assert lp._unsized() == []  # no body size is waited for


def test_with_dispatch_each_send_arrives_after_its_build_past_the_lookahead():
    lp, sent = _lp(True)
    lp._unstamped = [((1, "profiling", "b", 0, ""), ("k2",)), ((1, "profiling", "a", 0, ""), ("k1",))]
    assert lp._unsized() == [("k2",), ("k1",)]  # the hold waits for both sizes
    lp._bodies = {("k1",): 1_000_000, ("k2",): 3_000_000}
    lp._stamp_sends()
    # credit order = rank order (no seed): k1 (conversation a) on worker 0, k2 (b) on worker 1
    assert [(s[0], round(s[1], 6)) for s in sent] == [(("k1",), 5.51), (("k2",), 5.531)]
    assert lp._arrivals == {("k1",): pytest.approx(5.51), ("k2",): pytest.approx(5.531)}


# ---- router_s is charged once: the HTTP lookahead, with the ingress and the dispatch on top (#3720 item 56) ----

ROUTER_S, ADMISSION_S = 0.0015, 2.0**-14
ING = {"fixed_s": 0.0, "per_byte_s": 3.5e-9, "workers": 64, "router_per_byte_s": 0.0}


def _pd_lp(with_ingress):
    from atom.compass.clock.channels import prefill_decode_table
    from atom.compass.ingress import Ingress

    table = prefill_decode_table(admission_s=ADMISSION_S, ipc_s=1e-4, stream_s=1e-4, router_s=ROUTER_S, kv_write_req_s=1e-4)
    lp, sent = _lp(True)
    lp.http = "traffic->frontend-P:http"
    lp.rt = SimpleNamespace(now=5.0, table=table)
    lp.ingress = Ingress(ING, table.lookahead(lp.http)) if with_ingress else None
    return lp, sent, table


def test_the_http_lookahead_is_admission_plus_router_s_once():
    _, _, table = _pd_lp(False)
    assert table.lookahead("traffic->frontend-P:http") == pytest.approx(ADMISSION_S + ROUTER_S)


def test_behind_the_ingress_a_dispatched_request_takes_router_s_once():
    # one cold 1 MB request: build 10 ms (TERMS), then the HTTP lookahead (admission + router_s, once), then the
    # ingress's per-byte store-and-forward (fixed 0: the lookahead holds the hop's fixed part); the client's record
    # starts at the ingress, past the lookahead
    lp, sent, _ = _pd_lp(True)
    lp._unstamped = [((1, "profiling", "a", 0, ""), ("k1",))]
    lp._bodies = {("k1",): 1_000_000}
    lp._stamp_sends()
    (key, arrival, seq, *more) = sent[0]
    named = dict(zip(more[::2], more[1::2]))
    build, hop = 0.010, ADMISSION_S + ROUTER_S
    assert arrival == pytest.approx(5.0 + build + hop + 3.5e-9 * 1_000_000, abs=1e-12)
    assert named["start"] == pytest.approx(5.0 + build + hop, abs=1e-12)
    assert arrival - named["start"] == pytest.approx(0.0035, abs=1e-12)  # no second router_s, no fixed part


def test_without_the_ingress_a_dispatched_request_arrives_past_the_lookahead_once():
    lp, sent, _ = _pd_lp(False)
    lp._unstamped = [((1, "profiling", "a", 0, ""), ("k1",))]
    lp._bodies = {("k1",): 1_000_000}
    lp._stamp_sends()
    assert sent[0][1] == pytest.approx(5.0 + 0.010 + ADMISSION_S + ROUTER_S, abs=1e-12)


def test_state_ingress_adds_the_term_and_nothing_else(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts/compass/state_ingress.py"
    spec = importlib.util.spec_from_file_location("state_ingress", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    params, report = {"hops": {"router_s": ROUTER_S}, "admit": [0.0, 0.0, 0.0]}, {"hops": {}}
    p2, r2 = mod.with_ingress(params, report, {"ingress": {**ING, "bytes": [1, 2]}, "report": {"rows": 3}}, "f.json")
    assert p2 == {**params, "ingress": {**ING, "bytes": [1, 2]}} and params == {"hops": {"router_s": ROUTER_S}, "admit": [0.0, 0.0, 0.0]}
    assert r2["stated_ingress"] == {"file": "f.json", "ingress": {**ING, "bytes": [1, 2]}, "report": {"rows": 3}}
    with pytest.raises(ValueError):
        mod.with_ingress(p2, report, {"ingress": ING}, "f.json")  # already states one
    with pytest.raises(ValueError):
        mod.with_ingress(params, report, {"ingress": {**ING, "workers": 0}}, "f.json")  # not a term


# ---- the cold/warm key is send_rank's conversation (#3720 item 56: item 52 read the phase) ----


def _rank(conv, turn=0, phase="warmup", index=0):
    return (index, phase, conv, turn, "")


def test_dispatch_keys_a_send_by_send_ranks_conversation():
    from compass_harness.router import send_rank

    credit = SimpleNamespace(phase_index=0, phase="warmup", conversation_id="conv-7", turn_index=2, cache_bust_marker=None)
    assert dispatch.conversation_of(send_rank(credit)) == "conv-7"
    for bad in [("p", "a", 0), "k1", ("a",)]:
        with pytest.raises(ValueError, match=dispatch.ENV):
            dispatch.conversation_of(bad)


def test_with_dispatch_every_conversations_first_send_in_a_phase_is_cold():
    # One instant's three first sends of three conversations in the warmup phase: all cold (10 ms a MB), each on its
    # own worker; the next instant's second turns of the same conversations: warm (fixed 1 ms). Item 52's key (the
    # phase) built only the first cold.
    lp, sent = _lp(True)
    lp.workers = 3
    lp._unstamped = [(_rank("a"), ("k1",)), (_rank("b"), ("k2",)), (_rank("c"), ("k3",))]
    lp._bodies = {("k1",): 1_000_000, ("k2",): 1_000_000, ("k3",): 1_000_000}
    lp._stamp_sends()
    assert [round(s[1] - 5.5, 6) for s in sent] == [0.010, 0.011, 0.012]  # cold: credit gap + 10 ms each
    sent.clear()
    lp._unstamped = [(_rank("a", 1), ("k4",)), (_rank("b", 1), ("k5",)), (_rank("c", 1), ("k6",))]
    lp._bodies = {("k4",): 1_000_000, ("k5",): 1_000_000, ("k6",): 1_000_000}
    lp._stamp_sends()
    assert [round(s[1] - 5.5, 6) for s in sent] == [0.001, 0.002, 0.003]  # warm: credit gap + 1 ms each


def test_with_dispatch_a_rank_of_another_shape_is_refused():
    lp, sent = _lp(True)
    lp._unstamped = [(("p", "a", 0), ("k1",))]
    lp._bodies = {("k1",): 1_000}
    with pytest.raises(ValueError, match=dispatch.ENV):
        lp._stamp_sends()

