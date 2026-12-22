# SPDX-License-Identifier: MIT
"""The step linear law over the step roofline (`bound --law`): each step the
gate prices, priced by both, the law's price over the roofline's per phase,
the lowest ratio named with its step, and the margin, 1 less the lowest, 0
where no step is below; a step either refuses counted by its reason. The law
is the one the store holds at the record's key, the newest fit there, priced
as a simulated run builds it; it is reported, not gated.
"""

import dataclasses
import json
from types import SimpleNamespace

import platforms
import pytest
from test_artifact_invalidation import BASE, STANZA
from test_backend_step_linear import law
from test_backend_step_roofline import MACHINE, ROOFLINE, STACK
from test_validate_bound import LINES, graph, record

from atom.compass.artifacts import (
    ArtifactStore,
    GateState,
    Key,
    Kind,
    Topology,
    keyed_platform,
    machine_platform,
    member_name,
)
from atom.compass.backends import (
    BatchView,
    Coefficients,
    RequestShape,
    StepLinearBackend,
    StepLinearLaw,
    StepStubBackend,
)
from atom.compass.backends.provenance import Refusal
from atom.compass.backends.step_roofline import StepRooflineBackend
from atom.compass.fit.publish import RANK
from atom.compass.validate import bound
from compass.cost.features import GRAPHS
from compass.cost.records import source_root

ROOF = StepRooflineBackend(MACHINE, STACK)
#: The engine config the record ran under, as its key states it.
ENGINE = {"tensor_parallel_size": 1, "kv_cache_dtype": "bf16", "ladder": [1, 2]}
ATOM = "a7" * 32
MODEL = "sha256:" + "c0" * 32


def roofline_s(rec, step):
    """The step roofline's price of `rec`'s rank-0 step `step`."""
    views = {name: view for name, view, _ in bound.steps(rec)}
    return ROOF.price(views[f"{rec} dp0 step {step}"]).target_seconds


def test_each_step_the_gate_prices_is_priced_by_both_per_phase(tmp_path):
    rec = str(record(tmp_path))
    stub = StepStubBackend(Coefficients.constant(1.0, 1.0))

    r = bound.law([rec], ROOF, {rec: stub})

    # The gate's four steps: a decode at rung 2, a prefill, a mixed step and a
    # DP step; the dummy run is not priced.
    assert (r["steps"], r["steps_refused"], r["refused"]) == (4, 0, {})
    phases = r["law_over_roofline"]
    assert {p: (q["steps"], q["below"]) for p, q in phases.items()} == {
        "decode": (2, 0),
        "prefill": (1, 0),
        "mixed": (1, 0),
    }
    assert phases["prefill"]["median"] == pytest.approx(1.0 / roofline_s(rec, 1))
    # A mixed step pays both intercepts.
    assert phases["mixed"]["max"] == pytest.approx(2.0 / roofline_s(rec, 2))
    ratios = {s: (2.0 if s == 2 else 1.0) / roofline_s(rec, s) for s in (0, 1, 2, 4)}
    least = min(ratios, key=ratios.get)
    assert r["lowest"]["step"] == f"{rec} dp0 step {least}"
    assert r["lowest"]["ratio"] == pytest.approx(ratios[least])
    assert r["margin"] == 0.0


def test_a_law_pricing_one_step_under_the_roofline_is_named_with_that_step(tmp_path):
    rec = str(record(tmp_path))
    # The prefill at a microsecond, far under its roofline; every other step a second.
    stub = StepStubBackend(Coefficients.constant(1e-6, 1.0))

    r = bound.law([rec], ROOF, {rec: stub})

    ratio = 1e-6 / roofline_s(rec, 1)
    assert ratio < 1
    assert r["lowest"] == {
        "step": f"{rec} dp0 step 1",
        "phase": "prefill",
        "ratio": pytest.approx(ratio),
        "law_s": pytest.approx(1e-6),
        "roofline_s": pytest.approx(roofline_s(rec, 1)),
    }
    assert r["margin"] == pytest.approx(1 - ratio)
    below = {p: q["below"] for p, q in r["law_over_roofline"].items()}
    assert below == {"decode": 0, "prefill": 1, "mixed": 0}
    shown = bound.law_text(r)
    assert f"margin {1 - ratio:.3f}; lowest {ratio:.3f}: {rec} dp0 step 1" in shown
    assert "reported, not gated" in shown


def test_a_step_either_backend_refuses_is_counted_by_its_reason(tmp_path):
    # An MTP record: its prefill states no target window, and its mixed step,
    # which the roofline prices, the step linear law refuses.
    target = {"d_target_ns": 4 * 10**8}
    rec = str(record(tmp_path, [LINES[0] | target, LINES[1], LINES[2] | target]))

    r = bound.law([rec], ROOF, {rec: StepLinearBackend(StepLinearLaw(law()))})

    assert (r["steps"], r["steps_refused"]) == (1, 2)
    assert r["refused"][str(Refusal(bound.SOURCE, bound.UNSPLIT))] == 1
    [mixing] = [k for k in r["refused"] if "mixing prefill and decode" in k]
    assert r["refused"][mixing] == 1
    assert f"refused 1 steps: {mixing}" in bound.law_text(r)


def publish(store, engine, params, at="2026-12-01T00:00:00+00:00", **key):
    """`params` handed off as a step linear law in `store` at the record's
    key, `engine` its engine config, produced `at`, with `key` over it."""
    key = {
        "model": MODEL,
        "engine_config": json.dumps(engine, sort_keys=True),
        "source_root": source_root(ATOM),
        "form": "history",
        "fit_src": "5eed" * 16,
        **keyed_platform(Kind.STEP_LINEAR_LAW, machine_platform(MACHINE)),
        **key,
    }
    return ArtifactStore(store).publish(
        Key.of(Kind.STEP_LINEAR_LAW, **key),
        provenance=dataclasses.replace(STANZA, produced_at=at),
        topology=Topology(),
        conditions=BASE,
        gates=GateState.of(),
        members={member_name("params", RANK, "json"): json.dumps(params).encode()},
    )


def keyed_record(path, lines=LINES, atom=ATOM, **more):
    """`record`, with the key a recording runner writes beside its steps,
    its graph sets among the engine config's fields."""
    rec = record(path, lines, **more)
    engine = ENGINE | {GRAPHS: {"architecture": "AnyForCausalLM"}}
    key = {"host_cpu": "a cpu", "atom": atom, "model": MODEL, "engine": engine}
    (rec / "steps" / "dp0.key.json").write_text(json.dumps(key))
    return str(rec)


#: What `law_at` reads of ATOM's config, as a simulated run builds the law.
CONFIG = SimpleNamespace(
    tensor_parallel_size=1,
    kv_cache_dtype="bf16",
    enable_tbo=False,
    enable_tbo_decode=False,
    enable_expert_parallel=False,
    enable_dp_attention=False,
    speculative_config=None,
    parallel_config=SimpleNamespace(data_parallel_size=1),
)


def test_the_law_is_the_newest_fit_at_the_record_s_key(tmp_path):
    rec = keyed_record(tmp_path / "rec")
    store = tmp_path / "store"
    fitted = [law(Coefficients(decode_step=s, decode_request=0.0)) for s in range(4)]
    # A refit at the record's key, older; then another ladder and another
    # ATOM source, which are other keys.
    publish(store, ENGINE, fitted[1], at="2026-12-02T00:00:00+00:00")
    publish(store, ENGINE, fitted[0], fit_src="01d0" * 16)
    publish(store, ENGINE | {"ladder": [4]}, fitted[2], fit_src="1add" * 16)
    publish(store, ENGINE, fitted[3], source_root=source_root("0" * 64))

    found = bound.law_at(ArtifactStore(store), rec, CONFIG, MACHINE)

    rows = (RequestShape(1, 300, True), RequestShape(1, 100, True))
    view = BatchView(rows, graph_rows=2)
    priced = [StepLinearBackend(StepLinearLaw(f)).price(view) for f in fitted]
    assert len({p.target_seconds for p in priced}) == 4
    assert found.price(view).target_seconds == pytest.approx(priced[1].target_seconds)


def test_a_record_with_no_law_at_its_key_is_refused_naming_it(tmp_path):
    rec = keyed_record(tmp_path / "rec", atom="0" * 64)
    publish(tmp_path / "store", ENGINE, law())

    with pytest.raises(ValueError, match="holds 0 step linear laws at its key") as e:
        bound.law_at(ArtifactStore(tmp_path / "store"), rec, CONFIG, MACHINE)

    assert f"{rec}/steps/dp0.key.json" in str(e.value)
    assert source_root("0" * 64) in str(e.value)


def test_main_reports_a_law_under_the_roofline_and_exits_as_the_gate(
    monkeypatch, tmp_path, capsys
):
    rec = keyed_record(tmp_path / "rec", LINES[1:2])
    store = tmp_path / "store"
    publish(store, ENGINE, law(Coefficients.constant(1e-6, 1.0)))
    tree = SimpleNamespace(modules=list)
    monkeypatch.setattr("atom.compass.run.modules._build", lambda *a: (CONFIG, tree))
    monkeypatch.setattr("atom.compass.run.modules.walk", lambda tree, d=None: STACK)
    monkeypatch.setattr("atom.compass.run._op_graphs", lambda *a, **kw: graph)
    platform = platforms.flags(store, ROOFLINE, tmp_path)

    bound.main(["--model", "m", *platform, "--store", str(store), "--law", rec])

    out = capsys.readouterr().out
    assert "step level: pass" in out
    assert "step linear law over step roofline: 1 steps priced by both" in out
    assert f"margin 0.998; lowest 0.002: {rec} dp0 step 0 (prefill) law 0.001 ms" in out
