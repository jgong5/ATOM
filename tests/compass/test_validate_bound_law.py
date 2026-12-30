# SPDX-License-Identifier: MIT
"""The step linear law over the step roofline (`bound --law`): each step the
gate prices, priced by both, the law's price over the roofline's per phase,
the lowest ratio named with its step, and the margin, 1 less the lowest, 0
where no step is below; a step either refuses counted by its reason. The law
is the one the store holds at the record's key, the newest fit there, priced
as a simulated run builds it; it is reported, not gated. A data-parallel
step's view states the group's fields a fit's sample of it states, so a law
reading them prices it.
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

from compass.cost.artifacts import (
    ArtifactStore,
    GateState,
    Key,
    Kind,
    Topology,
    keyed_platform,
    machine_platform,
    member_name,
)
from compass.cost.features import GRAPHS
from compass.cost.provenance import Refusal
from compass.cost.records import source_root
from compass.cost.shape import DUTY_TAU
from compass.engines.atom.validate import bound
from compass.pricing import (
    BatchView,
    Coefficients,
    RequestShape,
    StepLinearBackend,
    StepLinearLaw,
    StepStubBackend,
)
from compass.pricing.roofline.step_roofline import StepRooflineBackend
from compass.pricing.step.fit.publish import RANK
from compass.pricing.step.step_labels import label_run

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


#: Two ranks' prefill steps: entry and exit in seconds, then each rank's rows,
#: None for a dummy run.
DP_STEPS = [
    (0.0, 0.2, [[4000, 4000, False]], [[300, 300, False]]),
    (0.25, 0.4, [[2000, 6000, False]], None),
    (1.0, 1.1, [[500, 6500, False]], [[1200, 1500, False]]),
    (1.15, 1.3, [[64, 64, False]], [[900, 2400, False]]),
]


def dp_record(path, ranks=2):
    """`DP_STEPS` as a recording runner writes them: rank 1 runs a dummy at
    step 1, rank 0 finishes a prompt at step 2 and the group runs step 3
    eagerly; each line states ATOM's `moe_tokens`, the dummy's row left out.
    With `ranks` 1, rank 0's lines on one rank, without `moe_rows`."""
    for r in range(ranks):
        lines = []
        for step, (enter, exit_, *rows) in enumerate(DP_STEPS):
            own, (t0, t1) = rows[r] or [[1, 1, False]], (enter * 1e9, exit_ * 1e9)
            line = {
                "dp_rank": r,
                "is_dummy_run": rows[r] is None,
                "rows": own,
                "rung": None,
                "batch": [[100 * step + r, q, c] for q, c, _ in rows[r] or ()],
                "named": [200] if (r, step) == (0, 2) else [],
                "group_needs_eager": step == 3,
                "t_enter_ns": int(t0),
                "t_launch_ns": [int(t0)] * 2,
                "t_recv_ns": [int(t0)] * 2,
                "t_exit_ns": int(t1),
                "d_busy_ns": int(t1 - t0),
            }
            if ranks > 1:
                line["moe_rows"] = sum(x[0][0] if x else 1 for x in rows)
                line["moe_tokens"] = sum(x[0][0] for x in rows if x)
            lines.append(line)
        record(path, lines, rank=r)
    return path


#: The group's fields of a step's view.
GROUP = (
    "moe_tokens",
    "group_dummies",
    "group_max_tokens",
    "group_needs_eager",
    "group_tail",
    "group_prefills",
    "group_decodes",
    "prefill_duty",
)


def group(view):
    return {f: getattr(view, f) for f in GROUP}


def test_a_dp_step_states_the_group_fields_a_fit_s_sample_of_it_does(tmp_path):
    rec = dp_record(tmp_path / "dp")
    sampled = {
        (f"dp{s.rank}", s.step): group(s.view)
        for samples, _ in label_run(sorted((rec / "steps").glob("dp*.jsonl")))
        for s in samples
    }

    views = {(n.split()[-3], int(n.split()[-1])): v for n, v, _ in bound.steps(rec)}
    got = {at: group(v) for at, v in views.items()}

    assert got == sampled
    # The stated count leaves the dummy's row out: that step's dummies are empty.
    assert got["dp0", 1]["moe_tokens"] == 2000
    assert [at for at, v in views.items() if v.empty_dummies] == [("dp0", 1)]
    # The fixture moves each field: a dummy, a peak above a rank's own tokens,
    # a tail, an eager step and a duty within 0 and 1.
    assert got["dp0", 1]["group_dummies"] == 1
    assert got["dp1", 0]["group_max_tokens"] == 4000
    assert got["dp1", 2]["group_tail"] and got["dp1", 3]["group_needs_eager"]
    assert 0 < got["dp0", 3]["prefill_duty"] < 1
    # On one rank a step states none of them but its line's group_needs_eager.
    one = dp_record(tmp_path / "one", ranks=1)
    for _, v, _ in bound.steps(one):
        assert group(v) | {"group_needs_eager": False} == group(BatchView(v.requests))


def test_a_dp_prefill_beside_a_decoding_rank_states_that_it_does(tmp_path, monkeypatch):
    idle, prompt, token = None, [[300, 300, False]], [[1, 301, True]]
    steps = [(0.0, 0.1, prompt, token), (0.2, 0.3, prompt, prompt)]
    steps += [(0.4, 0.5, token, token), (0.6, 0.7, prompt, idle)]
    steps += [(0.8, 0.9, prompt, prompt + token)]  # its decode row beside a prefill
    monkeypatch.setattr(f"{__name__}.DP_STEPS", steps)

    views = {n.split()[-1]: v for n, v, _ in bound.steps(dp_record(tmp_path))}

    assert [at for at, v in views.items() if v.group_decodes] == ["0"]


def dp_law(columns):
    """A law whose prefill vector adds `columns` to its base four:
    `cold_peer_rows` reads a data-parallel step's `prefill_duty`, `padding`
    its `group_max_tokens`."""
    fitted = law()
    prefill = fitted["prefill"]
    prefill["coefficients"] |= dict.fromkeys(columns, 1e-6)
    prefill["hull"] = {"facets": [[-1.0] + [0.0] * (len(prefill["coefficients"]) - 1)]}
    if "cold_peer_rows" in columns:
        prefill["duty_tau"] = DUTY_TAU
    if "padding" in columns:
        prefill["buckets"] = [8192]
    return fitted


@pytest.mark.parametrize(
    "columns", [("cold_peer_rows",), ("padding",), ("cold_peer_rows", "padding")]
)
def test_a_dp_law_reading_the_group_s_fields_prices_every_step(tmp_path, columns):
    rec = str(dp_record(tmp_path))
    backend = StepLinearBackend(StepLinearLaw(dp_law(columns)), dp=2)

    r = bound.law([rec], ROOF, {rec: backend})

    # Every forward but rank 1's dummy, none refused for a field it lacks.
    assert (r["steps"], r["steps_refused"], r["refused"]) == (7, 0, {})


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
    graphs = {"architecture": "AnyForCausalLM", "token": {"prefill": [], "decode": []}}
    engine = ENGINE | {GRAPHS: graphs}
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
    monkeypatch.setattr(
        "compass.engines.atom.run.modules._build", lambda *a: (CONFIG, tree)
    )
    monkeypatch.setattr(
        "compass.engines.atom.run.modules.walk", lambda tree, d=None: STACK
    )
    monkeypatch.setattr("compass.engines.atom.run._op_graphs", lambda *a, **kw: graph)
    platform = platforms.flags(store, ROOFLINE, tmp_path)

    bound.main(["--model", "m", *platform, "--store", str(store), "--law", rec])

    out = capsys.readouterr().out
    assert "step level: pass" in out
    assert "step linear law over step roofline: 1 steps priced by both" in out
    assert f"margin 0.998; lowest 0.002: {rec} dp0 step 0 (prefill) law 0.001 ms" in out
