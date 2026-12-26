# SPDX-License-Identifier: MIT
"""`compass run --device-time-factor prefill=F,decode=G`, the run file's
``device_time_factor``: each forward's device seconds, its drafter's too,
times the factor of its P/D side, or with no side of its kind, each scaled
term declared; a kind not named keeps its device time.

What each group defends:

* **Which factor a forward takes.** Its side's; with none, a forward with a
  prefill row, a middle chunk among them, takes the prefill factor, a DP
  dummy the prefill factor at a step its group prefills and the decode
  factor at any other, every other forward the decode factor.
* **The installed runner.** On a step linear law and host laws, each
  decode's device seconds are times 0.8 and declared under ``decode=0.8``,
  and each prefill's and each host segment as without the flag; each
  engine wraps its backend on its own P/D side.
* **The decode lead.** A prefill-decode run file's lead declares the prefill
  side's least output step times its factor; every hop is the same.
* **A what-if.** ``compass run`` states the key in run.json, a replay
  refuses it, and a bundle's run flags give the flag back as given.
"""

import json

import pytest
from test_backend_step_grid import decode, scheduler_of
from test_backend_step_linear import law
from test_decode_lead_run import STEP, _run
from test_drive_runfile import PLATFORM_AND_STORE, build, install
from test_drive_runfile_measured import published, step_linear
from test_run_step_grid import PLATFORM, deployment, host_laws_key

from compass.cost.artifacts import Kind, keyed_platform
from compass.cost.base import CostBackend, Granularity
from compass.cost.cost import CostTerm, StepCost
from compass.cost.device_time_factor import KEY, DeviceTimeFactorBackend, checked
from compass.cost.provenance import Method, Provenance, Refusal
from compass.cost.records import ARRIVALS, RUN_FILE, RUN_JSON
from compass.cost.shape import BatchView, RequestShape
from compass.engines.atom import run as compass_run
from compass.engines.atom import topology
from compass.engines.atom.drive import bundle
from compass.engines.atom.drive import run as drive_run
from compass.pricing import build_backend

FACTORS = {"prefill": 0.5, "decode": 0.25}
#: A prefill's and a decode's host segments, seconds a forward.
SECONDS = {"E": 2.0**-12, "W_pre": 2.0**-11, "W_launch": 2.0**-10, "W_post": 2.0**-9}
SAID = Provenance(Method.ESTIMATED, "fitted", "law", (Refusal("grid", "no cell"),))


class Fixed(CostBackend):
    """A step of one target term, split by its bounds, and one draft term."""

    granularity = Granularity.STEP

    def price(self, batch_view):
        target = CostTerm("t", 1.0, SAID, by_bound={"hbm": 0.25, "mfma": 0.75})
        return StepCost([target], ("eager DP dummy",), [CostTerm("d", 0.5, SAID)])

    def describe(self):
        return "fixed"


def _view(*rows, **fields):
    return BatchView(tuple(RequestShape(*r) for r in rows), **fields)


PREFILL, DECODE = (8, 8, False), (1, 9, True)
VIEWS = {
    "prefill": (_view(PREFILL), None, "prefill"),
    "middle": (_view(PREFILL, produces_output=False), None, "prefill"),
    "mixed": (_view(PREFILL, DECODE), None, "prefill"),
    "decode": (_view(DECODE), None, "decode"),
    # A dummy goes by its group's step, not by its own row.
    "dummy-at-prefill": (
        _view(DECODE, dp_dummy=True, group_prefills=True),
        None,
        "prefill",
    ),
    "dummy-at-decode": (_view(PREFILL, dp_dummy=True), None, "decode"),
    "prefill-side": (_view(DECODE), "P", "prefill"),
    "decode-side": (_view(PREFILL), "D", "decode"),
}


@pytest.mark.parametrize("view, side, kind", VIEWS.values(), ids=VIEWS)
def test_a_forward_takes_its_side_s_factor_or_its_kind_s_each_term_declared(
    view, side, kind
):
    cost = DeviceTimeFactorBackend(Fixed(), FACTORS, side).price(view)

    f = FACTORS[kind]
    assert [t.seconds for t in (*cost.terms, *cost.draft_terms)] == [f, f / 2]
    assert cost.terms[0].by_bound == {"hbm": f / 4, "mfma": 3 * f / 4}
    assert cost.treatments == ("eager DP dummy",)
    note = f"device seconds times {kind}={f:g}, a {KEY} what-if"
    for t in (*cost.terms, *cost.draft_terms):
        assert t.provenance.method is Method.DECLARED and t.refusals == SAID.refusals
        assert t.provenance.note == note
    # A kind the key does not name keeps its device time.
    other = {k: v for k, v in FACTORS.items() if k != kind}
    unnamed = DeviceTimeFactorBackend(Fixed(), other, side)
    assert unnamed.price(view) == Fixed().price(view)


# --- the installed runner ------------------------------------------------------

#: A forward of each kind, as ATOM's scheduler builds it, inside the law's hull.
BATCHES = {
    "prefill": lambda: scheduler_of([20, 10]).schedule()[0],
    "decode": lambda: decode([300, 100]),
}


def _priced(tmp_path, r) -> tuple:
    """The flags naming `law()` and host laws pricing each host segment of a
    prefill and a decode at `SECONDS`, both published in the store."""
    key = compass_run.host_key(r.config) | keyed_platform(Kind.HOST_LAWS, PLATFORM)
    laws = {k: {s: [v, 0.0, 0.0] for s, v in SECONDS.items()} for k in BATCHES}
    params = {"key": key, "laws": laws}
    host = published(tmp_path, r, Kind.HOST_LAWS, host_laws_key(r), params)
    linear = step_linear(tmp_path, r)
    return "--step-linear", linear.key.token(), "--host-laws", host.key.token()


@pytest.mark.parametrize("kind", BATCHES)
def test_an_installed_runner_scales_each_decode_s_device_seconds_alone(
    tmp_path, monkeypatch, kind
):
    flags = _priced(tmp_path, deployment(tmp_path))
    got = []
    for factor in ((), ("--device-time-factor", "decode=0.8")):
        r = deployment(tmp_path)
        install(tmp_path, monkeypatch, build(tmp_path, *flags, *factor), r)
        r.forward(BATCHES[kind]())
        got.append((r._priced.seconds_by_method(), dict(r.compass_host.segments)))
    (without, host), (under, host_under) = got

    assert host_under == host and all(host[s] > 0 for s in SECONDS)
    if kind == "prefill":
        assert under == without
    else:
        [(method, seconds)] = without.items()
        assert method[0] is Method.ESTIMATED and seconds > 0
        assert under == {(Method.DECLARED, False): pytest.approx(0.8 * seconds)}


@pytest.mark.parametrize(
    "role, side", [("kv_producer", "P"), ("kv_consumer", "D"), (None, None)]
)
def test_each_engine_wraps_its_backend_on_its_own_side(tmp_path, role, side):
    kv = {"kv_connector": "compass", "kv_role": role} if role else {}
    config = deployment(tmp_path, kv_transfer_config=kv).config
    run = {"step_linear": law(), KEY: {"decode": 0.8}}

    built = build_backend(run, compass_run.deployment(run, config, None))

    assert type(built) is DeviceTimeFactorBackend and built.side == side


# --- the decode lead -----------------------------------------------------------

LEAD = ("frontend-P->engine-P:request#dp1", "engine-P->frontend-P:finish#dp1")


@pytest.mark.parametrize(
    "factors, step", [({"prefill": 0.5}, STEP / 2), ({"decode": 0.5}, STEP)]
)
def test_the_decode_lead_declares_the_prefill_side_s_least_step_times_its_factor(
    factors, step
):
    assert topology.least_output_step(_run(**{KEY: factors})) == pytest.approx(step)
    table = compass_run.channel_table(_run(**{KEY: factors}))
    assert table.reaction_delay(*LEAD) == pytest.approx(step)
    # Without the lead, every hop is the same with the key as without it.
    off = {topology.DECODE_LEAD: False}
    plain, scaled = (
        compass_run.channel_table(_run(**off, **k)) for k in ({}, {KEY: factors})
    )
    assert scaled._channels == plain._channels


# --- a what-if -----------------------------------------------------------------


def test_a_factor_past_a_float_is_refused_by_name():
    with pytest.raises(ValueError, match=f"{KEY} prefill=10+: a factor is a number"):
        checked({"prefill": 10**400})


def test_compass_run_states_the_key_in_run_json(tmp_path):
    run = build(
        tmp_path, "--step-roofline", "--device-time-factor", "decode=0.8,prefill=0.5"
    )
    (tmp_path / RUN_JSON).write_text("{}")
    (tmp_path / RUN_FILE).write_text(json.dumps(run))

    drive_run.write_grading(tmp_path, None)

    stated = {KEY: {"prefill": 0.5, "decode": 0.8}}
    assert json.loads((tmp_path / RUN_JSON).read_text())["what_if"] == stated
    assert KEY in compass_run.what_if_refusal(run)


def test_a_replay_refuses_the_key(tmp_path, monkeypatch):
    """A replay ends each step where the real one did, whatever its device time."""
    record = tmp_path / "record"
    record.mkdir()
    (record / ARRIVALS).write_text(json.dumps({"sent_ns": [0]}))
    step = {"named": [], "batch": [], "t_enter_ns": 1, "t_exit_ns": 2}
    (record / "dp0.jsonl").write_text(json.dumps(step) + "\n")
    r = deployment(tmp_path)
    run = build(tmp_path, "--step-roofline", "--device-time-factor", "decode=0.8")
    with pytest.raises(ValueError, match=f"this one also has {KEY}"):
        install(tmp_path, monkeypatch, run | {"replay": str(record)}, r)


def test_a_bundle_s_run_flags_give_the_flag_back_as_given():
    """`compass run --export` writes its run flags back, and its replay parses
    them with `compass run`'s parser, the store given apart."""
    parser, given = drive_run._parser(), PLATFORM_AND_STORE
    factor = ["--device-time-factor", "decode=0.8"]
    args = parser.parse_args([*given, "--step-roofline", *factor])

    words = bundle._run_flags(parser, args, lambda dest, value: value)

    assert parser.parse_args([*words, *given[-2:]]).device_time_factor == "decode=0.8"
