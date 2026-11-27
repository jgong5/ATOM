# SPDX-License-Identifier: MIT
"""FlyDSL first compiles priced under ``COMPASS_FIT_LAUNCH_STALL=1`` with
``COMPASS_FIRST_LAUNCH_KEY=flydsl_signature``: aiter's own kernel selection, run
with the device's arch and CU count stated (`flydsl_signature`), names the
FlyDSL builds a P forward makes; a host fit prices each new build per family on
its launch excess (`step_labels.signature_prices`, the host entry's
`step_labels.STALLS` on `step_labels.FLYDSL_KEY`), and a run charges each new
build of a runner, one process, once (`runner.overrides.first_compiles`).
Unset, a fit counts `pow2_prefill_tokens` as before and a run charges as before.

No device; the selection tests need aiter (the image's), and skip without it.
"""

import json
from types import SimpleNamespace

import pytest
from test_step_labels_launch_stall import _line

from atom.compass import run as compass_run
from atom.compass.backends import flydsl_signature as fs
from atom.compass.backends import step_labels
from atom.compass.backends.shape import BatchView, RequestShape
from atom.compass.fit import host as fit_host
from atom.compass.runner import overrides
from atom.compass.runner.overrides import HostDeviceRecurrence

STALLS, FLY = step_labels.STALLS, step_labels.FLYDSL_KEY
SEL = fs.Selector("gfx950", 256, "v0.1.30-101-gc2f06e016", (128, 6144), 4, 128, 8192)


def _aiter():
    try:
        import aiter.tuned_gemm  # noqa: F401
        from aiter.ops.flydsl.kernels import minimax_m3_index_score_prefill  # noqa: F401
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"aiter does not import here: {e}")


def _req(q, c, d=False):
    return RequestShape(q, c, d)


# ---- selection (aiter on CPU) ----------------------------------------------------------------------------------


def test_the_router_gemm_s_build_follows_aiter_s_tuned_rows():
    _aiter()
    sig = {m: fs.router_signature(SEL, m) for m in (1, 2, 8, 17, 55, 144, 154, 203, 214, 299, 394, 1024, 8192)}
    # M 1: a skinny row, M 1024: an asm row; no FlyDSL build.
    assert sig[1] is None and sig[1024] is None
    built = {m: s for m, s in sig.items() if s is not None}
    # cellb_diag2's eight type A forwards (M 17 .. 394) each built a new router config, all different.
    assert len({built[m] for m in (17, 55, 144, 154, 203, 214, 299, 394)}) == 8
    # M 8 (t16x32x128x6, split-K 8) and M 144 (the same tile, split-K 6): one compile key, since the param holds
    # whether split-K, not its count.
    assert built[8] == built[144]
    assert "block_m=16" in built[144] and "is_split_k=True" in built[144]


def test_the_index_scorer_s_build_follows_its_geometry():
    _aiter()
    # cellb_diag2 steps 362 and 364 (203 / 214 tokens at ctx 36.7k / 36.8k): one tile, but 287 blocks do not fill
    # the 2-page runs the plane stores and 288 do, so the store differs (contig_k): two launchers.
    odd, even = fs.index_signature(SEL, 203, 1, 36683), fs.index_signature(SEL, 214, 1, 36822)
    assert odd.endswith("_sk_w8") and even.endswith("_w8") and not even.endswith("_sk_w8")
    assert odd.replace("_sk", "") == even
    # step 175 (55 tokens at ctx 65.8k) built the odd one, which 362 then found built.
    assert fs.index_signature(SEL, 55, 1, 65847) == odd
    assert fs.index_signature(SEL, 8192, 1, 65664).startswith("m3_index_score_prefill_nvfp4e4m3_q512")


def test_a_forward_s_signatures_and_the_warmup_s():
    _aiter()
    got = fs.signatures(SEL, [_req(55, 65847)])
    assert [f for f, _ in got] == ["a16w16", "index_score_prefill"]
    assert fs.signatures(SEL, [_req(1, 900, True)]) == ()
    # M 1: no router build, the scorer's only.
    assert [f for f, _ in fs.signatures(SEL, [_req(1, 5000)])] == ["index_score_prefill"]
    assert fs.warmed(SEL) == {("a16w16", fs.router_signature(SEL, 8192))}


def test_the_stated_device_reads_last_only_while_a_lookup_runs():
    _aiter()
    import aiter.tuned_gemm as tg
    from aiter.ops.flydsl.kernels import gemm_a16w16_gfx950 as g950
    from aiter.ops.flydsl.kernels import minimax_m3_index_score_prefill as isp

    before = (tg.get_padded_m, g950.get_rocm_arch, isp._cu_count)
    with fs._stated(SEL):
        assert isp._cu_count() == 256 and g950.get_rocm_arch() == "gfx950"
        assert tg.get_padded_m(17, 128, 6144, 0) == 32 and tg.get_padded_m(300, 128, 6144, 1) == 512
    assert (tg.get_padded_m, g950.get_rocm_arch, isp._cu_count) == before


def test_a_selector_round_trips_and_refuses_other_fields():
    assert fs.Selector.of_entry(SEL.as_entry()) == SEL
    with pytest.raises(ValueError, match="selector"):
        fs.Selector.of_entry({**SEL.as_entry(), "extra": 1})
    with pytest.raises(ValueError, match="selector"):
        fs.Selector.of_entry(None)


def test_a_selector_refuses_another_aiter_or_bf16_table(monkeypatch):
    monkeypatch.delenv(fs.BF16_CONFIG_ENV, raising=False)
    monkeypatch.setattr(fs, "aiter_revision", lambda: SEL.aiter)
    SEL.check()
    monkeypatch.setattr(fs, "aiter_revision", lambda: "v0.1.31-1-gdeadbeef")
    with pytest.raises(ValueError, match="refit"):
        SEL.check()
    monkeypatch.setattr(fs, "aiter_revision", lambda: SEL.aiter)
    monkeypatch.setenv(fs.BF16_CONFIG_ENV, "/x.csv")
    with pytest.raises(ValueError, match="unset it"):
        SEL.check()


# ---- the fit -----------------------------------------------------------------------------------------------------


def _fake_signatures(selector, requests):
    """A stand-in selection: the router family keyed on tokens // 100, the scorer on ctx // 10000."""
    rs = [r for r in requests if not r.decode]
    if not rs:
        return ()
    m = sum(r.query_tokens for r in requests)
    return (("a16w16", f"r{m // 100}"), ("index_score_prefill", f"i{max(r.context_tokens for r in rs) // 10000}"))


def _lines(ms):
    """Prefill lines of 20 ms launches, those at `ms` (index: (tokens, ctx, launch ms)) as given; else 50 tokens
    at ctx 5000 (keys r0 / i0)."""
    out = []
    for i in range(40):
        q, c, w = ms.get(i, (50, 5000, 20))
        out.append(_line(i, 0, w, rows=((q, c, False),), flags=()))
    return out


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(fs, "signatures", _fake_signatures)
    monkeypatch.setattr(fs, "warmed", lambda selector: frozenset({("a16w16", "r81")}))


LAWS = {"prefill": {"W_launch": [0.02, 0.0, 0.0]}, "middle": {"W_launch": [0.02, 0.0, 0.0]}}


def test_first_compiles_are_priced_per_family_on_their_launch_excess(fake):
    # Line 0 builds r0 and i0 (both new). Router-only builds at 3, 5, 7, 9, 11 (r2..r6, ctx 5000), scorer-only at
    # 13..21 (ctx 20000.. 60000 at 50 tokens), a 1.5 s full compile at 23 (r9), and M 8192 (r81, warmed) at 25.
    ms = {0: (50, 5000, 220)}
    for j, i in enumerate((3, 5, 7, 9, 11)):
        ms[i] = (200 + 100 * j, 5000, 80 + j)  # excess 60..64 ms
    for j, i in enumerate((13, 15, 17, 19, 21)):
        ms[i] = (50, 20000 + 10000 * j, 120 + 10 * j)  # excess 100..140 ms
    ms[23] = (950, 5000, 1520)
    ms[25] = (8150, 8150, 20)
    got = step_labels.signature_prices([[_lines(ms)]], SEL, LAWS)
    assert set(got) == {"replay"}
    p = got["replay"]
    assert p["forwards"] == 40
    assert [r["step"] for r in p["rows"]] == [0, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21]
    assert [r["step"] for r in p["full_compiles"]] == [23]
    assert p["single"] == {"a16w16": 5, "index_score_prefill": 5} and not p["shared"]
    assert p["first_s"]["a16w16"] == pytest.approx(0.062)
    assert p["first_s"]["index_score_prefill"] == pytest.approx(0.120)
    entry = step_labels.signature_entry(got, SEL)
    assert entry == {"replay": {"first_s": p["first_s"], "key": FLY, "selector": SEL.as_entry()}}
    assert step_labels.stall_entry_ok(entry)
    # Fewer than MIN_FAMILY_EVENTS single builds in a family: one shared first_s, the median over both families'.
    few = {i: v for i, v in ms.items() if i not in (5, 7)}
    shared = step_labels.signature_prices([[_lines(few)]], SEL, LAWS)["replay"]
    assert shared["shared"] and shared["first_s"]["a16w16"] == shared["first_s"]["index_score_prefill"]
    assert shared["first_s"]["a16w16"] == pytest.approx(0.105)  # median of 60, 63, 64, 100 .. 140 ms
    # Decodes only: no first compile, no entry.
    decodes = [_line(i, 0, 900, rows=((1, 900, True),), flags=()) for i in range(3)]
    assert step_labels.signature_prices([[decodes]], SEL, LAWS) == {}


def _record(tmp_path, lines):
    steps = tmp_path / "rec" / "steps"
    steps.mkdir(parents=True)
    (steps / "dp0.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return tmp_path / "rec"


@pytest.mark.parametrize("key", [None, "pow2_prefill_tokens", FLY])
def test_a_host_fit_counts_the_named_key(tmp_path, monkeypatch, fake, key):
    lines = _lines({0: (50, 5000, 220), 3: (300, 5000, 90)})
    record = _record(tmp_path, lines)
    fitted = {"laws": LAWS}
    monkeypatch.setattr(fit_host, "fit_host", lambda samples: (dict(fitted), {"unfitted": {}}))
    monkeypatch.setattr(fit_host.publish, "runs", lambda samples: {})
    monkeypatch.setattr(fs, "of_records", lambda records: SEL)
    monkeypatch.setenv(step_labels.STALL_ENV, "1")
    if key is None:
        monkeypatch.delenv(step_labels.KEY_ENV, raising=False)
    else:
        monkeypatch.setenv(step_labels.KEY_ENV, key)
    host, report = fit_host.host_laws([], records=[record])
    if key == FLY:
        prices = step_labels.signature_prices([[lines]], SEL, LAWS)
        assert report[STALLS] == prices and host[STALLS] == step_labels.signature_entry(prices, SEL)
    else:
        prices = step_labels.stall_prices([[lines]])
        assert report[STALLS] == prices and host[STALLS] == step_labels.stall_entry(prices)
    monkeypatch.setenv(step_labels.KEY_ENV, "exact_tokens")
    with pytest.raises(ValueError, match=step_labels.KEY_ENV):
        fit_host.host_laws([], records=[record])


def test_the_selector_is_read_off_the_records(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    sparse = {"sparse_num_index_heads": 4, "sparse_block_size": 128}
    text = {"hidden_size": 6144, "num_local_experts": 128, "sparse_attention_config": sparse}
    (model / "config.json").write_text(json.dumps({"text_config": text}))
    rec = tmp_path / "rec"
    rec.mkdir()
    run = {
        "argv": ["--model", str(model), "--index-cache-dtype", "nvfp4"],
        "device": [{"arch": "gfx950"}] * 4,
        "stack": {"aiter": "c2f06e016"},
        "host_key": {"engine": {"tensor_parallel_size": 1}},
    }
    (rec / "run.json").write_text(json.dumps(run))
    (rec / "server.log").write_text("x\n[atom] Using 2 seq(s) with length 4096 for warmup.\n")
    monkeypatch.setattr(fs, "aiter_revision", lambda: SEL.aiter)
    assert fs.of_records([rec]) == SEL
    monkeypatch.setattr(fs, "aiter_revision", lambda: "v0.1.31-1-gdeadbeef")
    with pytest.raises(ValueError, match="aiter"):
        fs.of_records([rec])
    monkeypatch.setattr(fs, "aiter_revision", lambda: SEL.aiter)
    (rec / "run.json").write_text(json.dumps({**run, "argv": ["--model", str(model)]}))
    with pytest.raises(ValueError, match="NVFP4"):
        fs.of_records([rec])


# ---- the run -----------------------------------------------------------------------------------------------------

ENTRY = {"replay": {"first_s": {"a16w16": 0.07, "index_score_prefill": 0.25}, "key": FLY, "selector": SEL.as_entry()}}


def test_a_run_file_takes_a_flydsl_entry_and_refuses_a_mismatch(monkeypatch):
    laws = {"prefill": {"W_launch": [1e-3, 0, 0]}}
    monkeypatch.setattr(fs.Selector, "check", lambda self: None)
    monkeypatch.delenv(step_labels.KEY_ENV, raising=False)
    compass_run._check_host("run.json", {"laws": laws, STALLS: ENTRY})
    monkeypatch.setenv(step_labels.KEY_ENV, FLY)
    compass_run._check_host("run.json", {"laws": laws, STALLS: ENTRY})
    # The run asks for the other key: refused.
    monkeypatch.setenv(step_labels.KEY_ENV, step_labels.FIRST_LAUNCH_KEY)
    with pytest.raises(ValueError, match="refit them"):
        compass_run._check_host("run.json", {"laws": laws, STALLS: ENTRY})
    pow2 = {"replay": {"first_s": 0.1, "key": step_labels.FIRST_LAUNCH_KEY}}
    monkeypatch.setenv(step_labels.KEY_ENV, FLY)
    with pytest.raises(ValueError, match="refit them"):
        compass_run._check_host("run.json", {"laws": laws, STALLS: pow2})
    monkeypatch.delenv(step_labels.KEY_ENV)
    for bad in (
        {"replay": {**ENTRY["replay"], "first_s": {"a16w16": 0.07}}},
        {"replay": {**ENTRY["replay"], "first_s": {"a16w16": -1.0, "index_score_prefill": 0.2}}},
        {"replay": {**ENTRY["replay"], "first_s": 0.1}},
        {"replay": {k: v for k, v in ENTRY["replay"].items() if k != "selector"}},
        {"replay": {**ENTRY["replay"], "selector": {"gfx": "gfx950"}}},
        {**ENTRY, "eager_body": {"first_s": 0.1, "key": step_labels.FIRST_LAUNCH_KEY}},
    ):
        with pytest.raises(ValueError, match=STALLS):
            compass_run._check_host("run.json", {"laws": laws, STALLS: bad})
    # The selector's own check refuses (another aiter) where the stalls are charged, not in every instance that
    # reads the run file (a decode instance's env names its own bf16 table).
    def no(self):
        raise ValueError("another aiter")

    monkeypatch.setattr(fs.Selector, "check", no)
    compass_run._check_host("run.json", {"laws": laws, STALLS: ENTRY})
    with pytest.raises(ValueError, match="another aiter"):
        compass_run._check_first_compiles(ENTRY)
    compass_run._check_first_compiles({"replay": {"first_s": 0.1, "key": step_labels.FIRST_LAUNCH_KEY}})


def _view(q=50, c=5000, prefill=True, dummy=False):
    return BatchView((RequestShape(q, c, not prefill),), dp_dummy=dummy)


def _charges(runner_):
    host = HostDeviceRecurrence({}, (), lambda: 0.0, stalls=ENTRY)
    views = [
        _view(50, 5000),  # r0 and i0: both new
        _view(60, 5000),  # r0, i0 again: none
        _view(250, 5000),  # r2
        _view(250, 25000),  # i2
        _view(8150, 8150),  # r81: the warmup built it
        _view(450, 45000, prefill=False),  # a decode
        _view(450, 45000, dummy=True),  # a DP dummy
        _view(450, 45000),  # r4 and i4
    ]
    return [round(overrides.launch_stall(runner_, v, host), 9) for v in views]


def test_a_runner_charges_each_new_build_once(fake):
    r = SimpleNamespace()
    assert _charges(r) == [0.32, 0.0, 0.07, 0.25, 0.0, 0.0, 0.0, 0.32]
    assert _charges(r) == [0.0] * 8
    # Another process (another stage, another deployment) builds its own.
    assert _charges(SimpleNamespace()) == [0.32, 0.0, 0.07, 0.25, 0.0, 0.0, 0.0, 0.32]
    # The pow2 key's runs are untouched by it.
    pow2 = HostDeviceRecurrence({}, (), lambda: 0.0, stalls={"replay": {"first_s": 0.3, "key": step_labels.FIRST_LAUNCH_KEY}})
    assert overrides.launch_stall(SimpleNamespace(), _view(), pow2) == 0.3


# ---- the seed: a point's history ---------------------------------------------------------------------------------


def _entered(i, q, c):
    return {"step": i, "is_dummy_run": False, "t_enter_ns": i * 10**9, "rows": [[q, c, False]]}


def test_a_seed_is_what_the_record_built_before_the_point(fake, tmp_path, monkeypatch):
    lines = [_entered(0, 50, 5000), _entered(1, 250, 25000), _entered(2, 450, 45000)]
    # Before the point at 1.5 s: lines 0 and 1, and the warmup.
    built = fs.seed(SEL, lines, int(1.5e9))
    assert built == {("a16w16", "r81"), ("a16w16", "r0"), ("index_score_prefill", "i0"), ("a16w16", "r2"), ("index_score_prefill", "i2")}
    doc = fs.seed_document(SEL, built, "rec", "c1:900", ["c8:300"])
    f = tmp_path / "seed.json"
    f.write_text(json.dumps(doc))
    assert fs.read_seed(str(f), SEL) == built
    other = fs.Selector(**{**SEL.as_entry(), "router": (128, 6144), "warm_tokens": 4096})
    with pytest.raises(ValueError, match="selected under"):
        fs.read_seed(str(f), other)
    f.write_text(json.dumps({**doc, "built": [["moe", "x"]]}))
    with pytest.raises(ValueError, match="family"):
        fs.read_seed(str(f), SEL)
    f.write_text("{")
    with pytest.raises(ValueError, match="readable"):
        fs.read_seed(str(f), SEL)


def test_a_seeded_runner_starts_from_the_seed(fake, tmp_path, monkeypatch):
    f = tmp_path / "seed.json"
    f.write_text(json.dumps(fs.seed_document(SEL, {("a16w16", "r0"), ("index_score_prefill", "i0")}, "rec", "p", [])))
    monkeypatch.setenv(fs.SEED_ENV, str(f))
    # r0 / i0 seeded: the first view charges nothing, the rest as unseeded.
    assert _charges(SimpleNamespace()) == [0.0, 0.0, 0.07, 0.25, 0.0, 0.0, 0.0, 0.32]
    monkeypatch.delenv(fs.SEED_ENV)
    assert _charges(SimpleNamespace())[0] == 0.32


def test_a_charging_runner_refuses_a_seed_from_another_selector(tmp_path, monkeypatch):
    laws = {"prefill": {"W_launch": [1e-3, 0, 0]}}
    monkeypatch.setattr(fs.Selector, "check", lambda self: None)
    monkeypatch.delenv(step_labels.KEY_ENV, raising=False)
    f = tmp_path / "seed.json"
    f.write_text(json.dumps(fs.seed_document(SEL, set(), "rec", "p", [])))
    monkeypatch.setenv(fs.SEED_ENV, str(f))
    compass_run._check_host("run.json", {"laws": laws, STALLS: ENTRY})
    compass_run._check_first_compiles(ENTRY)
    other = fs.Selector(**{**SEL.as_entry(), "router": (128, 6144), "cu_num": 304})
    f.write_text(json.dumps(fs.seed_document(other, set(), "rec", "p", [])))
    with pytest.raises(ValueError, match="selected under"):
        compass_run._check_first_compiles(ENTRY)


# ---- a pipeline's fit: what every stage pays ---------------------------------------------------------------------


def _stage_lines(spec):
    """Four stages' lines from `spec`: (tokens, ctx, own ms per stage, stage-0 launch ms) per forward; d_busy chained
    (stage k's = stage k-1's + its own), as P's PP records state it."""
    stages = [[] for _ in range(4)]
    for i, (q, c, own, w) in enumerate(spec):
        busy = 0.0
        for k in range(4):
            busy += own[k]
            line = _line(i, 0, w if k == 0 else 20, rows=((q, c, False),), flags=())
            line["d_busy_ns"] = int(busy * MS_NS)
            stages[k].append(line)
    return stages


MS_NS = 10**6


def test_a_pipeline_first_compile_is_priced_on_every_stage_s_own_time(fake):
    base = (20, 20, 20, 20)
    spec = [(50, 5000, base, 20)] * 3
    for t in (200, 300, 400, 500, 600):  # a router build on every stage alike: +60 ms each
        spec += [(t, 5000, (80, 80, 80, 80), 80)] + [(t + 10, 5000, base, 20)] * 3
    for c in (20000, 30000, 40000, 50000, 60000):  # a scorer build: stage 0 +200 ms, the others +40 ms
        spec += [(50, c, (220, 60, 60, 60), 220)] + [(50, c + 100, base, 20)] * 3
    spec += [(950, 5000, (1500, 80, 80, 80), 1520), (960, 5000, base, 20)]  # a full compile on stage 0
    spec += [(3000, 5000, (90, 90, 90, 90), 90)]  # a build no peer can baseline
    stages = _stage_lines(spec)
    got = step_labels.stage_signature_prices([stages], SEL, LAWS)
    p = got["replay"]
    # The first forward (two peers) and the 3000-token build (none) go unbaselined.
    assert len(p["rows"]) == 10 and len(p["full_compiles"]) == 1
    assert [r["step"] for r in p["unbaselined"]] == [0, len(spec) - 1]
    router = [r for r in p["rows"] if r["new"] == {"a16w16": 1}]
    assert all(r["stage_excess_s"] == pytest.approx([0.06] * 4) for r in router)
    scorer = [r for r in p["rows"] if r["new"] == {"index_score_prefill": 1}]
    assert all(r["stage_excess_s"] == pytest.approx([0.2, 0.04, 0.04, 0.04]) for r in scorer)
    assert p["first_s"] == pytest.approx({"a16w16": 0.06, "index_score_prefill": 0.08}) and not p["shared"]
    # Stage 0's launch excess alone would charge every stage stage 0's compile.
    first = step_labels.signature_prices([[stages[0]]], SEL, LAWS)["replay"]["first_s"]
    assert first["index_score_prefill"] == pytest.approx(0.2)


def test_a_host_fit_of_pipeline_records_prices_every_stage(tmp_path, monkeypatch, fake):
    spec = [(50, 5000, (20, 20, 20, 20), 20)] * 3 + [(300, 5000, (80, 80, 80, 80), 80)] + [(310, 5000, (20,) * 4, 20)] * 3
    stages = _stage_lines(spec)
    steps = tmp_path / "rec" / "steps"
    steps.mkdir(parents=True)
    for k, lines in enumerate(stages):
        name = "dp0.jsonl" if k == 0 else f"pp{k}.dp0.jsonl"
        (steps / name).write_text("".join(json.dumps(x) + "\n" for x in lines))
    record = tmp_path / "rec"
    assert [len(x) for x in step_labels.record_stages(record)] == [7] * 4
    monkeypatch.setattr(fit_host, "fit_host", lambda samples: ({"laws": LAWS}, {"unfitted": {}}))
    monkeypatch.setattr(fit_host.publish, "runs", lambda samples: {})
    monkeypatch.setattr(fs, "of_records", lambda records: SEL)
    monkeypatch.setenv(step_labels.STALL_ENV, "1")
    monkeypatch.setenv(step_labels.KEY_ENV, FLY)
    host, report = fit_host.host_laws([], records=[record])
    assert report[STALLS] == step_labels.stage_signature_prices([step_labels.record_stages(record)], SEL, LAWS)
    assert host[STALLS]["replay"]["key"] == FLY
