# SPDX-License-Identifier: MIT
"""A design for a KDA model (`kda_state`) counts the law's KDA prefill columns.

The step linear backend prices a KDA model's prefill by its state work
(`BatchView.recurrent_state`: state rows, saves, forks, moves; the chunk padding off the
rows). A deployment stating `kda_state` makes the rehearsal's views and the
reachable range's vertices state those counts (`Deployment.recurrent_state`), and a
ones-law vector over KDA columns states the recurrence's chunk, so the
identifiability check counts the columns with the backend itself instead of
refusing them; a record's views take its lines' counts. Off, nothing a view
states changes.
"""

import copy
import json

import pytest
from test_calib_v1 import _record_dir
from test_calib_v1_tools import HOST, _config, _law, _vector

from compass.cost.shape import BatchView, RequestShape
from compass.engines.atom.drive.runfile import _engine_args
from compass.pricing.step.calib import columns, deploy, design, engine, ident
from compass.pricing.step.step_linear import KDA, KDA_CHUNK

KDA_DEPLOYMENT = {"kda_state": True, "prefix_unit": 512}


@pytest.fixture(autouse=True, scope="module")
def _small_designs():
    """These tests' configs hold fewer decode steps a rung than #739's frozen
    60: the test-only path that loosens it."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(deploy.LOOSEN_ENV, "1")
        yield


def _kda_config(**deployment):
    raw = copy.deepcopy(_config())
    raw["deployment"] |= deployment
    raw["columns"]["prefill_variants"] = [[], list(KDA)]
    return deploy.parse(raw)


def _kda_law(cfg) -> dict:
    law = _law(cfg.deployment.rungs, cfg.deployment.dp)
    coef = law["prefill"]["coefficients"] | {k: 1e-4 for k in KDA}
    law["prefill"] = _vector(coef, kda_chunk=KDA_CHUNK)
    return law


def test_a_kda_deployment_states_each_rows_state_work():
    dep = _kda_config(**KDA_DEPLOYMENT).deployment
    rows = (
        RequestShape(8192, 8192, False),  # a first chunk: no state to restore
        RequestShape(512, 40960, False),  # resumes past its first token: a move
        RequestShape(4, 9000, True),  # a decode row holds a state too
    )
    assert dep.recurrent_state(rows) == (3, 0, 0, 1)
    assert _kda_config().deployment.recurrent_state(rows) is None


def test_a_kda_model_s_record_states_kda_state(tmp_path):
    got = deploy.from_record(_record_dir(tmp_path / "kda", kda=True), _engine_args)
    assert got["kda_state"] is True
    assert "kda_state" not in deploy.from_record(
        _record_dir(tmp_path / "dense"), _engine_args
    )


def test_the_kda_columns_are_counted_by_the_backend_with_the_rows_padding():
    dep = _kda_config(**KDA_DEPLOYMENT).deployment
    rows = (RequestShape(100, 100, False), RequestShape(64, 8256, False))
    view = BatchView(
        rows, produces_output=True, recurrent_state=dep.recurrent_state(rows)
    )
    assert columns.backend_prices("prefill", "kda_moves")
    got = columns.values(view, "prefill", ["step", *KDA], dep)
    assert got == (1.0, 2.0, 0.0, 0.0, 1.0, 28 / KDA_CHUNK)


def test_a_kda_design_rehearses_and_assesses_its_kda_variant():
    cfg = _kda_config(**KDA_DEPLOYMENT)
    law = engine.Law(_kda_law(cfg), HOST, cfg.deployment.dp)
    got = engine.rehearse(cfg, design.generate(cfg), law)
    assert got.refused == 0
    prefill = [s for s in got.steps if s.kind == "prefill"]
    assert prefill and all(
        v.recurrent_state is not None for s in prefill for _, v, *_ in s.ranks
    )
    assert all(v.recurrent_state is not None for v in ident.prefill_vertices(cfg))
    vector = next(
        v for v in ident.vectors(cfg, got.steps, law) if v["kind"] == "prefill"
    )
    kda = next(r for r in vector["variants"] if r["variant"] != "base")
    assert "error" not in kda
    # no save and no fork on these views: the range holds them at 0
    assert {"kda_saves", "kda_forks"} <= set(kda["structural"])


def test_without_kda_state_the_views_state_none_and_the_variant_is_not_counted():
    cfg = _kda_config()
    law = engine.Law(
        _law(cfg.deployment.rungs, cfg.deployment.dp), HOST, cfg.deployment.dp
    )
    got = engine.rehearse(cfg, design.generate(cfg), law)
    assert all(v.recurrent_state is None for s in got.steps for _, v, *_ in s.ranks)
    vector = next(
        v for v in ident.vectors(cfg, got.steps, law) if v["kind"] == "prefill"
    )
    kda = next(r for r in vector["variants"] if r["variant"] != "base")
    assert "error" in kda


def _lines(rec, rows):
    """Rank 0's step lines: each a prefill row of (request, q, n), its first
    line a request's resume point (n - q), a later one its next chunk; beside
    them, a version stamp and a cost file, no forward's lines."""
    lines = [{"version": 1}] + [
        {
            "step": i,
            "is_dummy_run": False,
            "batch": [[r, q, n]],
            "rows": [[q, n, False]],
        }
        for i, (r, q, n) in enumerate(rows)
    ]
    (rec / "steps" / "dp0.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in lines)
    )
    (rec / "steps" / "dp0.cost.jsonl").write_text(json.dumps({"version": 1}) + "\n")
    return rec


def test_a_kda_records_prefix_unit_is_where_its_requests_resume(tmp_path):
    """The serve line's interval is 4096 (`SERVE`). Hits on prompt-end
    checkpoints resume off it, on whole KV blocks: the unit is the block; hits
    only at interval rungs keep the interval; a request's next chunk, which
    starts where its previous one ended, is no resume point."""
    anchors = _record_dir(tmp_path / "anchors", kda=True)
    _lines(anchors, [(0, 8192, 8192), (0, 1000, 9192), (1, 64, 16320), (2, 448, 896)])
    assert deploy.from_record(anchors, _engine_args)["prefix_unit"] == 64
    rungs = _record_dir(tmp_path / "rungs", kda=True)
    _lines(rungs, [(0, 4096, 4096), (0, 2000, 6096), (1, 300, 8492), (2, 50, 12338)])
    assert deploy.from_record(rungs, _engine_args)["prefix_unit"] == 4096
    fresh = _record_dir(tmp_path / "fresh", kda=True)
    _lines(fresh, [(0, 8000, 8000), (1, 64, 64)])
    assert deploy.from_record(fresh, _engine_args)["prefix_unit"] == 4096
