# SPDX-License-Identifier: MIT
"""One labelling of a real run's recorded steps, read by the fit, the cost check
and the per-step table alike.

Records are written two ways: by `StepRecord` on `test_parity_device_window.py`'s
planted device, through a real runner's stamps, and as
`test_backend_step_linear_fit.py` plants them, from a known law.
"""

import dataclasses
import itertools
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
from test_backend_step_linear_fit import (
    GAP_NS,
    HOST_ADMIT,
    SPEC,
    _record,
    _slot_steps,
    _steps,
    _timed_record,
    _view,
    platform_arg,
    traced,
)
from test_backend_step_linear_fit import HOST as LAWS
from test_memory_readings import DOCUMENT, META_8B
from test_parity_device_window import BUSY, GAP, _recorded
from test_parity_record import _config, _drive

from compass.cost.cost import EAGER_DECODE_BESIDE_PREFILL, eager_beside_peer
from compass.engines.atom.parity import ENV, StepRecord
from compass.engines.atom.runner import projection
from compass.pricing import (
    BatchView,
    RequestShape,
    StepLinearBackend,
    StepLinearLaw,
)
from compass.pricing.step.step_grid_plan import PP_MAX_INFLIGHT
from compass.pricing.step.step_labels import (
    PREFILL_LABEL_ENV,
    TABLE_VERSION,
    digest,
    host_kind,
    label,
    label_run,
    write_table,
)
from compass.pricing.step.step_linear_fit import (
    fit,
    fit_host,
    label_records,
    main,
    mark_held_out,
)

KEY = {"host_cpu": "planted cpu", "atom": "0" * 64, "model": None, "engine": {}}


def _stamped(tmp_path, monkeypatch):
    """A record `StepRecord` wrote on the planted device, under a host key."""
    batches = _drive(tmp_path / "simulated", monkeypatch, {0: [0, 1]})[0][0]
    recorded, device = _recorded(batches[-1])
    monkeypatch.setenv(ENV, str(tmp_path / "real"))
    runner = recorded(0, _config())
    runner.host_key = KEY
    for batch in batches:
        runner.forward(batch)
    device.tick = BUSY // 3
    runner.exit()
    record = tmp_path / "real" / "dp0.jsonl"
    lines = [traced(json.loads(x)) for x in record.read_text().splitlines()]
    record.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return record


def test_a_stamped_record_is_labelled_by_step_kind(tmp_path, monkeypatch):
    record = _stamped(tmp_path, monkeypatch)
    lines = [json.loads(x) for x in record.read_text().splitlines()]
    samples, table = label(record)

    assert [s.step for s in samples] == [x["step"] for x in lines]
    kinds = {}
    for n, (s, line, row) in enumerate(zip(samples, lines, table)):
        rows = [[r.query_tokens, r.context_tokens, r.decode] for r in s.view.requests]
        assert rows == line["rows"]
        assert s.view.graph_rows == line["rung"]
        assert s.view.produces_output == line["produces_output"]
        assert s.view.moe_routed_rows is None and s.cut is None
        busy = BUSY + 2 * n + 1
        decode = bool(s.view.decode)
        kinds.setdefault((decode, line["produces_output"]), []).append(n)
        # A decode takes the device gap before it; no prefill chunk is ever cut.
        assert s.device_s == pytest.approx((busy + GAP * decode) * 1e-9, rel=1e-12)
        assert ("W_post" in s.host) == line["produces_output"]
        assert s.provenance == {
            "source": "record",
            "run": digest(record),
            "requests": [r[0] for r in line["batch"]],
            "config": KEY,
        }
        assert row["label_s"] == s.device_s and row["idle"] == s.idle
        assert {k: row[k] for k in s.host} == s.host
    # Middle chunks, output prefills and decodes all ran; the planted device
    # starts every prefill before its host launch ends, and none is cut.
    assert set(kinds) == {(False, False), (False, True), (True, True)}
    exposed = [row["step"] for row in table if row["launch_exposed"]]
    assert exposed and all(not samples[n].view.decode for n in exposed)
    # The second request's first chunk follows the first's last while the first
    # waits to decode: the engine is busy, so only the first forward has no `E`.
    assert [s.step for s in samples if s.idle] == []
    assert [s.step for s in samples if "E" not in s.host] == [0]


def test_a_rank_s_moe_rows_ride_in_each_sample_s_view(tmp_path):
    from test_step_linear_dp import _groups, _records

    groups = _groups(1, n=24)
    for rank, record in enumerate(_records(tmp_path, groups)):
        samples = label(record)[0]
        assert [s.view.moe_routed_rows for s in samples] == [
            views[rank].moe_routed_rows for views, _ in groups
        ]
        assert {s.rank for s in samples} == {rank}


def test_the_command_writes_each_record_s_table_with_the_labels_it_fitted(tmp_path):
    # A decode after idle finds the device waiting on its launch: it is cut.
    records = [
        _timed_record(tmp_path / f"dp0-{s}.jsonl", _steps(s), {60}, gap=GAP_NS)[0]
        for s in (19, 20)
    ]
    main([*map(str, records), "--out", str(tmp_path / "law.json"), *SPEC])
    law = StepLinearBackend(
        StepLinearLaw(json.loads((tmp_path / "law.json").read_text()))
    )

    cuts = set()
    for record in records:
        header, *table = map(
            json.loads, (tmp_path / f"{record.stem}.cost.jsonl").open()
        )
        assert header == {"version": TABLE_VERSION}
        fitted = {s.step: s for s in label(record)[0]}
        assert [row["step"] for row in table] == list(fitted)
        for row in table:
            s = fitted[row["step"]]
            assert row["label_s"] == s.device_s and row["cut"] == s.cut
            if row["cut"] is None and s.view.decode:
                gap = pytest.approx(row["d_busy_s"] + row["d_gap_s"], rel=1e-12)
                assert row["label_s"] == gap
                # The law was fitted on these labels: it prices each one back.
                price = law.price(s.view).seconds
                assert price == pytest.approx(row["label_s"], rel=1e-5)
            elif row["cut"] is None:
                assert row["label_s"] == row["d_busy_s"]
        cuts |= {row["cut"] for row in table}
    assert cuts == {None, "exposed"}


def test_the_report_states_inputs_vectors_and_held_out_errors_per_run(tmp_path):
    records = [_record(tmp_path / f"dp0-{s}.jsonl", _steps(s)) for s in (6, 7)]
    samples = label_records(records)[0]
    law, report = fit(samples)

    # Labelling writes nothing; the command writes the tables.
    assert not list(tmp_path.glob("*.cost.jsonl"))
    runs = [digest(r) for r in records]
    assert report["provenance"] == [
        {"source": "record", "run": run, "config": None} for run in runs
    ]
    vectors = {"prefill": law["prefill"], **law["decode"]}
    assert report["vectors"] == {
        k: {**v["fit"], "hull": v["hull"]} for k, v in vectors.items()
    }
    assert report["held_out"] == {}

    mark_held_out(law, report, samples)
    assert list(report["held_out"]) == runs
    for key, vector in vectors.items():
        for band, b in vector["held_out"]["bands"].items():
            per_run = [report["held_out"][run].get(band, {}) for run in runs]
            assert sum(r.get("steps", 0) for r in per_run) == b["steps"], key


def test_a_seed_fixes_the_shuffles_and_the_same_inputs_give_the_same_bytes(tmp_path):
    records = [
        _record(tmp_path / f"dp0-{s}.jsonl", _slot_steps(s, 150)) for s in (20, 21)
    ]
    samples = label_records(records)[0]
    once, again = fit(samples), fit(label_records(records)[0])

    assert json.dumps(once) == json.dumps(again)
    reseeded = fit(samples, seed=1)[0]["decode"]["8"]["fit"]["slot"]
    evidence = once[0]["decode"]["8"]["fit"]["slot"]
    assert reseeded["shuffled_mad"] != evidence["shuffled_mad"]
    assert reseeded["mad_without"] == evidence["mad_without"]


def test_record_readers_take_rank_records_and_leave_their_tables(tmp_path):
    from compass.cost.records import read
    from compass.tools.validate.runs import _steps as graded_steps

    (tmp_path / "steps").mkdir()
    record = _record(tmp_path / "steps" / "dp0.jsonl", _steps(6, n=40))
    write_table(record, label(record)[1])

    assert (tmp_path / "steps" / "dp0.cost.jsonl").exists()
    assert list(read(tmp_path / "steps")) == [0]
    assert len(graded_steps(tmp_path)) == 40


def test_the_command_s_laws_load_in_a_run_file(tmp_path, monkeypatch):
    from test_run_step_grid import deployment, run_file

    from compass.engines.atom import run as compass_run

    r = deployment(tmp_path, enable_dp_attention=False, enable_expert_parallel=False)
    key = compass_run.host_key(r.config)
    records = [
        str(_timed_record(tmp_path / f"dp0-{s}.jsonl", _steps(s), key=key)[0])
        for s in (19, 20)
    ]
    main(
        [
            *records,
            "--out",
            str(tmp_path / "law.json"),
            *platform_arg(DOCUMENT),
        ]
    )
    law = json.loads((tmp_path / "law.json").read_text())

    run = run_file(tmp_path, monkeypatch, step_linear=law, host=law["host"])
    del run["step_grid"]
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.NOW_ENV, str(tmp_path / "now.bin"))
    compass_run._PublishedClock(
        compass_run.ENGINE, compass_run.channel_table(run), None
    )
    compass_run.runner(r, META_8B)
    assert isinstance(r.compass_backend, StepLinearBackend)
    assert r.compass_host.laws == law["host"]["laws"]
    rows = [(1, 900, True), (1, 400, True)]
    assert r.compass_backend.price(_view(rows, 2)).seconds > 0


def test_host_laws_fitted_under_a_stated_engine_load_at_that_engine(
    tmp_path, monkeypatch
):
    from test_run_step_grid import deployment, run_file

    from compass.engines.atom import run as compass_run

    r = deployment(tmp_path, enable_dp_attention=False, enable_expert_parallel=False)
    key = compass_run.host_key(r.config)
    later = ("data_parallel_size", "enable_dp_attention", "enable_expert_parallel")
    later += ("enable_tbo", "enable_tbo_decode", "env")
    # Records whose host key predates those engine fields, as a capture's do.
    old = key | {"engine": {k: v for k, v in key["engine"].items() if k not in later}}
    records = [
        str(_timed_record(tmp_path / f"dp0-{s}.jsonl", _steps(s), key=old)[0])
        for s in (19, 20)
    ]
    stated = tmp_path / "stated.engine.json"
    stated.write_text(json.dumps(key["engine"]))
    out = ["--out", str(tmp_path / "law.json"), *platform_arg(DOCUMENT)]
    main([*records, *out, "--engine", str(stated)])
    law = json.loads((tmp_path / "law.json").read_text())
    assert law["host"]["key"]["engine"] == law["engine_config"] == key["engine"]

    run = run_file(tmp_path, monkeypatch, step_linear=law, host=law["host"])
    del run["step_grid"]
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.NOW_ENV, str(tmp_path / "now.bin"))
    compass_run._PublishedClock(
        compass_run.ENGINE, compass_run.channel_table(run), None
    )
    compass_run.runner(r, META_8B)
    assert r.compass_host.laws == law["host"]["laws"]


def pulled(record, parts=(3,)):
    """Write `record`'s pull stamps beside it, a put and then a pull at
    1 / `parts[n % len(parts)]` of the way from line n's exit to the next
    line's entry; returns the pulls."""
    lines = [json.loads(x) for x in record.read_text().splitlines()]
    ends = [s["t_enter_ns"] for s in lines[1:]] + [lines[-1]["t_exit_ns"] + 9]
    pulls = [
        s["t_exit_ns"] + (e - s["t_exit_ns"]) // parts[n % len(parts)]
        for n, (s, e) in enumerate(zip(lines, ends))
    ]
    stamps = [x for p in pulls for x in ({"t_put_ns": p - 1}, {"t_pull_ns": p})]
    path = record.with_suffix(".pulls.jsonl")
    path.write_text("".join(json.dumps(x) + "\n" for x in stamps))
    return pulls


def test_a_record_with_pull_stamps_labels_E_out_and_E_from_the_pull(tmp_path):
    record = _timed_record(tmp_path / "dp0.jsonl", _steps(19), {30})[0]
    lines = [json.loads(x) for x in record.read_text().splitlines()]
    unstamped = label(record)[0]
    assert not any("E_out" in s.host for s in unstamped)

    pulls = pulled(record)
    samples, table = label(record)
    for n, (s, u, row) in enumerate(zip(samples, unstamped, table)):
        assert (
            s.host["E_out"] == row["E_out"] == (pulls[n] - lines[n]["t_exit_ns"]) * 1e-9
        )
        assert ("E" in s.host) == ("E" in u.host)
        if "E" in s.host:
            assert s.host["E"] == (lines[n]["t_enter_ns"] - pulls[n - 1]) * 1e-9
            assert (
                u.host["E"]
                == (lines[n]["t_enter_ns"] - lines[n - 1]["t_exit_ns"]) * 1e-9
            )
        others = {k: v for k, v in s.host.items() if k not in ("E", "E_out")}
        assert others == {k: v for k, v in u.host.items() if k != "E"}


def _pair(steps, parts):
    """Two DP ranks' records of the same forwards in `steps`, rank r pulling as
    `pulled(record, parts[r])` does; returns the records and their pulls."""
    from test_drive_record import ENGINE

    steps.mkdir(exist_ok=True)
    records, pulls = [], []
    for rank in (0, 1):
        path = _timed_record(steps / f"dp{rank}.jsonl", _steps(19))[0]
        lines = [json.loads(x) | {"dp_rank": rank} for x in path.open()]
        path.write_text("".join(json.dumps(x) + "\n" for x in lines))
        path.with_suffix(".engine.json").write_text(json.dumps(ENGINE))
        pulls.append(pulled(path, parts[rank]))
        records.append(path)
    return records, pulls


def test_a_dp_pair_s_cost_lines_start_E_at_the_group_s_latest_pull(tmp_path):
    from compass.engines.atom.drive.record import write_engine_and_costs

    # Rank 1 pulls after rank 0 after even lines and before it after odd ones.
    records, pulls = _pair(tmp_path / "steps", ((3,), (2, 6)))
    (tmp_path / "run.json").write_text("{}")
    write_engine_and_costs(tmp_path)

    lines = [json.loads(x) for x in records[0].open()]
    latest = set()
    for rank, record in enumerate(records):
        _, *table = map(json.loads, record.with_suffix(".cost.jsonl").open())
        assert [row["step"] for row in table] == list(range(len(lines)))
        for n, row in enumerate(table):
            own = (pulls[rank][n] - lines[n]["t_exit_ns"]) * 1e-9
            assert row["E_out"] == pytest.approx(own, rel=1e-12)
            if n:
                start = max(p[n - 1] for p in pulls)
                latest.add(pulls[1][n - 1] == start)
                gap = (lines[n]["t_enter_ns"] - start) * 1e-9
                assert row["E"] == pytest.approx(gap, rel=1e-12)
    assert latest == {True, False}


def test_a_dummy_only_rank_s_later_pull_starts_its_peer_s_E(tmp_path):
    records, pulls = _pair(tmp_path, ((3,), (2,)))
    lines = [json.loads(x) | {"is_dummy_run": True} for x in records[1].open()]
    records[1].write_text("".join(json.dumps(x) + "\n" for x in lines))

    (samples, _), dummy = label_run(records)
    assert dummy == ([], [])
    timed = [s for s in samples if "E" in s.host]
    assert timed
    for s in timed:
        start = pulls[1][s.step - 1]
        assert start > pulls[0][s.step - 1]
        assert s.host["E"] == (lines[s.step]["t_enter_ns"] - start) * 1e-9


def test_a_dp_pair_fits_the_E_law_of_its_later_pulling_rank(tmp_path):
    records = _pair(tmp_path, ((3,), (2,)))[0]

    pair = fit_host(label_records(records, 2)[0])[0]["laws"]
    alone = [fit_host(label_records([r])[0])[0]["laws"] for r in records]
    assert set(pair) == {"decode", "prefill", "middle"}
    for kind, laws in pair.items():
        assert laws["E"] == pytest.approx(alone[1][kind]["E"], rel=1e-9)
        assert laws["E"] != pytest.approx(alone[0][kind]["E"], rel=1e-3)
        assert laws["E_out"] != pytest.approx(alone[1][kind]["E_out"], rel=1e-3)


@pytest.mark.parametrize("short", [1, 2])
def test_ranks_one_forward_apart_are_labelled_and_further_apart_refuse(tmp_path, short):
    record = _timed_record(tmp_path / "dp0.jsonl", _steps(19))[0]
    lines = record.read_text().splitlines(keepends=True)
    (tmp_path / "dp1.jsonl").write_text("".join(lines[:-short]))
    records = [record, tmp_path / "dp1.jsonl"]

    if short == 1:
        assert len(label_records(records, 2)[0]) == 2 * len(lines) - 1
        return
    counts = {"dp0.jsonl": len(lines), "dp1.jsonl": len(lines) - 2}
    refusal = f"hold {counts} lines, so their forwards do not pair up"
    with pytest.raises(ValueError, match=re.escape(refusal)):
        label_records(records, 2)


def _dp_view(rows, rank, **group):
    rows = tuple(RequestShape(q, c, d) for q, c, d in rows)
    return BatchView(rows, produces_output=True, dp_rank=rank, **group)


#: Each rank's views of a DP2 group's steps: a decode graph at rung 4 whose
#: gather pads the group's 4 real rows to 8, then a prefill step split in two,
#: which the group prefills (`group_prefills`), each rank's rows sent
#: (`group_rows`) and its tails run at 2 requests (`group_tail_bs`).
GROUP = [
    [
        _dp_view(
            decode,
            rank,
            graph_rows=4,
            moe_routed_rows=8,
            moe_tokens=4,
            group_max_tokens=3,
            replayssm=(17, 1),
        ),
        _dp_view(
            prefill,
            rank,
            moe_routed_rows=900,
            moe_tokens=900,
            micro_batch_tokens=((300, 200), (200, 200)),
            group_max_tokens=500,
            group_rows=(500, 400),
            group_prefills=True,
            target_bs=2 if rank else None,
            group_tail=True,
            group_tail_bs=2,
        ),
    ]
    for rank, decode, prefill in (
        (0, [(1, 9, True)] * 3, [(300, 300, False), (200, 200, False)]),
        (1, [(1, 7, True)], [(400, 400, False)]),
    )
]


def _dp2_record(directory, monkeypatch, group=GROUP):
    """`group`, `GROUP` by default, recorded on each rank by `StepRecord`."""
    monkeypatch.setattr(projection, "batch_view", lambda batch, mode, run: batch.view)
    clock = itertools.count()
    for rank, views in enumerate(group):
        record = StepRecord(directory, rank)
        for view in views:
            t = [next(clock)] * 2
            stamps = {"forward_mode": "settled", "t_launch_ns": t, "t_recv_ns": t}
            runner = SimpleNamespace(
                step_clock_ns=lambda: next(clock),
                step_stamps=lambda stamps=stamps: (stamps, lambda _: {"d_busy_ns": 1}),
            )
            rows = view.requests
            batch = SimpleNamespace(
                view=view,
                is_dummy_run=False,
                total_seqs_num=len(rows),
                req_ids=list(range(len(rows))),
                num_scheduled_tokens=np.array([r.query_tokens for r in rows]),
                context_lens=np.array([r.context_tokens for r in rows]),
                is_final_chunk=None,
                external_request_ids=[None] * len(rows),
                produces_output=lambda: True,
                final_prefill_requests=lambda rows=rows: sum(
                    not r.decode for r in rows
                ),
            )
            record.add(batch, runner, lambda batch: None)
        record.write()


def _views(record) -> list[BatchView]:
    """`record`'s labelled views, each without the prefill duty its stamps give
    (`test_prefill_duty.py`)."""
    return [dataclasses.replace(s.view, prefill_duty=None) for s in label(record)[0]]


def test_a_dp2_record_rebuilds_each_step_s_group_counts(tmp_path, monkeypatch):
    _dp2_record(tmp_path, monkeypatch)
    for rank, views in enumerate(GROUP):
        assert _views(tmp_path / f"dp{rank}.jsonl") == views

    # A new record keeps its counts on a step another rank's record lacks, but
    # not the rows that rank sent.
    path = tmp_path / "dp1.jsonl"
    full = path.read_text()
    path.write_text(full.splitlines(keepends=True)[0])
    prefill = dataclasses.replace(GROUP[0][1], group_rows=None)
    assert _views(tmp_path / "dp0.jsonl") == [GROUP[0][0], prefill]
    path.write_text(full)

    # An older record states neither count: `moe_tokens` is rebuilt from every
    # rank's line at the step, the split is lost, and with it the rows each rank
    # sent: the record names no token-graph bucket the step may have replayed.
    for path in tmp_path.glob("dp*.jsonl"):
        lines = [json.loads(x) for x in path.read_text().splitlines()]
        for s in lines:
            del s["moe_tokens"]
            s.pop("tbo_tokens", None)
        path.write_text("".join(json.dumps(s) + "\n" for s in lines))
    for rank, (decode, prefill) in enumerate(GROUP):
        got = _views(tmp_path / f"dp{rank}.jsonl")
        prefill = dataclasses.replace(prefill, micro_batch_tokens=None, group_rows=())
        assert got == [decode, prefill]

    # A step some rank's record lacks has no group count.
    path = tmp_path / "dp1.jsonl"
    path.write_text(path.read_text().splitlines(keepends=True)[0])
    assert [s.view.moe_tokens for s in label(tmp_path / "dp0.jsonl")[0]] == [4, None]


def test_a_dp_record_s_dummies_are_empty_where_its_stated_tokens_fall_below_the_group_s(
    tmp_path, monkeypatch
):
    # Rank 1's decode a dummy forward scheduling one row: rank 0's line states
    # its own 3 tokens, below the group's 4, so the dummy is empty (as ATOM's
    # is); an older record stating none rebuilds 4 and keeps the dummy's row.
    _dp2_record(tmp_path, monkeypatch)
    path = tmp_path / "dp1.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    lines[0] |= {"is_dummy_run": True, "rows": [[1, 1, True]]}
    path.write_text("".join(json.dumps(s) + "\n" for s in lines))
    dp0 = tmp_path / "dp0.jsonl"
    lines = [json.loads(x) for x in dp0.read_text().splitlines()]
    lines[0]["moe_tokens"] = 3
    dp0.write_text("".join(json.dumps(s) + "\n" for s in lines))
    view = _views(dp0)[0]
    assert (view.moe_tokens, view.group_dummies, view.empty_dummies) == (3, 1, True)

    # An older line counting the dummy's row in its stated tokens, the group's
    # 4, keeps that row: the dummy is not empty.
    lines[0]["moe_tokens"] = 4
    dp0.write_text("".join(json.dumps(s) + "\n" for s in lines))
    view = _views(dp0)[0]
    assert (view.moe_tokens, view.group_dummies, view.empty_dummies) == (4, 1, False)

    del lines[0]["moe_tokens"]
    dp0.write_text("".join(json.dumps(s) + "\n" for s in lines))
    view = _views(dp0)[0]
    assert (view.moe_tokens, view.group_dummies, view.empty_dummies) == (4, 1, False)


#: A DP2 group's steps as the projection states them: rank 0 decodes eagerly
#: while rank 1 prefills, then both decode in a rung-4 graph.
BESIDE = [
    [
        _dp_view(
            [(1, 9, True)], 0, moe_routed_rows=301, moe_tokens=301, group_prefills=True
        ),
        _dp_view([(1, 10, True)], 0, graph_rows=4, moe_routed_rows=8, moe_tokens=2),
    ],
    [
        _dp_view(
            [(300, 300, False)],
            1,
            moe_routed_rows=301,
            moe_tokens=301,
            group_prefills=True,
        ),
        _dp_view([(1, 7, True)], 1, graph_rows=4, moe_routed_rows=8, moe_tokens=2),
    ],
]


def test_a_dp_view_states_whether_a_rank_of_its_group_prefills(tmp_path, monkeypatch):
    """A labelled view states `group_prefills` as the projection does: some
    rank's line at its step, not a dummy run, holds a prefill row. An eager
    decode beside a prefilling peer then takes its 0 s treatment
    (`eager_beside_peer`)."""
    _dp2_record(tmp_path, monkeypatch, BESIDE)
    got = [label(tmp_path / f"dp{rank}.jsonl")[0] for rank in range(2)]
    together = label_run([tmp_path / f"dp{rank}.jsonl" for rank in range(2)])

    for rank in range(2):
        assert [s.view.group_prefills for s in got[rank]] == [True, False]
        assert [s.view.group_prefills for s in together[rank][0]] == [True, False]
    beside = eager_beside_peer(got[0][0].view, "test")
    assert beside.treatments == (EAGER_DECODE_BESIDE_PREFILL,)


def test_a_dp_view_counts_its_step_s_dummy_forwards_from_every_rank_s_line(tmp_path):
    """Step `i` of a DP4 run has `i % 4` ranks run a dummy forward. Each rank's
    view counts them, the run's records labelled together or one alone beside
    its peers; one rank's record reads no peer and counts none."""
    from test_step_linear_dp import DP, _groups, _records

    records = _records(tmp_path, _groups(0, n=24))
    ranks = [[json.loads(x) for x in r.read_text().splitlines()] for r in records]
    for i in range(24):
        for r in ((i + k) % DP for k in range(1, i % DP + 1)):
            ranks[r][i].update(is_dummy_run=True, batch=[], rows=[[1, 1, True]])
    for record, lines in zip(records, ranks):
        record.write_text("".join(json.dumps(x) + "\n" for x in lines))
    expected = {
        (r, i): i % DP
        for r in range(DP)
        for i in range(24)
        if not ranks[r][i]["is_dummy_run"]
    }
    together = [samples for samples, _ in label_run(records)]
    alone = [label(r)[0] for r in records]
    for labelled in (together, alone):
        got = {
            (s.rank, s.step): s.view.group_dummies for rank in labelled for s in rank
        }
        assert got == expected

    single = tmp_path / "one"
    single.mkdir()
    (single / "dp1.jsonl").write_text("not a record\n")
    one = _record(single / "dp0.jsonl", _steps(5, n=12))
    assert {s.view.group_dummies for s in label(one)[0]} == {0}


#: Stage 1's segments in `pp2`: the head's laws at a quarter, and `W_recv`, the
#: start of its `W_launch`, after which its receive waits for the head's send.
QUARTER, RECV = 0.25, [2e-5, 2e-9, 5e-6]


def pp2(steps, seed, key=KEY, later=QUARTER, cap=2) -> tuple[list[dict], list[dict]]:
    """Each stage's lines of a two-stage pipeline's record in `steps`, under
    `key`, of `_steps(seed)`'s prefills, every fourth a middle chunk, one
    request's chunk in each beside those it admits, written by the wait rules:
    the head called at the later of its last exit and stage 1's exit of the
    forward `cap` back, which acks it, and stage 1 at the later of its own last
    exit and the head's call, each entering its `E` after.
    The head runs `LAWS`' segments and its admissions' `HOST_ADMIT`, and reads
    no token; stage 1 runs `LAWS`' at `later`, its launch waiting after `RECV`
    for the head's launch end, and reads an output forward's token at its
    device end, after the head's. A device runs a hundredth of every fourth
    forward's price, from the fourth, and a millionth of the others': the head
    waits for stage 1 after the slow ones, and stage 1 for the head after the
    rest."""
    stages, ends = ([], []), [0, 0]
    prefills = [s for s in _steps(seed, n=480) if not s[0][0][2]]
    for n, (rows, rung, seconds) in enumerate(prefills):
        head, last = stages
        output, x = bool(n % 4), (1, sum(r[0] for r in rows), len(rows))
        new = [(q, c - q) for q, c, _ in rows[1:]]
        admit = (min(len(new), 1), sum(q for q, _ in new), sum(c for _, c in new))
        ack = n >= cap and last[n - cap]["t_exit_ns"]
        call = max(head[-1]["t_exit_ns"] if n else 0, ack or 0)
        ids = [0] + [10_000 + n * 10 + j for j in range(len(rows) - 1)]
        for k, (lines, scale) in enumerate(zip(stages, (1, later))):
            law = LAWS["prefill" if output else "middle"]
            ns = {g: round(scale * np.dot(c, x) * 1e9) for g, c in law.items()}
            if k:
                enter = max(call, last[-1]["t_exit_ns"] if n else 0) + ns["E"]
            else:
                enter = call + ns["E"] + round(np.dot(HOST_ADMIT, admit) * 1e9)
            g0 = enter + ns["W_pre"] // 2
            l0 = g0 + 1000 + ns["W_pre"] - ns["W_pre"] // 2
            r0 = l0 + ns["W_launch"]
            line = {"step": n, "dp_rank": 0, "is_dummy_run": False}
            line |= {"produces_output": output, "rows": [list(r) for r in rows]}
            line |= {"batch": [[i, q, c] for i, (q, c, _) in zip(ids, rows)]}
            line |= {"named": [], "rung": rung, "t_enter_ns": enter}
            if k:  # its receive waits for the head's send
                p0 = l0 + round(np.dot(RECV, x) * 1e9)
                p1 = max(p0, head[n]["t_launch_ns"][1])
                line["t_pp_recv_ns"], r0 = [p0, p1], r0 + p1 - p0
            busy = round(seconds * (1e7 if n % 4 == 3 else 1e3))
            ends[k] = max(ends[k], l0, ends[0]) + busy
            line |= {"t_gate_ns": [g0, g0 + 1000], "t_launch_ns": [l0, r0]}
            line |= {"d_busy_ns": busy, "t_exit_ns": r0}
            if output and k:
                line["t_recv_ns"] = [r0, max(r0, ends[k])]
            if output:
                line["t_exit_ns"] = max(r0, ends[k] if k else 0) + ns["W_post"]
            lines.append(line)
    for name, lines in zip(("dp0", "pp1.dp0"), stages):
        path = steps / f"{name}.jsonl"
        path.write_text("".join(json.dumps(s) + "\n" for s in lines))
        path.with_suffix(".key.json").write_text(json.dumps(key))
    return stages


def test_each_pipeline_stage_s_segments_are_its_own_its_e_from_its_release(
    tmp_path,
):
    """Labelled as its stage, each forward's segments on `pp2`'s record are
    those planted: the head's `E` from stage 1's exit of the forward whose
    ack it waits for, its admissions aside, and stage 1's from the head's
    call; stage 1's `W_recv`, and its `W_launch` less its receive's wait. The
    head reads no token, and still labels."""
    stages = pp2(tmp_path, 19)
    for k, (lines, scale) in enumerate(zip(stages, (1, QUARTER))):
        [(samples, _)] = label_run([tmp_path / f"{'pp1.' * k}dp0.jsonl"], stage=k)
        assert [s.step for s in samples] == [s["step"] for s in lines]
        for s, line in zip(samples[1:], lines[1:]):
            x = (1, sum(r[0] for r in line["rows"]), len(line["rows"]))
            law = LAWS[host_kind(s.view)]
            planted = {g: scale * np.dot(c, x) for g, c in law.items()}
            planted |= {"W_recv": np.dot(RECV, x)} if k else {}
            got = dict(s.host)
            if s.admitted[0] and not k:
                del got["E"], planted["E"]
            assert got == pytest.approx(planted, abs=2e-9), s.step


def test_under_the_record_label_no_stage_s_prefill_takes_its_window(
    tmp_path, monkeypatch
):
    """`pp2`'s record with a drafter on its last stage, a quarter of each step
    its draft's, and no busy lines, labelled under `COMPASS_PREFILL_LABEL=record`
    as its stages: each stage's prefill steps are cut `untraced`, a stage's
    window holding its receive's wait for the stage before. The last stage's
    lines as a one-stage record take their windows' labels."""
    monkeypatch.setenv(PREFILL_LABEL_ENV, "record")
    _, last = pp2(tmp_path, 19)
    for s in last:
        s["d_target_ns"] = s["d_busy_ns"] * 3 // 4
    text = "".join(json.dumps(s) + "\n" for s in last)
    (tmp_path / "pp1.dp0.jsonl").write_text(text)
    (tmp_path / "one").mkdir()
    (tmp_path / "one" / "dp0.jsonl").write_text(text)

    for k in (0, 1):
        [(samples, _)] = label_run([tmp_path / f"{'pp1.' * k}dp0.jsonl"], stage=k)
        assert [s.cut for s in samples] == ["untraced"] * len(last), k
    [(alone, _)] = label_run([tmp_path / "one" / "dp0.jsonl"])
    windowed = {s.step: s.device_s for s in alone if s.cut is None}
    assert windowed and {s.cut for s in alone} <= {None, "paced"}
    assert windowed == pytest.approx(
        {s["step"]: s["d_target_ns"] * 1e-9 for s in last if s["step"] in windowed}
    )
    assert {s.provenance.get("prefill_label") for s in alone if not s.cut} == {"record"}


@pytest.mark.parametrize("stage", [0, 1])
def test_a_stage_entered_before_its_release_refuses(tmp_path, stage):
    """Step 5 waits for stage 1's exit of step 3 on the head, and on stage 1
    for the head's call: entered 1 ms before either, it refuses."""
    stages = pp2(tmp_path, 19)
    head, last = stages
    call = max(head[4]["t_exit_ns"], last[3]["t_exit_ns"])
    stages[stage][5]["t_enter_ns"] = (last[3]["t_exit_ns"], call)[stage] - 1_000_000
    path = tmp_path / f"{'pp1.' * stage}dp0.jsonl"
    path.write_text("".join(json.dumps(s) + "\n" for s in stages[stage]))

    named = f"{path} step 5 enters 1.000 ms before the release it waits for"
    with pytest.raises(ValueError, match=re.escape(named)):
        label_run([path], stage=stage)


@pytest.mark.parametrize("cap, stated", [(4, 4), (2, 2), (4, 2), (4, None)])
def test_each_stage_s_e_runs_from_the_release_its_head_s_stated_cap_gives(
    tmp_path, cap, stated
):
    """`pp2`'s record with its head keeping `cap` forwards in flight, twice
    the stage count as over ATOM's IPC boundary or the stage count, its engine
    file stating `stated`: stating its cap, each stage labels the planted `E`.
    Stating the stage count, or no cap, of a head that kept twice it, the
    head enters a forward before stage 1's exit of the forward two back, a
    release it never waited for, and refuses."""
    stages = pp2(tmp_path, 19, cap=cap)
    if stated is not None:
        engine = tmp_path / "dp0.engine.json"
        engine.write_text(json.dumps({PP_MAX_INFLIGHT: stated}))
    if stated != cap:
        early = r"dp0\.jsonl step \d+ enters [\d.]+ ms before the release it waits for"
        with pytest.raises(ValueError, match=early):
            label_run([tmp_path / "dp0.jsonl"], stage=0)
        return
    for k, (lines, scale) in enumerate(zip(stages, (1, QUARTER))):
        [(samples, _)] = label_run([tmp_path / f"{'pp1.' * k}dp0.jsonl"], stage=k)
        assert [s.step for s in samples] == [s["step"] for s in lines]
        for s, line in zip(samples[1:], lines[1:]):
            if s.admitted[0] and not k:
                continue
            x = (1, sum(r[0] for r in line["rows"]), len(line["rows"]))
            planted = scale * np.dot(LAWS[host_kind(s.view)]["E"], x)
            assert s.host["E"] == pytest.approx(planted, abs=2e-9), (k, s.step)


@pytest.mark.parametrize("stated", [0, -2, 2.0, "4", True, None])
def test_a_head_stating_a_cap_that_is_no_positive_integer_refuses(tmp_path, stated):
    pp2(tmp_path, 19)
    engine = tmp_path / "dp0.engine.json"
    engine.write_text(json.dumps({PP_MAX_INFLIGHT: stated}))

    named = f"{engine} states {PP_MAX_INFLIGHT} {stated!r}, not a positive integer"
    with pytest.raises(ValueError, match=re.escape(named)):
        label_run([tmp_path / "pp1.dp0.jsonl"], stage=1)


def test_a_pipeline_whose_stages_ran_other_forwards_refuses(tmp_path):
    head, _ = pp2(tmp_path, 19)
    path = tmp_path / "pp1.dp0.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))

    named = f"{path}'s pipeline stages hold [{len(head)}, {len(head) - 1}] lines"
    with pytest.raises(ValueError, match=re.escape(named)):
        label_run([path], stage=1)


def _producer(out) -> list[dict]:
    """`pp2`'s record as a stopped producer server's directory `out`: stage
    0's `dp0.jsonl`, every forward a prefill and none reading a token, with its
    engine file, and an empty run.json. Returns stage 0's lines."""
    from test_drive_record import ENGINE

    (out / "steps").mkdir()
    head, _ = pp2(out / "steps", 19)
    (out / "steps/dp0.engine.json").write_text(json.dumps(ENGINE))
    (out / "run.json").write_text("{}")
    return head


def _rewrite(path, lines) -> None:
    path.write_text("".join(json.dumps(s) + "\n" for s in lines))


@pytest.mark.parametrize("dummy", [False, True])
def test_a_pipeline_producer_s_head_gets_its_cost_lines_and_engine_entry(
    tmp_path, dummy
):
    """The named result: a pipeline producer's stage 0 reads no token, and with
    no decode step its labels need no token read exit, so its record gets its
    cost lines and run.json its `engine` entry. A dummy forward holding a decode
    row is no decode step: it gives no sample."""
    from test_drive_record import ENGINE

    from compass.engines.atom.drive.record import write_engine_and_costs

    head = _producer(tmp_path)
    assert not any("t_recv_ns" in s or "t_read_ns" in s for s in head)
    if dummy:
        head[5] |= {"is_dummy_run": True, "rows": [[1, 1, True]], "batch": []}
        _rewrite(tmp_path / "steps/dp0.jsonl", head)
    write_engine_and_costs(tmp_path)

    assert json.loads((tmp_path / "run.json").read_text()) == {"engine": ENGINE}
    version, *table = map(json.loads, (tmp_path / "steps/dp0.cost.jsonl").open())
    assert version == {"version": TABLE_VERSION}
    steps = [s["step"] for s in head if not s["is_dummy_run"]]
    assert [row["step"] for row in table] == steps
    assert {(row["cut"], row["launch_exposed"]) for row in table} == {
        ("untraced", False)
    }
    assert all(row["W_launch"] > 0 for row in table)


def test_a_head_with_a_decode_step_and_no_token_read_exit_refuses(tmp_path):
    """A decode step is cut by where its device started on the host clock, which
    only a token read exit places: `pp2`'s head with one refuses, writing no
    cost lines and no `engine` entry."""
    from compass.engines.atom.drive.record import write_engine_and_costs

    head = _producer(tmp_path)
    head[5] |= {"rows": [[1, 4096, True]], "batch": [[0, 1, 4096]]}
    _rewrite(tmp_path / "steps/dp0.jsonl", head)

    refusal = "no token read exit (`t_recv_ns` or `t_read_ns`) ties the record's"
    with pytest.raises(ValueError, match=re.escape(refusal)):
        write_engine_and_costs(tmp_path)
    assert not (tmp_path / "steps/dp0.cost.jsonl").exists()
    assert json.loads((tmp_path / "run.json").read_text()) == {}
