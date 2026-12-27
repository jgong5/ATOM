# SPDX-License-Identifier: MIT
"""A simulated run writes no info record per Store copy, prefill batch, Store
save or Store load, each of which an engine's clock owner would write while
the authority waits on it: the Store shell's record of a copy, on its stage's
stream or off it, and of a load's get are debug records, and each engine
process of the run drops ATOM's prefill batch (alone or mixed with decodes),
Store save and Store load records from ATOM's logger. A real run keeps ATOM's.

An engine process takes the filter as it imports `compass.engines.atom.run`
with the run file named, which a fresh interpreter shows."""

import logging
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_mooncake_store_offload as offload
from conftest import MockConfig
from test_m31_store import _shell

from atom.model_engine.scheduler import Scheduler
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv import stage_stream
from compass.engines.atom.kv.lmcache_offload import Lanes
from compass.engines.atom.kv.mooncake_store import StoreShell

ROOT = Path(__file__).resolve().parents[2]
PROBE = (
    "import logging, compass.engines.atom.run as run; "
    "print(run.keeps_record in logging.getLogger('atom').filters)"
)
cluster, make_worker = offload.cluster, offload.make_worker


@pytest.mark.parametrize("simulated", [False, True], ids=["real", "simulated"])
def test_a_process_filters_atom_s_logger_as_it_imports_the_run_module(
    tmp_path, simulated
):
    env = {k: v for k, v in os.environ.items() if k != compass_run.ENV}
    env["PYTHONPATH"] = str(ROOT)
    if simulated:
        (tmp_path / "run.json").write_text("{}")
        env[compass_run.ENV] = str(tmp_path / "run.json")
    done = subprocess.run(
        [sys.executable, "-c", PROBE],
        env=env,
        cwd="/",
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split()[-1] == str(simulated)


@pytest.fixture(params=[False, True], ids=["real", "simulated"])
def simulated(request, monkeypatch):
    """ATOM's logger as a real run's process has it, or a simulated run's."""
    if request.param:
        atom = logging.getLogger("atom")
        monkeypatch.setattr(atom, "filters", [*atom.filters, compass_run.keeps_record])
    return request.param


def _written(caplog, opening: str) -> int:
    return sum(r.getMessage().startswith(opening) for r in caplog.records)


def test_a_simulated_run_drops_atom_s_record_of_each_prefill_batch(
    simulated, scheduler, seq_factory, caplog
):
    with caplog.at_level(logging.INFO, logger="atom"):
        scheduler.add(seq_factory([1, 2, 3, 4]))
        assert scheduler.schedule() is not None
    assert _written(caplog, "Scheduled prefill batch") == (not simulated)


def test_a_simulated_run_drops_atom_s_record_of_each_store_save_not_its_summary(
    simulated, cluster, make_worker, monkeypatch, caplog
):
    worker, _ = make_worker()
    monkeypatch.setattr(worker, "_profile_enabled", lambda: True)
    worker._next_stats_log_at = 0.0  # the worker's summary of its traffic, due now
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._do_save_req(offload._save_req("r", 16))
    assert _written(caplog, "[OFFLOAD-SAVE-PROF]") == (not simulated)
    assert _written(caplog, "[OFFLOAD-STORE-STATS]") == 1


def test_the_store_shell_s_record_of_a_copy_on_its_stage_s_stream_is_debug(
    monkeypatch, caplog
):
    fake, req, clock, done, _, _ = _shell(world=1)
    fake._stage_queue(0, "save", req, 0.0)
    monkeypatch.setattr(stage_stream, "drain", list)
    clock.t = 1.0
    with caplog.at_level(logging.DEBUG, logger="compass"):
        fake._stage_run_due()
    assert [d[:2] for d in done] == [(0, "save")]
    [record] = [r for r in caplog.records if "queued at" in r.getMessage()]
    assert record.levelno == logging.DEBUG


def test_a_simulated_run_drops_atom_s_record_of_each_mixed_batch(
    simulated, seq_factory, caplog
):
    sched = Scheduler(
        MockConfig(
            enable_mixed_prefill_decode=True,
            enable_chunked_prefill=True,
            max_num_batched_tokens=8,
            num_kvcache_blocks=100,
            kv_cache_block_size=4,
            max_num_seqs=8,
        )
    )
    decode = seq_factory([1, 2, 3, 4])
    sched.add(decode)
    sched.schedule()
    decode.num_cached_tokens = decode.num_prompt_tokens
    decode.append_token(5)
    sched.add(seq_factory([10, 11, 12, 13, 14, 15, 16, 17]))
    with caplog.at_level(logging.INFO, logger="atom"):
        batch, _ = sched.schedule()
    assert batch.is_mixed
    assert _written(caplog, "Scheduled mixed batch") == (not simulated)


def test_a_simulated_run_drops_atom_s_record_of_each_store_load(
    simulated, cluster, make_worker, monkeypatch, caplog
):
    worker, _ = make_worker()
    monkeypatch.setattr(worker, "_profile_enabled", lambda: True)
    save = offload._save_req("r", 16)
    worker._do_save_req(save)
    load = offload._load_req("r", hbm=0, lmc=16, block_ids=save.block_ids)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._do_load_req(load)
    assert _written(caplog, "[OFFLOAD-LOAD-PROF]") == (not simulated)


def test_the_store_shell_s_record_of_a_copy_off_its_stage_s_stream_is_debug(caplog):
    rt = SimpleNamespace(read_clock=lambda: 0.0)
    terms = {"load_s": [0.003, 0.00035], "store_s": [0.0276, 0.0011]}
    lanes = Lanes(rt, [SimpleNamespace(load_workers=1, save_workers=1)], terms, "x")
    with caplog.at_level(logging.DEBUG, logger="compass"):
        lanes.queue(0, "save", SimpleNamespace(req_id="r"), 4)
    [record] = [r for r in caplog.records if "queued at" in r.getMessage()]
    assert record.levelno == logging.DEBUG


def test_the_store_shell_s_record_of_a_load_s_get_is_debug(caplog):
    lease = {}
    call = ("get", None, (SimpleNamespace(req_id="r"), 0, lease), None, ["a", "b"])
    shell = SimpleNamespace(
        _lock=threading.Lock(), _calls={7: call}, _rt=SimpleNamespace(now=1.0)
    )
    with caplog.at_level(logging.DEBUG, logger="compass"):
        StoreShell._answer(shell, (7, 0.5, 2.0, ["a"]))
    assert lease["got"] == ["a"]
    [record] = [r for r in caplog.records if "keys present" in r.getMessage()]
    assert record.levelno == logging.DEBUG
