# SPDX-License-Identifier: MIT
"""Item 54 tests for atom.compass.parity.save_segs (COMPASS_SAVE_SEGS=1). CPU only; fakes stand in for ATOM's classes, plus a
signature check against the real ones when atom imports (PYTHONPATH = a 600c499ab tree)."""

import importlib.util
import inspect
import json
import os
import statistics
import subprocess
import sys
import textwrap
import time
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
from atom.compass.parity import save_segs  # noqa: E402


class Stream:
    def __init__(self, ptr, sid):
        self.cuda_stream, self.stream_id = ptr, sid


class Event:
    """torch.cuda.Event's surface: record on a stream, elapsed_time in ms."""

    def __init__(self, enable_timing=False):
        self.t = None

    def record(self, stream=None):
        self.t = time.monotonic_ns()

    def elapsed_time(self, other):
        return (other.t - self.t) / 1e6


FENCE_S = [0.0]
staging = types.SimpleNamespace(fence_submitted_work=lambda stream: FENCE_S[0] and time.sleep(FENCE_S[0]))


class Pool:
    def acquire(self, region, n):
        return [object()] * n


class Block:
    def batched_from_gpu(self, memory_objs, starts, ends, *, producer_event=None, **kwargs):
        staging.fence_submitted_work(Stream(77, 5))

    def batched_to_gpu(self, memory_objs=None, starts=None, ends=None, **kwargs):
        staging.fence_submitted_work(Stream(77, 5))


class Base:
    """`KVStoreOffloadConnector` as the wrappers reach it."""

    STAGES_ON_FORWARD_STREAM = True
    _forward_stream = Stream(0, 0)

    def __init__(self):
        self._in_place, self._rank, self._world, self.pp_rank = True, 1, 4, 1
        self._pool, self._block = Pool(), Block()

    def _in_place_stream(self):
        return self._forward_stream

    def register_kv_caches(self, kv_caches, transfer_tensors=None, num_blocks=None):
        return None

    def _do_save_req(self, req, *, producer_event=None):
        for w in (range(4, 8), range(0, 4)):
            slots = self._pool.acquire("save", len(w))
            self._copy_in_place(None, w, [], pack=True)
            assert self._put_chunks(None, req, w, [], slots) == "stored"
        self._copy_draft_chunks([], range(0, 2), [], pack=True)
        self._block.batched_from_gpu([], [0, 256], [256, 512])
        return "saved"

    def _do_load_req(self, req):
        slots = self._pool.acquire("load", 2)
        self._get_chunks(None, ["k0", "k1"], slots)
        self._copy_in_place(None, range(0, 2), [], pack=False, chunk_stride_bytes=8)
        return "loaded"

    def _copy_in_place(self, run, window, block_ids, *, pack, producer_event=None, chunk_stride_bytes=None, codec=None):
        staging.fence_submitted_work(self._in_place_stream())

    def _copy_draft_chunks(self, slots, window, block_ids, *, pack, producer_event=None):
        self._copy_in_place(None, window, block_ids, pack=pack)  # a strided draft restore nests

    def _put_chunks(self, client, req, run, keys, slots, *, draft=False):
        raise NotImplementedError

    def _get_chunks(self, client, keys, slots, *, draft=False):
        raise NotImplementedError


class Conn(Base):
    def _put_chunks(self, client, req, run, keys, slots, *, draft=False):
        return "stored"

    def _get_chunks(self, client, keys, slots, *, draft=False):
        return "got"


def _patch(tmp_path):
    log = save_segs._Log(tmp_path / "save_segs" / "1.jsonl")
    save_segs.patch(Conn, staging=staging, block_cls=Block, pool_cls=Pool, log=log, event=Event)
    return log


def _lines(tmp_path):
    return [json.loads(x) for x in (tmp_path / "save_segs" / "1.jsonl").read_text().splitlines()]


@pytest.fixture(autouse=True)
def _clean():
    yield
    save_segs._reset()


def test_off_imports_and_patches_nothing(tmp_path):
    """Switch off: install is False, the mixin is untouched and no atom module is imported (fresh interpreter)."""
    code = textwrap.dedent(f"""
        import importlib.util, sys
        spec = importlib.util.spec_from_file_location("save_segs", {str(Path(save_segs.__file__))!r})
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        class Mixin:
            def _init_worker_common(self): pass
        init = Mixin._init_worker_common
        assert m.install({str(tmp_path)!r}, Mixin) is False
        assert Mixin._init_worker_common is init and not m._PATCHED and not m._STATE
        bad = sorted(k for k in sys.modules if k.startswith(("atom", "torch")))
        assert not bad, bad
        print("OFF-OK")
    """)
    env = {k: v for k, v in os.environ.items() if k != save_segs.ENV}
    out = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert "OFF-OK" in out.stdout, out.stderr
    assert not (tmp_path / "save_segs").exists()


def test_each_segment_is_stamped(tmp_path):
    originals = {n: Base.__dict__[n] for n in ("_copy_in_place", "_copy_draft_chunks", "_do_save_req")}
    put = Conn.__dict__["_put_chunks"]
    _patch(tmp_path)
    c = Conn()
    c.register_kv_caches({})
    FENCE_S[0] = 0.002
    try:
        assert c._do_save_req(types.SimpleNamespace(req_id=7), producer_event=None) == "saved"
        assert c._do_load_req(types.SimpleNamespace(req_id=8)) == "loaded"
        staging.fence_submitted_work(Stream(1, 1))  # outside a segment: not stamped
    finally:
        FENCE_S[0] = 0.0
    lines = _lines(tmp_path)
    reg = [x for x in lines if x["ev"] == "reg"]
    copies = [x for x in lines if x["ev"] == "copy"]
    assert len(reg) == 1 and reg[0]["kv_stream"] == [0, 0] and reg[0]["in_place"] and reg[0]["store_rank"] == 1
    assert [x["op"] for x in copies] == ["save", "save", "draft_save", "staged_save", "load"]
    a = copies[0]
    assert (a["req"], a["chunks"], a["store_rank"], a["store_world"], a["pp_rank"], a["fence"]) == ("7", [4, 8], 1, 4, 1, 0)
    assert a["t_slots_ns"][0] <= a["t_slots_ns"][1] <= a["t_enter_ns"] <= a["t_fence_ns"] < a["t_ret_ns"]
    assert a["stream"] == [0, 0] and a["kv_stream"] == [0, 0]
    assert a["dev_ns"] is not None and 0 <= a["dev_ns"] <= a["t_fence_ns"] - a["t_enter_ns"] + 10**6
    assert a["t_ret_ns"] - a["t_fence_ns"] >= 2_000_000  # the fence's own wait
    staged = copies[3]
    assert staged["tokens"] == [0, 512] and staged["n"] == 2 and staged["stream"] == [77, 5] and staged["dev_ns"] is None
    assert staged["t_slots_ns"] is None  # its own acquire was consumed by the segment before it
    assert copies[4]["req"] == "8" and copies[4]["chunks"] == [0, 2]
    puts = [x for x in lines if x["ev"] == "put"]
    gets = [x for x in lines if x["ev"] == "get"]
    assert [p["chunks"] for p in puts] == [[4, 8], [0, 4]] and all(p["n"] == 4 and not p["draft"] for p in puts)
    assert len(gets) == 1 and gets[0]["n"] == 2 and gets[0]["req"] == "8"
    save_segs._reset()
    assert all(Base.__dict__[n] is f for n, f in originals.items()) and Conn.__dict__["_put_chunks"] is put


def test_install_hooks_the_first_connector(tmp_path, monkeypatch):
    class Mixin:
        def _init_worker_common(self):
            self.inited = True

    class Hooked(Mixin, Conn):
        pass

    monkeypatch.setenv(save_segs.ENV, "1")
    monkeypatch.setattr(save_segs, "_targets", lambda conn: {
        "connector_cls": type(conn), "staging": staging, "block_cls": Block, "pool_cls": Pool, "event": Event})
    assert save_segs.install(tmp_path, Mixin) and save_segs.install(tmp_path, Mixin)  # idempotent
    c = Hooked()
    c._init_worker_common()
    d = Hooked()
    d._init_worker_common()  # a second connector patches nothing twice
    assert c.inited and len([p for p in save_segs._PATCHED if p[1] == "_copy_in_place"]) == 1
    c._copy_in_place(None, range(0, 1), [], pack=True)
    lines = [json.loads(x) for x in next((tmp_path / "save_segs").glob("*.jsonl")).read_text().splitlines()]
    assert [x["op"] for x in lines] == ["save"]


def test_real_targets_match_the_wrappers():
    """The 600c499ab classes the wrappers reach: names, signatures and the fence's module-attribute calls."""
    try:
        from atom.kv_transfer.offload import _block_gpu_connector, atom_lmcache_staging
        from atom.kv_transfer.offload.kv_store import pool, worker
        from atom.kv_transfer.offload.mooncake_store import worker as mworker
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"atom does not import here: {exc!r}")
    K = worker.KVStoreOffloadConnector
    p = lambda f: list(inspect.signature(f).parameters)  # noqa: E731
    assert p(K._copy_in_place)[:4] == ["self", "run", "window", "block_ids"] and "pack" in p(K._copy_in_place)
    assert p(K._copy_draft_chunks)[:4] == ["self", "slots", "window", "block_ids"] and "pack" in p(K._copy_draft_chunks)
    assert p(K._put_chunks)[:6] == ["self", "client", "req", "run", "keys", "slots"]
    assert p(K._get_chunks)[:4] == ["self", "client", "keys", "slots"]
    assert p(pool.TransferSlotPool.acquire) == ["self", "region", "n"]
    assert p(_block_gpu_connector.BlockGPUConnector.batched_from_gpu)[:4] == ["self", "memory_objs", "starts", "ends"]
    src = inspect.getsource(worker)
    assert src.count("atom_lmcache_staging.fence_submitted_work(stream)") == 2
    assert atom_lmcache_staging.run_staged_pipeline.__globals__ is vars(atom_lmcache_staging)
    M = mworker.MooncakeStoreOffloadConnector
    assert save_segs._defining(M, "_put_chunks") is M and save_segs._defining(M, "_copy_in_place") is K
    assert save_segs._defining(M, "register_kv_caches") is K and save_segs._defining(M, "_do_save_req") is K
    assert getattr(M, "POOL_CLASS", None) is None or issubclass(M.POOL_CLASS, pool.TransferSlotPool)


def _segments(c, n):
    req = types.SimpleNamespace(req_id=1)
    t0 = time.perf_counter_ns()
    for i in range(n):
        slots = c._pool.acquire("save", 4)
        c._copy_in_place(None, range(i, i + 4), [], pack=True)
        c._put_chunks(None, req, range(i, i + 4), [], slots)
    return (time.perf_counter_ns() - t0) / n


def test_host_overhead_per_segment(tmp_path):
    """Host time the wrappers add a segment (acquire + in-place copy with its fence + put), copy and Store calls
    being no-ops; the two event records and the elapsed read are stand-ins here (on a GPU each is one HIP call)."""
    c = Conn()
    n, reps = 2000, 7
    base = [_segments(c, n) for _ in range(reps)]
    _patch(tmp_path)
    c2 = Conn()
    c2._tls_req = None
    stamped = [_segments(c2, n) for _ in range(reps)]
    over_us = (statistics.median(stamped) - statistics.median(base)) / 1000
    out = {"segments": n, "reps": reps, "base_ns_median": statistics.median(base),
           "stamped_ns_median": statistics.median(stamped), "overhead_us_per_segment": round(over_us, 2),
           "stamped_ns_min": min(stamped), "base_ns_min": min(base),
           "overhead_us_min_based": round((min(stamped) - min(base)) / 1000, 2),
           "lines": len(_lines(tmp_path))}
    dest = os.environ.get("SEGS_BENCH_OUT")
    if dest:
        Path(dest).write_text(json.dumps(out, indent=1) + "\n")
    print(out)
    assert out["lines"] == 2 * n * reps  # one copy + one put line a segment
    assert over_us < 300
