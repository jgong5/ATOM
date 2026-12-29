"""dry_fj.py OUTDIR: #6614's CPU dry run of `measure ops --fork-join` at 6614/region-check@7a539624ec
(owner instruction 170), never landed. torch.cuda and the bench's `_replay` are faked, so the pass's graphs
(forked, twin, slept, the new one-stream `inline`, and the stand-ins) are built and "timed" without a device,
up to where a real run's timing starts. Run once with the stand-ins (COMPASS_FORK_JOIN_STAND_INS unset) and once
without (empty, as run2.sh runs), checks the arms, writes each run's FORK_JOIN line as run2.sh's logs carry it
(OUTDIR/ia_t1.log, ib_t1.log), and exits 1 on a failed check."""

import contextlib
import json
import os
import sys
import types
from unittest import mock

import torch

side = types.ModuleType("compass.engines.atom.bench.side_kernels")


class FakeSide:
    def __init__(self, device, src):
        self.programs = 1024
        self.out = torch.empty(self.programs * 1024)
        self.src = src

    def spin(self, iters):
        pass

    def stream(self, blocks, offset=0):
        assert offset + blocks * 1024 * self.programs <= self.src.numel(), (
            blocks,
            offset,
        )

    def stream_bytes(self, blocks):
        return blocks * 1024 * self.programs * 4

    def max_blocks(self):
        return self.src.numel() // (1024 * self.programs)


side.SideKernels = FakeSide
sys.modules["compass.engines.atom.bench.side_kernels"] = side

from compass.engines.atom.bench import ops

ALONE = {}


def fake_ns(u):
    if u is None:
        return 100.0
    if isinstance(u, tuple):
        if u[0] == ops.SLEEP:
            return 300 + u[1] / 2.33
        if u[0] == ops.SPIN:
            return 800 + 12.0 * u[1]
        if u[0] == ops.STREAM:
            return 1500 + 1700.0 * u[1]
        return ALONE[u[0]][1]
    return (
        max(sum(fake_ns(x) for x in b) for b in u)
        + 5000
        + 0.7 * min(sum(fake_ns(x) for x in b) for b in u)
    )


def fake_replay(fn, calls, flush=None, stream=None, *a):
    for kwargs, _ in calls:  # run every unit once, as a capture would
        fn(**kwargs)
    tot = sum(fake_ns(kw["unit"]) for kw, _ in calls)
    return [tot / len(calls)] * 20


class FakeStream:
    cuda_stream = 0

    def wait_stream(self, other):
        pass


class Ctx:
    _forward_context = None

    @staticmethod
    def ForwardContext():
        return None


def main():
    side_leaves = ["q", "g1", "act", "g2"]
    main_leaves = ["router", "topk", "moe"]
    between = ["v", "norm", "attn", "mhc"]
    ns = {
        "q": 1500.0,
        "g1": 6000.0,
        "act": 1600.0,
        "g2": 6000.0,
        "router": 3000.0,
        "topk": 2000.0,
        "moe": 125000.0,
        "v": 0.0,
        "norm": 4000.0,
        "attn": 20000.0,
        "mhc": 5000.0,
    }
    kern = {
        "q": ["k"],
        "g1": ["k"],
        "act": ["k", "k2"],
        "g2": ["k"],
        "router": ["k"],
        "topk": ["k"],
        "moe": ["s", "a", "b"],
        "v": [],
        "norm": ["k"],
        "attn": ["k"],
        "mhc": ["k"],
    }
    for k, v in ns.items():
        ALONE[k] = ("op_" + k, v)
    timed, seen = [], {}

    def launch(s):
        seen[s] = seen.get(s, 0) + 1
        return (s, seen[s] - 1)

    for _ in range(40):
        timed += [launch(s) for s in between]
        timed.append(
            [[launch(s) for s in main_leaves], [launch(s) for s in side_leaves]]
        )
    stub = ops.Stub.__new__(ops.Stub)
    stub.streams = (FakeStream(), FakeStream())
    stub.runner = types.SimpleNamespace(device="cpu")
    stub.flush = torch.empty(512 * 2**20, dtype=torch.uint8)
    stub.kept = {k: (lambda **kw: None, [({}, "snap")]) for k in ns}
    fake_cuda = mock.patch.multiple(
        torch.cuda,
        Stream=FakeStream,
        stream=lambda s: contextlib.nullcontext(),
        current_stream=lambda: FakeStream(),
        synchronize=lambda: None,
        _sleep=lambda c: None,
    )
    with (
        fake_cuda,
        mock.patch.object(ops, "_replay", fake_replay),
        mock.patch.dict(sys.modules, {"atom.utils.forward_context": Ctx}),
        mock.patch("atom.utils.forward_context", Ctx, create=True),
    ):
        out = stub.fork_join(timed, ALONE, kern, rounds=6)
    sides = sum(ns[s] for s in side_leaves)
    print("real side ns", sides, "side alone by arm", out["side_alone_ns"])
    for k, a in out["arms"].items():
        print(k, "nodes", a["nodes"], "per region", round(a["per_region_ns"][0], 1))
    return out, sides


def check(out, sides, stand_ins):
    bad = []
    arms = set(out["arms"])
    want = {"forked", "twin", "slept", "inline"} | (
        {"sleepn", "spin", "stream"} if stand_ins else set()
    )
    if arms != want:
        bad.append(f"arms {sorted(arms)} != {sorted(want)}")
    inline = out["arms"]["inline"]["per_region_ns"][0]
    if abs(inline - sides) > 1:  # one stream: the side branch adds whole
        bad.append(f"inline per region {inline} != side branch {sides}")
    if "inline" in out["side_alone_ns"]:
        bad.append("side_alone_ns has inline")
    if out["arms"]["inline"]["nodes"] != out["arms"]["forked"]["nodes"]:
        bad.append(
            f"inline nodes {out['arms']['inline']['nodes']} != forked {out['arms']['forked']['nodes']}"
        )
    return bad


if __name__ == "__main__":
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    fails = []
    for name, value in (("ia_t1", None), ("ib_t1", "")):
        if value is None:
            os.environ.pop("COMPASS_FORK_JOIN_STAND_INS", None)
        else:
            os.environ["COMPASS_FORK_JOIN_STAND_INS"] = value
        out, sides = main()
        bad = check(out, sides, stand_ins=value is None)
        print(name, "checks:", "ok" if not bad else bad)
        fails += bad
        out = {k: v for k, v in out.items() if k != "twin_leaves"} | {
            "shape": "decode B=1"
        }
        with open(os.path.join(outdir, name + ".log"), "w") as f:
            f.write("FORK_JOIN " + json.dumps(out) + "\n")
    sys.exit(1 if fails else 0)
