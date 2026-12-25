# SPDX-License-Identifier: MIT
"""A pass timed with every stream on one hardware queue, a point apart.

`measure ops --one-queue` runs its measuring process under
``GPU_MAX_HW_QUEUES=1``, as a server's graph runs where HIP gave its side
stream the launch stream's queue (`bench.ops._hardware_queues`). Its
`--in-sequence` and `--region-units` points name ``queues`` 1, in their keys
too; a point on four hardware queues is as it was.
"""

import os

import pytest
from test_bench_in_sequence import REGION, records, stub
from test_bench_region_units import stub as region_stub

from compass.engines.atom.bench import ops
from compass.engines.atom.bench.ops import (
    _hardware_queues,
    _passed,
    _region_point,
    _sequence,
)
from compass.pricing.op.capture import decode


def passed():
    timer, _ = stub([[12.0, 90.0, 11.0, 13.0]], [130.0])
    return _passed(timer, decode(2), 8192, _sequence(REGION), records(), "target")


def regions():
    timer, _ = region_stub([[None, 50.0, 0.0, 70.0, 72.0, 71.0]])
    held = {"part": "target"}
    return _region_point(timer, decode(2), 8192, _sequence(REGION), records(), held)


@pytest.mark.parametrize("point", [passed, regions])
def test_a_pass_on_one_hardware_queue_is_a_point_apart(point, monkeypatch):
    monkeypatch.delenv("GPU_MAX_HW_QUEUES", raising=False)
    four = point()
    monkeypatch.setenv("GPU_MAX_HW_QUEUES", "1")

    one = point()

    assert "queues" not in four
    assert '"queues"' not in four["leaf"]
    assert one["queues"] == 1
    assert one["leaf"] != four["leaf"]
    del one["queues"]
    assert {k: v for k, v in one.items() if k != "leaf"} == {
        k: v for k, v in four.items() if k != "leaf"
    }


def test_the_measuring_processes_alone_run_on_one_queue(monkeypatch):
    monkeypatch.delenv("GPU_MAX_HW_QUEUES", raising=False)

    with _hardware_queues(True):
        inside = os.environ.get("GPU_MAX_HW_QUEUES")
    with _hardware_queues(False):
        without = os.environ.get("GPU_MAX_HW_QUEUES")

    assert (inside, without) == ("1", None)
    assert "GPU_MAX_HW_QUEUES" not in os.environ


def test_one_queue_times_a_pass(tmp_path):
    argv = ["--width", "2", "--context", "100", "--one-queue", "--cold-code"]
    argv += ["--llc-mib", "256", "--gpu", "0", "--store", str(tmp_path)]

    with pytest.raises(ValueError, match="name --in-sequence or --region-units"):
        ops.main([*argv, "--out", str(tmp_path)])
