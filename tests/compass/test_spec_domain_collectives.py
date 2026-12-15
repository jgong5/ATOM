# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A collective whose group fills whole nodes of a scale-up domain, on a spec
that states the hop between them (`interconnect.intra_domain`): it pays that
hop's latency once, sends over it only the least of its bytes that must leave
a node under any algorithm, and the rest over the node's own hop.

An all-reduce, all-gather or reduce-scatter can combine or share a node's data
inside it first, so over `G` nodes of `L` ranks a rank sends `(G-1)/(N-1)` of
its least bytes across: a TP8 all-reduce over two MI455X trays sends a quarter
of its buffer across and one and a half inside, the hierarchical algorithm's
bytes and the flat least in all. An all-to-all's bytes each have their rank,
so `(N-L)/(N-1)` of them cross. On a switched node both shares leave by the
rank's one port in turn; on a fully connected node the in-node share moves
beside it. A group that straddles a node boundary unevenly, and a collective
of no kind, send every byte across, as before.

The hop's assumed rate is the slope of the 455 line's raw transfer curve
across B0 trays, so its price stays at or below every raw point, and a TP8
all-reduce across two trays at or below the 455 line's measured times, from
5 rows to 28 MiB.
"""

import json

import numpy as np
import pytest
from test_spec_domain_hop import (
    B0,
    DECODE,
    DOMAIN,
    LATENCY,
    NBYTES,
    NODE,
    PEAK,
    spec_with_hop,
    with_hop,
)

from atom.compass.backends.step_roofline import Module, StepRooflineBackend, _reads
from atom.compass.backends.work import (
    Collective,
    Work,
    all_to_all,
    allgather,
    allreduce,
    node_share,
    parts,
    reduce_scatter,
)
from atom.compass.fit import device
from atom.compass.spec import MachineSpec

DERATE = 0.58833
TRAY = B0["interconnect"]["intra_node"]
#: The node hop's and the domain hop's attainable rates on `spec_with_hop()`.
R_NODE = TRAY["link_bandwidth_bytes_per_s"] * TRAY["derate"]
R_DOMAIN = PEAK * DERATE


def comm(work, spec):
    got = parts(work, spec)
    return got["comm.latency"], got["comm.transfer"]


@pytest.mark.parametrize(("ranks", "nodes"), [(8, 2), (16, 4), (72, 18)])
def test_an_all_reduce_sends_across_only_its_node_s_share(ranks, nodes):
    per = ranks // nodes
    latency, seconds = comm(allreduce(ranks, NBYTES), spec_with_hop())
    # A node's partial sum leaves it once, spread over its ranks; the rest is
    # the in-node reduce-scatter and all-gather.
    across = 2 * (nodes - 1) / nodes * NBYTES / per
    inside = 2 * (per - 1) / per * NBYTES
    assert across + inside == pytest.approx(2 * (ranks - 1) / ranks * NBYTES)
    assert latency == LATENCY
    assert seconds == pytest.approx(across / R_DOMAIN + inside / R_NODE)


@pytest.mark.parametrize("kind", [allgather, reduce_scatter])
@pytest.mark.parametrize(("ranks", "nodes"), [(8, 2), (16, 4)])
def test_a_gather_or_scatter_sends_across_only_its_node_s_share(kind, ranks, nodes):
    per = ranks // nodes
    latency, seconds = comm(kind(ranks, NBYTES), spec_with_hop())
    across = (nodes - 1) / nodes * NBYTES / per
    inside = (per - 1) / per * NBYTES
    assert across + inside == pytest.approx((ranks - 1) / ranks * NBYTES)
    assert latency == LATENCY
    assert seconds == pytest.approx(across / R_DOMAIN + inside / R_NODE)


@pytest.mark.parametrize(("ranks", "nodes"), [(8, 2), (16, 4)])
def test_an_all_to_all_sends_every_byte_bound_for_another_node_across(ranks, nodes):
    per = ranks // nodes
    latency, seconds = comm(all_to_all(ranks, NBYTES), spec_with_hop())
    across = (ranks - per) / ranks * NBYTES
    inside = (per - 1) / ranks * NBYTES
    assert latency == LATENCY
    assert seconds == pytest.approx(across / R_DOMAIN + inside / R_NODE)


def test_the_split_never_prices_above_every_byte_across():
    spec = spec_with_hop()
    for ranks in range(8, 73, 4):
        for kind in (allreduce, allgather, reduce_scatter, all_to_all):
            work = kind(ranks, NBYTES)
            (c,) = work.comm
            assert 0 < node_share(c, ranks // 4) < 1
            assert comm(work, spec)[1] <= c.bytes / R_DOMAIN


@pytest.mark.parametrize(
    "work",
    [allgather(3, NBYTES), allreduce(6, NBYTES), Work(comm=(Collective(8, NBYTES),))],
    ids=["three-on-four", "six-on-four", "no-kind"],
)
def test_a_straddling_group_or_a_kindless_collective_sends_every_byte_across(work):
    spec = spec_with_hop()
    (c,) = work.comm
    assert comm(work, spec) == (LATENCY, c.bytes / (PEAK * (DERATE * 1)))
    reads = _reads(work, spec)["comm"]
    assert f"{NODE}.topology" not in reads and f"{NODE}.derate" not in reads


def test_a_fully_connected_node_moves_its_share_beside_the_port():
    document = with_hop()
    document["interconnect"]["intra_node"]["topology"] = "fully_connected"
    spec = MachineSpec.from_mapping(document)
    _, seconds = comm(allreduce(8, NBYTES), spec)
    across = NBYTES / 4 / R_DOMAIN
    inside = 1.5 * NBYTES / (R_NODE * 3)  # over its links to the tray's 3 others
    assert seconds == pytest.approx(max(across, inside))


def test_the_split_reads_the_node_hop_s_rate_and_not_its_latency():
    reads = _reads(allreduce(8, NBYTES), spec_with_hop())["comm"]
    assert {f"{NODE}.topology", f"{NODE}.derate", f"{DOMAIN}.link_latency_s"} <= {
        *reads
    }
    assert f"{NODE}.link_latency_s" not in reads


def test_a_tp8_step_term_carries_the_split():
    spec = spec_with_hop()
    o_proj = Module("o_proj", "gemm", (7168, 896), ranks=8, layer=0)
    (term,) = [
        t
        for t in StepRooflineBackend(spec, [o_proj]).price(DECODE).terms
        if t.name == "roofline.gemm"
    ]
    latency, seconds = comm(allreduce(8, 64 * 7168 * 2), spec)
    assert term.by_bound["comm.latency"] == pytest.approx(latency)
    assert term.by_bound["comm.transfer"] == pytest.approx(seconds)


#: One GPU pair's raw write across B0 trays, one segment, one in flight:
#: GB/s by MB (wuhuikx/LLM-Booster 716#issuecomment-7538473544). The 1 MB
#: point, 60 GB/s, is the fit's 12 us fixed cost and is left out of the fit.
RAW = {4: 271, 16: 624, 64: 929, 128: 1013, 256: 1059}
VALUES = json.loads((device.ASSUMED / "mi455x-b0.json").read_text())["values"]


def test_the_assumed_hop_rate_is_the_raw_curve_s_slope():
    n = np.array([mb * 1e6 for mb in RAW])
    t = n / np.array([gb * 1e9 for gb in RAW.values()])
    (fixed, per_byte), *_ = np.linalg.lstsq(
        np.vstack([np.ones_like(n), n]).T, t, rcond=None
    )
    fit = fixed + n * per_byte
    assert np.abs(fit / t - 1).max() < 0.003
    assert fixed == pytest.approx(11.2e-6, rel=0.01)
    assert VALUES[f"{DOMAIN}.derate"]["value"] == pytest.approx(
        1 / per_byte / PEAK, abs=1e-5
    )


def test_the_assumed_hop_prices_every_raw_point_at_or_below_its_time():
    latency = VALUES[f"{DOMAIN}.link_latency_s"]["value"]
    rate = PEAK * VALUES[f"{DOMAIN}.derate"]["value"]
    for mb, gb in {1: 60, **RAW}.items():
        n = mb * 1e6
        assert latency + n / rate <= n / (gb * 1e9)
    # Within 5% of the large writes, which the latency does not set.
    for mb in (128, 256):
        n = mb * 1e6
        assert latency + n / rate > 0.95 * n / (RAW[mb] * 1e9)


#: The 455 line's TP8 all-reduce across two B0 trays, in us, by buffer bytes
#: (crusoe agent_taskforce plan/k31_t1/OPT_REGISTRY.md, 2026-12-15): the
#: o_proj and its all-reduce in one launch at 5 / 8 / 20 / 40 rows of 7168
#: bf16, and aiter's custom all-reduce over symm_mem at 14 / 21 / 28 MiB.
ROWS_US = ((5, 7.4), (8, 7.7), (20, 9.1), (40, 11.4))
MIB_US = ((14, 43.0), (21, 58.0), (28, 66.0))
MEASURED_TP8 = {
    **{rows * 7168 * 2: us for rows, us in ROWS_US},
    **{mib << 20: us for mib, us in MIB_US},
}


def test_the_tp8_all_reduce_across_trays_prices_at_or_below_every_measured_time():
    document = with_hop(
        link_latency_s=VALUES[f"{DOMAIN}.link_latency_s"]["value"],
        link_bandwidth_bytes_per_s=PEAK,
        derate=VALUES[f"{DOMAIN}.derate"]["value"],
    )
    spec = MachineSpec.from_mapping(document)
    for nbytes, us in MEASURED_TP8.items():
        assert sum(comm(allreduce(8, nbytes), spec)) <= us * 1e-6
    # Every byte across, at the 256 MB point's rate, would grow faster than
    # the measured all-reduce does from 14 to 28 MiB and pass it near 150 MB;
    # the split grows slower.
    lo, hi = 14 << 20, 28 << 20
    slope = (MEASURED_TP8[hi] - MEASURED_TP8[lo]) * 1e-6 / (hi - lo)
    split = sum(comm(allreduce(8, hi), spec)) - sum(comm(allreduce(8, lo), spec))
    assert 1.75 / (PEAK * DERATE) > slope > split / (hi - lo)
