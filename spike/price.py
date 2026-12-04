# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""How many link latencies a simulated DeepSeek-V4-Pro P/D transfer pays on
each in-tree file a V4 run can name, against what that file's fit counted.

    python3 spike/price.py REGIONS_JSON [LINK_JSON ...]

REGIONS_JSON is `spike/regions.py`'s line: V4-Pro's regions at DPA-TP8, fp8;
each LINK_JSON, an out-of-tree network file priced after the in-tree ones.
Stdlib only: `atom/compass/kv/transfer.py` is loaded by path. Prices #2341's
transfer, a 4096-token prompt, on each file's inter-node link: as run, under
(a) fits and replays counting the plan's writes, and under (b) one latency a
transfer.
"""

import importlib.util
import json
import math
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
BLOCKS = 4096 // 256  # #2341's prompt in V4's 256-token blocks
ENTRIES = 4096  # MooncakeConnector._MAX_RDMA_ENTRIES_PER_BATCH, an _RdmaBatch flush
#: `rdma_link.py fit` at 5f5cccf1a on #3051's record: "439 writes, 878
#: calls", the writes files whose sha256 is the derate's record.
RECORD = {
    "sha256:dfe10eb1bf596f9a77c38cff6e3a9419cd5ff1ccf447eb1a1283a367b3eb6c91": (
        439,
        878,
    )
}
FILES = [
    f"atom/compass/networks/{n}.json"
    for n in ("crs005-013-ionic", "nic-400g", "mi455x-scale-out")
] + [
    f"tests/compass/machines/{n}.json"
    for n in ("mi355x-crs005", "mi355x-gpu40", "mi355x-gpu45", "mi455-a0", "mi455-b0")
]


def transfer_module():
    spec = importlib.util.spec_from_file_location(
        "transfer", TREE / "atom/compass/kv/transfer.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["transfer"] = mod
    spec.loader.exec_module(mod)
    return mod


def main(regions_json: str, extra: list) -> None:
    tm = transfer_module()
    r = json.loads(Path(regions_json).read_text().strip().splitlines()[-1])
    plan = r["plan"]
    # The tip's _execute_block_slot_transfer: PAGE units and the SWA ring (the
    # whole slot, one ring id a request) in _RdmaBatch calls, then slot regions
    # and the staging row in one call.
    tip_calls = (
        lambda b: math.ceil((r["page_regions"] * b + r["swa_ring_regions"]) / ENTRIES)
        + 1
    )
    over = next(b for b in range(1, 10**6) if tip_calls(b) > 2)
    print(
        f"plan {plan}; regions: page {r['page_regions']}, swa ring {r['swa_ring_regions']}, "
        f"slot {r['slot_regions']}, staging {r['staging_unit_bytes']} B"
    )
    print(
        f"_rdma_write calls a transfer: f371241a0 2 (block call, slot call); tip at {BLOCKS} blocks "
        f"{tip_calls(BLOCKS)}, above 2 from {over} blocks ({over * r['block_size']} tokens)"
    )
    for path in FILES + extra:
        doc = json.loads((TREE / path).read_text())
        link, prov = doc["interconnect"]["inter_node"], doc["provenance"]
        lat, bw = (
            link["link_latency_s"],
            link["link_bandwidth_bytes_per_s"] * link["derate"],
        )
        origins = prov.get("origins", {})
        origin = origins.get("interconnect.inter_node.link_latency_s", {}).get(
            "origin", prov["origin"]
        )
        derate = origins.get("interconnect.inter_node.derate", {})
        run = tm.TransferModel(
            lat,
            bw,
            plan["block_bytes"],
            slot_bytes=plan["slot_bytes"],
            staging_bytes=plan["staging_bytes"],
            slot_after_blocks=plan["slot_after_blocks"],
        )
        writes = run.writes(BLOCKS)
        if origin == "probed" and "rdma_link.py fit" in prov.get("notes", ""):
            n_writes, n_calls = RECORD[derate["record"]]
            count = n_calls / n_writes  # fit subtracts the latency once a recorded call
            counts = f"one a _rdma_write call; record {n_calls}/{n_writes} = {count:g} a transfer"
        elif origin == "assumed":
            count, counts = None, "assumed, nothing fitted"
        elif origin == "probed" and "writes_fit.py" in prov.get(
            "authored_by", ""
        ) + prov.get("notes", ""):
            count, counts = 1, "one a transfer, first call start to last call end"
        else:
            raise SystemExit(
                f"{path}: a latency of origin {origin!r} this spike does not read"
            )
        nic = tm.TransferModel(lat, bw, 1, nic_bandwidth_bytes_per_s=bw).writes(
            run.bytes_moved(BLOCKS)
        )
        price = run.duration_s(BLOCKS)
        # (a): a per-call fit refits only where its record's calls differ from
        # the plan's writes, which needs the record; a per-transfer fit refitted
        # at `writes` latencies a transfer keeps its rate and splits its latency.
        a = (
            price
            if count in (None, writes)
            else price - (writes - 1) * lat if count == 1 else None
        )
        b = price - (writes - 1) * lat
        print(
            f"{path}: latency {lat * 1e3:.6f} ms ({origin}; counts {counts}); run pays {writes} = "
            f"{writes * lat * 1e3:.6f} ms of {price * 1e3:.4f} ms; more than counted: "
            f"{'yes' if count is not None and writes > count else 'no'}; "
            f"(a) {'needs the record' if a is None else 'unchanged' if a == price else f'{a * 1e3:.4f} ms'}; "
            f"(b) {b * 1e3:.4f} ms "
            f"(-{(price - b) / price:.2%}); nic_replay pays {nic}"
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
