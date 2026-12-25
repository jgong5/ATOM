# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""loops.py PCI_BUS: three 30 s loops on that card; each prints its span and the rate over its last 20 s:
a BF16 matmul, a memory copy, and arithmetic with no matrix instruction."""

import sys
import time

import torch

card = torch.cuda.get_device_properties(0)
assert f"{card.pci_domain_id:04x}:{card.pci_bus_id:02x}:00.0" == sys.argv[1]
a, b, c = (torch.rand(8192, 8192, device="cuda", dtype=torch.bfloat16) for _ in "abc")
big = torch.zeros(2**33, dtype=torch.uint8, device="cuda")
other = torch.empty_like(big)
x = torch.rand(2**26, device="cuda") + 1
y = torch.empty_like(x)
LOOPS = {  # name: (one launch, its work, unit)
    "matmul": (lambda: torch.mm(a, b, out=c), 2 * 8192**3 / 1e12, "TFLOP/s"),
    "copy": (lambda: other.copy_(big), 2 * 2**33 / 1e9, "GB/s read and written"),
    "lgamma": (lambda: torch.lgamma(x, out=y), 2**26 / 1e9, "G elements/s"),
}
for name, (launch, work, unit) in LOOPS.items():
    time.sleep(10)
    start, done = time.time(), []
    while time.time() < start + 30:
        for _ in range(20):
            launch()
        torch.cuda.synchronize()
        done.append(time.time())
    late = [t for t in done if t > start + 10]
    rate = 20 * work * (len(late) - 1) / (late[-1] - late[0])
    first = 20 * work / (done[1] - done[0])
    print(
        name,
        start + 10,
        done[-1],
        f"{rate:.4g} {unit}, {first:.4g} at the start",
        flush=True,
    )
