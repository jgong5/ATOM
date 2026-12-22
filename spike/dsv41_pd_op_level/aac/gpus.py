"""gpus.py: inside a GPU container, the GPUs ROCR_VISIBLE_DEVICES names: their rocm-smi indexes (compass
--gpu), each one's RDMA device (the ionic NIC on its PCI switch, the nearest bus at or above the GPU's),
their NUMA node, and a NIC on that NUMA node, one none of them uses where there is one (the Store owner's). Prints one line:
`<indexes> <nics> <numa> <owner nic>`."""

import glob
import os
import re
import subprocess
from pathlib import Path

out = subprocess.run(
    ["rocm-smi", "--showuniqueid", "--showbus"], capture_output=True, text=True, check=True
).stdout
uid = {
    int(i): u.lower().lstrip("0")
    for i, u in re.findall(r"GPU\[(\d+)\].*?Unique ID: *(?:0x)?([0-9a-fA-F]+)", out)
}
bus = {
    int(i): int(b, 16)
    for i, b in re.findall(
        r"GPU\[(\d+)\].*?PCI Bus: *[0-9a-fA-F]+:([0-9a-fA-F]+):", out
    )
}
want = [
    u.removeprefix("GPU-").lower().lstrip("0")
    for u in os.environ["ROCR_VISIBLE_DEVICES"].split(",")
]
idx = [next(i for i, u in uid.items() if u == w) for w in want]
nics = {}
for d in glob.glob("/sys/class/infiniband/*"):
    pci = os.path.basename(os.path.realpath(f"{d}/device"))
    numa = int(Path(f"{d}/device/numa_node").read_text())
    nics[os.path.basename(d)] = (int(pci.split(":")[1], 16), numa)
mine = [
    min((b - bus[i], n) for n, (b, _) in nics.items() if b >= bus[i])[1] for i in idx
]
numa = nics[mine[0]][1]
local = [n for n, (_, m) in nics.items() if m == numa]
owner = max([n for n in local if n not in mine] or local)
print(",".join(map(str, idx)), ",".join(mine), numa, owner)
