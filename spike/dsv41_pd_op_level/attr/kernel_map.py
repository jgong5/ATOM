# SPDX-License-Identifier: MIT
"""#5075 attribution: which op kind launches which kernel, from measure-ops points.

    python3 kernel_map.py OUT.json OPS_JSONL...

Each point line names its leaf's op and the kernels one eager call of it launched (`kernels`,
measure ops' kernel identity). Writes {kernel name: {op kind: points}}. Stdlib only.

#5384 (e): a MORI point's line names its kernel too, but P's units carry no MORI point (they ran on one card;
mori_p2's, on two, are not among the inputs), so MORI's intranode kernels are mapped to their kinds by name
(`MORI`), each as one point, and a point line's MORI kernels count as well where one is given.
"""
import json
import re
import sys
from collections import defaultdict

OP = re.compile(r'"op": "([^"]+)"')
KERNELS = re.compile(r'"kernels": (\[[^\]]*\])')

#: MORI's intranode kernels by name prefix, and the op kind each runs for (ATOM's EP dispatch and combine).
MORI = {
    "EpDispatchIntraNodeKernel": "mori.ops.dispatch_combine:EpDispatchCombineOp.dispatch",
    "EpCombineIntraNodeKernel": "mori.ops.dispatch_combine:EpDispatchCombineOp.combine",
}
KNOWN = ("EpDispatchIntraNodeKernel_fp8_ocp", "EpCombineIntraNodeKernel_bf16_nop2p")

out = defaultdict(lambda: defaultdict(int))
for k in KNOWN:
    out[k][next(v for p, v in MORI.items() if k.startswith(p))] += 1
for path in sys.argv[2:]:
    with open(path) as f:
        for text in f:
            op, ks = OP.search(text), KERNELS.search(text)
            if not op or not ks:
                continue
            for k in set(json.loads(ks.group(1))):
                out[k][op.group(1)] += 1
with open(sys.argv[1], "w") as f:
    json.dump({k: dict(v) for k, v in out.items()}, f, indent=0)
print(len(out), "kernels")
