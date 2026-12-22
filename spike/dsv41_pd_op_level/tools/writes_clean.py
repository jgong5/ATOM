"""writes_clean.py RECORD OUT: a copy of RECORD's producer writes files (*.writes.jsonl, same relative paths) under
OUT without the writes faster than the port's line rate (50 GB/s, the rate writes_fit.py reads from sysfs): physically
impossible, a mis-timed record. Prints each dropped write. writes_fit.py then fits OUT as it fits a record.
"""

import json
import sys
from pathlib import Path

LINE = 50e9
rec, out = Path(sys.argv[1]), Path(sys.argv[2])
kept = dropped = 0
for f in sorted(rec.rglob("*.writes.jsonl")):
    dst = out / f.relative_to(rec)
    dst.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for line in f.read_text().splitlines():
        w = json.loads(line)
        calls = w.get("rdma") or []
        if calls:
            s, e, n = (
                min(c[0] for c in calls),
                max(c[1] for c in calls),
                sum(c[2] for c in calls),
            )
            if e > s and n / ((e - s) / 1e9) > LINE:
                dropped += 1
                print(
                    f"dropped {f.relative_to(rec)}: hca {w.get('hca')} {n / 2**20:.1f} MiB in {(e - s) / 1e6:.3f} ms = {n / ((e - s) / 1e9) / 1e9:.1f} GB/s"
                )
                continue
        lines.append(line)
        kept += 1
    dst.write_text("\n".join(lines) + ("\n" if lines else ""))
print(f"kept {kept} writes, dropped {dropped}")
