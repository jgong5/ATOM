"""store_entry.py OUT REAL CAPACITY: the mooncake_store entry of record REAL (a deploy.sh record's real/), as the
complete case's x8p16d/tools/store_entry_x8.py fits it: this tree's `step_linear_fit.fit_offload` on the P log's
[OFFLOAD-SAVE-PROF] / [OFFLOAD-LOAD-PROF] lines (OFFLOAD_PROFILE=1), with the Store master's flags (store.sh's, at
the record's master address) and its capacity, CAPACITY bytes. The record logs at INFO, so no [OFFLOAD-LOOKUP]
line: lookup_s is the complete case's, borrowed and stated so. The entry states no client runs: a search's
deployment runs one client run on a Store it never empties. Run with PYTHONPATH=<tree>.
"""

import json
import re
import sys
from pathlib import Path

from atom.compass.backends import step_linear_fit as f

#: The complete case's lookup_s (x8p16d/sim_inputs/mooncake_store_entry.json: PerryZhang01's g08 fit3802).
LOOKUP_S = [0.00037154573629427667, 2.2528892989848617e-06]

out, rec, cap = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
logs = [
    str(p / "server.log")
    for p in [rec / "prefill", *sorted(rec.glob("prefill[0-9]*"))]
    if (p / "server.log").is_file()
]
text = Path(logs[0]).read_text(errors="replace")
m = re.search(
    r"Mooncake Store offload worker rank=\d+ world=\d+: .*? master=(\S+):(\d+) ", text
)
if not m:
    sys.exit(f"no Store worker line in {logs[0]}")
host, port = m[1], int(m[2])
master = (
    f"--rpc_port={port} --rpc_thread_num=32 --enable_http_metadata_server=true "
    f"--http_metadata_server_host={host} --http_metadata_server_port={port + 29} --metrics_port={port + 39} "
    "--default_kv_lease_ttl=10000 --eviction_high_watermark_ratio=0.90 --eviction_ratio=0.05 "
    "--allocation_strategy=random --memory_allocator=offset --client_ttl=10"
).split()
f.STORE_LINE = re.compile(r"\[OFFLOAD-(SAVE-PROF|LOAD-PROF)\] (.*)")
f.STORE_LAWS = {k: v for k, v in f.STORE_LAWS.items() if k != "LOOKUP"}
entry, report = f.fit_offload(logs, master, cap)
entry["lookup_s"] = LOOKUP_S
entry["fit"]["lookup_s"] = {
    "borrowed_from": "the complete case's x8p16d/sim_inputs/mooncake_store_entry.json (PerryZhang01's g08 fit3802)",
    "why": "the record ran at INFO: no [OFFLOAD-LOOKUP] call lines",
}
out.write_text(json.dumps(entry) + "\n")
for name, fit in report.items():
    print(
        f"{name}: {json.dumps(entry.get(name))} samples {fit.get('samples')} dropped {fit.get('dropped')}"
    )
print(f"lookup_s: {json.dumps(entry['lookup_s'])} (borrowed)")
print(f"capacity: {cap} B; master {host}:{port}; logs {logs}")
