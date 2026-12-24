# SPDX-License-Identifier: MIT
"""procmon.py OUT CTR [EVERY_S]: on the node, every EVERY_S seconds (default 2) the CPU seconds so far (utime + stime)
of every process in podman container CTR's pid namespace, as JSONL rows {"t": unix time, "cpu": {host pid: s}}; a
process's first sight also writes {"t", "pid", "nspid" (its pid in the container), "ppid", "cmd"}. Ends when the
container does. Run it outside the lane's CPU set. For jgong5/ATOM#5758 (spike-only, stdlib only)."""

import json
import os
import subprocess
import sys
import time


def main() -> None:
    out, ctr = sys.argv[1], sys.argv[2]
    every = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    init = subprocess.run(["podman", "inspect", "-f", "{{.State.Pid}}", ctr], capture_output=True, text=True,
                          check=True).stdout.strip()
    ns = os.readlink(f"/proc/{init}/ns/pid")
    tick = os.sysconf("SC_CLK_TCK")
    seen = set()
    with open(out, "a") as f:
        while os.path.exists(f"/proc/{init}"):
            t = time.time()
            cpu = {}
            for pid in os.listdir("/proc"):
                if not pid.isdigit():
                    continue
                try:
                    if os.readlink(f"/proc/{pid}/ns/pid") != ns:
                        continue
                    with open(f"/proc/{pid}/stat") as g:
                        st = g.read()
                    rest = st[st.rindex(")") + 2:].split()
                    cpu[pid] = round((int(rest[11]) + int(rest[12])) / tick, 2)
                    if pid not in seen:
                        seen.add(pid)
                        with open(f"/proc/{pid}/cmdline", "rb") as g:
                            cmd = g.read().replace(b"\0", b" ").decode(errors="replace").strip()[:600]
                        with open(f"/proc/{pid}/status") as g:
                            nspid = [ln.split()[-1] for ln in g if ln.startswith("NSpid:")]
                        f.write(json.dumps({"t": t, "pid": int(pid), "nspid": int(nspid[0]) if nspid else None,
                                            "ppid": int(rest[1]), "cmd": cmd}) + "\n")
                except (OSError, ValueError, IndexError):
                    continue
            f.write(json.dumps({"t": round(t, 3), "cpu": cpu}) + "\n")
            f.flush()
            time.sleep(max(0.0, every - (time.time() - t)))


if __name__ == "__main__":
    main()
