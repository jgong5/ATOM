#!/usr/bin/env python3
"""Perry's cell B (DeepSeek-V4.1-Flash 1P1D / 2P1D, IRSW4) laid out as spike/cells/_pd_m3.sh reads a record, stdlib only,
run where the sources are (g08 /var/tmp/perzhang_cellb2).

cellb_in.py OUT RECORD POINT: one graded point. OUT/env.txt, OUT/deploy_cmd.txt: the record's own (RECORD/logs/).
OUT/store_cap_mounted.txt: the Store capacity mounted before POINT (RECORD/logs/store_before_POINT.txt). OUT/client_cmd.txt:
POINT's client run (RECORD/POINT/artifacts/client_run.json's aiperf arguments) as a client.sh command: --agentx at its
concurrency, duration and warmup requests per lane, and the recording kit's AIPERF_EXTRA_ARGS with its dataset entries,
failure threshold and random seed, as POINT's aiperf.log shows the command. Its OUT is RECORD/real, the deployment's,
which _pd_m3.sh replaces with the sim's.

cellb_in.py --shared OUT SIM TOPOLOGIES: what every graded cell B sim shared, from SIM, one of them (a run of the graded
recipe at 7df2238af: its sim.log names the network file g08-gpuwrite-w1, which is not readable here). OUT/link.json: a
network file holding SIM's priced inter-node link (SIM/deploy/run_file.json's machine.interconnect.inter_node);
OUT/mooncake_store_entry.json: SIM's Store entry; OUT/<topology>.json: TOPOLOGIES' files, the COMPASS_TOPOLOGY files the
IRSW4 package ships.
"""
import json
import os
import re
import shlex
import shutil
import sys


def point(out, rec, pt):
    os.makedirs(out, exist_ok=True)
    for f in ("env.txt", "deploy_cmd.txt"):
        shutil.copyfile(os.path.join(rec, "logs", f), os.path.join(out, f))
    cap = re.search(r"^capacity: (\d+) B .* mounted", open(os.path.join(rec, "logs", f"store_before_{pt}.txt")).read(), re.M)
    open(os.path.join(out, "store_cap_mounted.txt"), "w").write(cap[1] + "\n")
    a = json.load(open(os.path.join(rec, pt, "artifacts", "client_run.json")))["arguments"]
    assert a["scenario"] == "inferencex-agentx-mvp" and a["phases.profiling.timing_mode"] == "agentic_replay", a
    extra = ["--stats-interval", "30", "--failed-request-threshold", str(a["phases.profiling.failed_request_threshold"]),
             "--num-dataset-entries", str(a["datasets.main.entries"]), "--slice-duration", "1.0",
             "--tokenizer-trust-remote-code", "--random-seed", str(a["datasets.main.random_seed"])]
    cmd = ["env", "AIPERF_EXTRA_ARGS=" + " ".join(extra), "HARNESS_PYTHON=-", "/rec/scripts/compass/client.sh",
           os.path.join(rec, "real"), "--agentx", "--concurrency", str(a["phases.profiling.concurrency"]),
           "--duration", str(int(a["phases.profiling.duration"])),
           "--warmup-per-lane", str(a["phases.profiling.warmup_requests_per_lane"]), "--stop"]
    open(os.path.join(out, "client_cmd.txt"), "w").write(" ".join(map(shlex.quote, cmd)) + "\n")
    print(out, cap[1], " ".join(cmd[3:]))


def shared(out, sim, topologies):
    os.makedirs(out, exist_ok=True)
    link = json.load(open(os.path.join(sim, "deploy", "run_file.json")))["machine"]["interconnect"]["inter_node"]
    fields = ("link_bandwidth_bytes_per_s", "link_latency_s", "derate")
    net = {"schema_version": 1, "name": "g08-gpuwrite-w1", "provenance": {
        "authored_by": "spike/cellb_in.py", "date": "2026-12-16", "origin": "probed",
        "origins": {f"interconnect.inter_node.{f}": {"origin": "probed"} for f in fields},
        "notes": f"the inter-node link the graded cell B sims priced, as {sim}/deploy/run_file.json holds it"},
        "interconnect": {"inter_node": {f: link[f] for f in fields}}}
    json.dump(net, open(os.path.join(out, "link.json"), "w"), indent=1)
    shutil.copyfile(os.path.join(sim, "mooncake_store_entry.json"), os.path.join(out, "mooncake_store_entry.json"))
    for f in sorted(os.listdir(topologies)):
        if f.endswith(".json"):
            shutil.copyfile(os.path.join(topologies, f), os.path.join(out, f))
    print(out, net["interconnect"]["inter_node"])


if sys.argv[1] == "--shared":
    shared(*sys.argv[2:5])
else:
    point(*sys.argv[1:4])
