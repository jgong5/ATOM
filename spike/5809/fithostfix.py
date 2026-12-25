# SPDX-License-Identifier: MIT
"""fithostfix.py REFIT REC -- compass ARGS...: `compass fit host` (ARGS) with the decode API loop's terms replaced by
REFIT's REC row, as /share_nfs/xingjche/c512opt/bin/fithostfix.py did on 2026-12-05 for the k768_3P2D cell's decode
host law 2dca44a29192, ported to the tip's module names (compass.pricing.step.fit.host, compass.tools.cli):
http_stream.per_event_s, and http_intake.fixed_s and per_byte_s, from the plain least squares of the loop thread's CPU
over the record's loaded 10 s windows (REFIT, analysis/loop_refit.json); idle_s kept, at most fixed_s. The fit's own
terms double count the loop (its intake CPU holds the SSE events sent meanwhile). The report keeps both under
xingjche_loop_refit. Spike only: the hand fix stays out of the tree."""
import json
import sys

refit, rec = sys.argv[1], sys.argv[2]
assert sys.argv[3] == "--"
row = json.load(open(refit))[rec]
import compass.pricing.step.fit.host as H

fitted = H.host_laws


def host_laws(*a, **k):
    host, report = fitted(*a, **k)
    was = {"http_stream": dict(host["http_stream"]), "http_intake": dict(host["http_intake"])}
    host["http_stream"]["per_event_s"] = row["per_event_s"]
    intake = host["http_intake"]
    intake["fixed_s"], intake["per_byte_s"] = row["per_request_s"], row["per_byte_s"]
    intake["idle_s"] = min(intake["idle_s"], intake["fixed_s"])
    report["xingjche_loop_refit"] = {"record": rec, "refit": row, "was": was,
                                     "now": {"http_stream": dict(host["http_stream"]), "http_intake": dict(intake)}}
    return host, report


H.host_laws = host_laws
from compass.tools.cli import main

main(sys.argv[4:])
