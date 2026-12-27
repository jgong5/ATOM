# SPDX-License-Identifier: MIT
"""`compass run`: one simulated instance's server, its coverage check before
the server starts, and what run.json records for grading once it stops.

The server is planted: it leaves a step record written by hand and copies a run
summary into its out_dir; the summary after a refused step is written as
`test_refused_step_continues.py` drives one, under a stub that refuses decodes.
"""

import dataclasses
import json
import os
import sys

import platforms
import pytest
import torch
from installed_run import _installed
from test_dp_step_max import runner
from test_drive_runfile import build
from test_memory_readings import ASSUMED, DOCUMENT, READINGS
from test_refused_step_continues import drive, finish
from test_refused_step_continues import run_file as refusing_run_file

from compass.core.clock import RefusalTally
from compass.cost.records import RUN_FILE, RUN_JSON
from compass.cost.resolver import CostRefused, Refusal
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.drive import serve
from compass.pricing.step.step_stub import Coefficients, StepStubBackend

#: run.json's identity, as `serve` writes it once its server stops.
IDENTITY = {
    "host_key": {"model": "sha256:c0f1", "host_cpu": "a host CPU", "atom": "5ca1"},
    "source": {"revision_kind": "tree", "revision": "5ca1ab1e"},
}
#: A planted server: it writes the record `PLANTED_RECORD` names where the
#: driver's step record goes, answers ``/health`` once and exits.
RECORDING = """\
import http.server, os, shutil, sys
shutil.copytree(os.environ["PLANTED_RECORD"], os.environ["ATOM_COMPASS_PARITY_RECORD"])

class Health(http.server.BaseHTTPRequestHandler):
    answered = False

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        Health.answered = True

port = int(sys.argv[sys.argv.index("--server-port") + 1])
server = http.server.HTTPServer(("127.0.0.1", port), Health)
server.timeout = 60
server.handle_timeout = lambda: sys.exit("no GET in 60 s")
# Another process may connect first, and ask for nothing.
while not Health.answered:
    server.handle_request()
"""
#: `RECORDING`, which first copies the summary `PLANTED_SUMMARY` names as client
#: run 0's into the out_dir of the run file it is handed.
PLANTED = (
    "import json, os, shutil, sys\n"
    'run = json.load(open(sys.argv[sys.argv.index("--compass-run") + 1]))\n'
    'first = os.path.join(run["out_dir"], "client-0")\n'
    "os.makedirs(first)\n"
    'shutil.copy(os.environ["PLANTED_SUMMARY"], first)\n' + RECORDING
)


def plant_module(tmp_path, monkeypatch, source: str) -> None:
    """`serve`'s server, the module ``planted`` holding `source`: run as
    ATOM's server is, ``python -m``, from a path the server inherits."""
    (tmp_path / "planted.py").write_text(source)
    monkeypatch.setattr(serve, "SERVER", (sys.executable, "-m", "planted"))
    path = [str(tmp_path), os.environ.get("PYTHONPATH")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, path)))
    # A test may plant another source in its place before the server starts.
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")


def steps(tmp_path):
    """A server's step record: one rank's prefill and the decode after it."""
    directory = tmp_path / "steps"
    directory.mkdir()
    lines = [
        {"step": n, "dp_rank": 0, "is_dummy_run": False, "rows": rows}
        for n, rows in enumerate(([[8, 8, False]], [[1, 9, True]]))
    ]
    written = "".join(json.dumps(line) + "\n" for line in lines)
    (directory / "dp0.jsonl").write_text(written)
    (directory / "dp0.engine.json").write_text("{}")
    return directory


def stub(tmp_path):
    path = tmp_path / "stub.json"
    path.write_text(json.dumps(dataclasses.asdict(Coefficients())))
    return str(path)


def flags(tmp_path, *backend, atom=()):
    """`compass run`'s arguments, the suite's machine and the store with
    `backend`'s flags, out to ``out``, serving the model in `tmp_path`."""
    common = platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)
    common += ["--store", str(tmp_path / "store"), "--out", str(tmp_path / "out")]
    return [*backend, *common, "--", "--model", str(tmp_path), *atom]


class NoDecode(StepStubBackend):
    """The stub, refusing each step with no prefill."""

    def price(self, batch_view):
        if not batch_view.prefill:
            raise CostRefused(batch_view, [Refusal("step-stub", "no decode")])
        return super().price(batch_view)


def refused_summary(directory, monkeypatch):
    """The run summary written after a refused step, in `directory`."""
    directory.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(torch.distributed, "all_reduce", None)
        run = refusing_run_file(directory, patch)
        r = runner(NoDecode())
        drive(r)
        finish(patch, directory, run, r)
    return directory / compass_run.SUMMARY_FILE


def plant(tmp_path, monkeypatch, steps, summary) -> None:
    """Serve from the planted server, which writes the record `steps` and
    client run 0's summary `summary`."""
    plant_module(tmp_path, monkeypatch, PLANTED)
    monkeypatch.setattr(serve, "identity", lambda *args: IDENTITY)
    monkeypatch.setenv("PLANTED_RECORD", str(steps))
    monkeypatch.setenv("PLANTED_SUMMARY", str(summary))


def unstarted(*args, **kwargs):
    raise AssertionError("a server started")


@pytest.mark.parametrize("backend", ["--step-stub", "--step-linear"])
def test_coverage_with_a_backend_that_has_no_check_refuses_naming_it(tmp_path, backend):
    argv = flags(tmp_path, backend, "k", "--coverage", str(tmp_path))

    with pytest.raises(ValueError, match=f"^--coverage: {backend} has no coverage"):
        drive_run.main(argv)
    assert not (tmp_path / "out").exists()


def test_run_json_records_the_summarys_refusals_the_roofline_and_the_backend(
    tmp_path, monkeypatch
):
    summary = refused_summary(tmp_path / "authority", monkeypatch)
    plant(tmp_path, monkeypatch, steps(tmp_path), summary)

    drive_run.main(flags(tmp_path, "--step-stub", stub(tmp_path), "--step-roofline"))

    out = tmp_path / "out"
    written = json.loads((out / RUN_JSON).read_text())
    handed = json.loads((out / RUN_FILE).read_text())
    refusals = json.loads(summary.read_text())["schedule"]["refusals"]
    assert written["refusals"] == refusals
    assert [reason for reason, _ in refusals["reasons"]] == [
        "cost:step-stub: no decode"
    ]
    assert written["run_file"] == handed and handed["out_dir"] == str(out)
    assert written["step_roofline"] is handed["step_roofline"] is True
    assert written["skip"] == [] and written["coverage"] is None
    provenance = handed["backend"] | {"memory_readings_assumed": []}
    assert written["provenance"] == provenance
    assert written["host_key"] == IDENTITY["host_key"]


#: The planted server, which also hands in the engine's memory as
#: `PLANTED_HAND_IN` holds it.
HANDING_IN = (
    "import json, os, shutil, sys\n"
    'run = json.load(open(sys.argv[sys.argv.index("--compass-run") + 1]))\n'
    'shutil.copy(os.environ["PLANTED_HAND_IN"], run["out_dir"])\n'
) + PLANTED


def test_run_json_names_the_assumed_memory_readings_its_engine_read(
    tmp_path, monkeypatch
):
    # The engine's hand-in, as a worker installed from an assumed entry writes it.
    worker = tmp_path / "worker"
    worker.mkdir()
    readings = dict(READINGS[1], assumed=ASSUMED)
    memory = _installed(monkeypatch, worker, eager=True, readings=readings)
    monkeypatch.delenv(compass_run.ENV)
    run = {"out_dir": str(worker)}
    compass_run._hand_in(run, "engine", [], memory=memory.compass_memory)
    (tmp_path / "authority").mkdir()
    summary = tmp_path / "authority" / compass_run.SUMMARY_FILE
    summary.write_text(json.dumps({"schedule": {"refusals": RefusalTally().record()}}))
    plant(tmp_path, monkeypatch, steps(tmp_path), summary)
    (tmp_path / "planted.py").write_text(HANDING_IN)
    hand_in = worker / compass_run.LP_FILE.format("engine")
    monkeypatch.setenv("PLANTED_HAND_IN", str(hand_in))

    drive_run.main(flags(tmp_path, "--step-stub", stub(tmp_path)))

    out = tmp_path / "out"
    written = json.loads((out / RUN_JSON).read_text())
    handed = json.loads((out / RUN_FILE).read_text())
    provenance = handed["backend"] | {"memory_readings_assumed": [ASSUMED]}
    assert written["provenance"] == provenance


#: The planted server, which also writes the arguments it was started with to
#: the file `PLANTED_ARGV` names.
SEEING = (
    "import json, os, sys\n"
    'json.dump(sys.argv[1:], open(os.environ["PLANTED_ARGV"], "w"))\n'
) + PLANTED


def deployed(tmp_path, monkeypatch, summary):
    """A deployment's directory as `deploy.sh` leaves it before its instances
    start: its run file, with both engines' hand-ins beside it, each from an
    entry assumed as its side names; returns the run file's path."""
    d = tmp_path / "deployment"
    d.mkdir()
    run = build(tmp_path, "--step-stub", stub(tmp_path))
    run |= {"out_dir": str(d), "clock_endpoint": "tcp://127.0.0.1:1"}
    (d / RUN_FILE).write_text(json.dumps(run))
    for side in ("P", "D"):
        hand_in = {"refusals": [], "memory": {"assumed": f"assumed on {side}"}}
        (d / compass_run.LP_FILE.format(f"engine-{side}")).write_text(
            json.dumps(hand_in)
        )
    plant(tmp_path, monkeypatch, steps(tmp_path), summary)
    (tmp_path / "planted.py").write_text(SEEING)
    monkeypatch.setenv("PLANTED_ARGV", str(tmp_path / "argv.json"))
    return d / RUN_FILE
