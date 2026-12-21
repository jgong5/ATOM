# SPDX-License-Identifier: MIT
"""Replay a real run's step times on a simulated one, so both meet the same arrivals.

A real run's record directory holds its step record and either `ARRIVALS`,
the worker-clock time each request was sent, which `traffic` writes, or,
where `compass record` recorded it, `INTAKE_RECORD`, its frontend's HTTP
intake stamps. With `ARRIVALS`, the simulated run sends each request at its
offset from the first send, and `ReplayHost` ends its rank's step i at the
time, on the same offset, that the real rank's step i returned from its
forward, counting steps as `read` does. Without it, the simulated run is the
real one's graded client run (`EXPORT` beside the record, as `client.sh`
writes it) sent again by its own client, and the offsets run from that client
run's first HTTP intake, its warmup's where it has one (`graded_intake`), on
the real run, and from the simulated run's own first intake, which its
frontend stamps (`run._stamp_sim_intake`), on the simulated one; the steps
the real record holds before that intake, the engine's start and earlier
client runs', are left out. Either way the engine loop takes in arrivals and
schedules once the forward returns. Where the record stamps the engine's next
input pull after that return, the step's `out_s` is the real seconds from the
return to the pull, which the engine LP advances before it takes in arrivals;
without one it is None. A step the record has no line for ends the run: every
step after it would be refused too, so charging it 0 s and going on stops the
clock.

A replay holds only while both runs batch alike, under stated arrivals. Step i
ends at the real step i's return by index, so once the simulated run batches
otherwise its steps stand for other work. Under a closed-loop client, as
`client.sh` drives, any difference other than device time re-batches the
simulated run: the replay then measures how far the two schedules part, with
host time at its real value and the frontend as its run file prices it, at
nothing in the one `scripts/compass/parity_one_node.sh` writes, and measures no
model's error.
"""

import bisect
from pathlib import Path

from compass.cost.json_file import read_json
from compass.cost.records import (
    ARRIVALS,
    INTAKE_RECORD,
    LOCAL,
    app_call,
    read,
    served,
)
from compass.engines.atom.parity import client_run
from compass.engines.atom.runner.overrides import RunnerRefusal

SOURCE = "replay"
#: Where `client.sh` writes a client run's export, from its server's
#: directory, the parent of the step record.
EXPORT = Path("artifacts") / client_run.NAME


class ReplayHost:
    """One DP rank's real steps, in order, as the runner's host in place of
    `HostDeviceRecurrence`: `charge` makes step i end when real step i's
    forward returned, whatever the cost backend priced it at. A pipeline
    stage replays its own record, `stage` as `read` takes it. `intake`, the
    simulated run's own `INTAKE_RECORD`, set where the run installs it, places
    a record without `ARRIVALS` on its clock, read at the first `charge`."""

    def __init__(self, directory, dp_rank: int, stage: int = 0) -> None:
        self.source = f"{directory} stage {stage} dp{dp_rank}"
        directory = Path(directory)
        steps = read(directory, stage)[dp_rank]
        if (directory / ARRIVALS).exists():
            origin = min(read_json(directory / ARRIVALS)["sent_ns"])
            self.since = 0.0  # the simulated run's first send
        else:
            origin = graded_intake(directory)
            steps = [s for s in steps if s["t_enter_ns"] >= origin]
            self.since = None
        self.ends = [(s["t_exit_ns"] - origin) / 1e9 for s in steps]
        self.outs = [
            (s["t_pull_ns"] - s["t_exit_ns"]) / 1e9 if "t_pull_ns" in s else None
            for s in steps
        ]
        self.out_s = None  # the step `charge` last charged
        self.step = 0
        self.now = None  # the engine LP's clock, set where the run installs it
        self.intake = None

    def charge(self, batch, device_s: float, draft_s: float) -> float:
        """Seconds from now to the next step's real return; `out_s` becomes
        that step's."""
        i, self.step = self.step, self.step + 1
        if i >= len(self.ends):
            why = f"{self.source} has {len(self.ends)} steps, and this is step {i}"
            raise RunnerRefusal(f"{SOURCE}: {why}")
        if self.since is None:
            self.since = self._first_intake()
        self.out_s = self.outs[i]
        return max(0.0, self.since + self.ends[i] - self.now())

    def _first_intake(self) -> float:
        """The simulated run's first request intake, in seconds on its clock."""
        if self.intake is None:
            why = "the simulated run records no steps, so it stamps no intake"
        elif not (path := _lines(Path(self.intake))).is_file():
            why = f"the simulated run stamps no intake in {self.intake}"
        elif not (taken := request_intakes(path)):
            why = f"{path} stamps no request's intake before its first step"
        else:
            return taken[0] / 1e9
        raise RunnerRefusal(f"{SOURCE}: {self.source} holds no {ARRIVALS}, and {why}")


def graded_intake(directory) -> int:
    """The monotonic ns of the first HTTP intake (`request_intakes`) of the
    client run whose export is `EXPORT` beside the record at `directory`, its
    warmup's where it names one: the first after every step before that
    client run's first, on any DP rank, returned (`records.served`)."""
    directory = Path(directory)
    path = directory.parent / EXPORT
    if not path.is_file():
        raise ValueError(
            f"{directory} holds no {ARRIVALS}, and {path} names no client run "
            "to replay"
        )
    export = read_json(path)
    graded = {**export["requests"], **(export.get("warmup") or {})}
    steps = [s for rank in served(directory, [graded]).values() for s in rank]
    first = min(s["step"] for s in steps if s["client_run"] == 0)
    before = max((s["t_exit_ns"] for s in steps if s["step"] < first), default=-1)
    taken = request_intakes(directory / INTAKE_RECORD)
    if (k := bisect.bisect_right(taken, before)) == len(taken):
        raise ValueError(
            f"{directory / INTAKE_RECORD} stamps no request's intake after step "
            f"{first - 1}, the last before {path}'s client run"
        )
    return taken[k]


def request_intakes(path) -> list[int]:
    """Each request's intake among the HTTP intake stamps at `path`
    (`INTAKE_RECORD`), in ns, in order: its app call (`records.app_call`)."""
    apps, reads = [], []
    for line in Path(path).read_text().splitlines():
        _, _, kind, start, *_ = line.split()
        if kind == "app":
            apps.append(int(start))
        elif kind == "body":
            reads.append(int(start))
    apps.sort()
    calls = {app_call(apps, r) for r in reads}
    return sorted(calls - {None})


def _lines(path: Path) -> Path:
    """The file holding the stamp lines of `path`: while its server runs, the
    one ``<path>.local`` names (`run._LineFile`), else `path`."""
    local = path.with_name(path.name + LOCAL)
    return Path(local.read_text().strip()) if local.is_file() else path
