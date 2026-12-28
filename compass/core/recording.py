# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The recording authority every engine's simulated run is served by, and
`serve`, which hosts one on its own until the run ends.

An engine's adapter subclasses `RecordingAuthority` to write what it records
beside the step table: at each client run's end (`client_run_ended`), on an
early end (`ended_early`) and at the end (`write_at_end`).
"""

import json
import math
import threading
import time
from pathlib import Path

from compass.core import clock_transport
from compass.core.clock.authority import (
    NER_WIDE,
    PP_QUIET,
    ROUTER_CAUSE,
    TAR,
    TAR_CUT,
    ClockAuthority,
    Released,
)
from compass.core.clock.channels import FRONTEND, TRAFFIC
from compass.core.runfile import LOCAL_GRANTS, SELECT_SERVE, WIDE_LOCAL_GRANTS
from compass.core.step_table import StepTable
from compass.core.switches import switch_on

STEP_TABLE_FILE = "step_table.txt"
#: The endpoint a standalone authority serves at, written to its out_dir.
AUTHORITY_FILE = "authority_endpoint.txt"
#: The wall seconds `serve` gives the finish's replies to go out. Each fits its
#: socket's buffer, so only a peer that reads nothing can hold one longer.
LAST_REPLIES_S = 10.0


def write_whole(path: Path, text: str) -> None:
    """Write `path` whole or not at all, so a reader that polls for it never
    reads it part-written."""
    part = path.with_name(path.name + ".part")
    part.write_text(text)
    part.replace(path)


class RecordingAuthority(ClockAuthority):
    """The authority, recording the step table: a row per grant, each step an
    LP took on its own below a ceiling included, and a row per message each
    releases, from the receiver's clock before that grant to
    the message's arrival; and the wall time of each client run, from its
    client's first request in `starts` to its end in `ends`, which `wall`
    sums; the finish sets `finished` and `done`. Each client run that ends
    before the last writes the step table so far. A frontend's TAR to ``+inf``
    before the finish is a stop: it registers that frontend's send log,
    finishes the run there and sets `stopped`. Every LP but the client is
    granted ``+inf``, and the client too while a client run is open, from its
    bind to its end; outside one it holds no connection. Each such grant
    releases every message registered for its receiver, and to a member also
    those a park or a call of later rounds held for it. A stop with none open,
    on a server whose ``client_runs`` is ``null``, sets `stopped_whole`: the
    run ended as its run file says, as at the finish.

    Built from the run file, its channel table and members, and the
    configuration that heads the step table."""

    #: Its rows hold no sends: the authority keeps none for it (`ClockAuthority`).
    reads_sent = False

    def __init__(self, run: dict, table, members, configuration: dict) -> None:
        self.steps = StepTable(json.dumps(configuration, sort_keys=True))
        self.run = run
        self.finished = None
        self.starts, self.ends = [], []
        self.stopped = self.stopped_whole = self.client_run_open = False
        self.done = threading.Event()
        self.serving = None  # its server's lock, held from a request to its replies
        self.refusal = None  # the frame that refused the run, once one has
        self._clock_before = {}  # LP -> its clock before its latest grant
        # A rerun into the same out_dir starts from none of the last run's table.
        Path(run["out_dir"], STEP_TABLE_FILE).unlink(missing_ok=True)
        count = run.get("client_runs", 1)
        local = run.get(LOCAL_GRANTS, True)
        wide = run.get(WIDE_LOCAL_GRANTS, False)
        select = run.get(SELECT_SERVE, False)
        for key, value in (
            (LOCAL_GRANTS, local),
            (WIDE_LOCAL_GRANTS, wide),
            (SELECT_SERVE, select),
        ):
            if not isinstance(value, bool):
                raise TypeError(
                    f"the run file's {key} is {value!r}; it is true or false"
                )
        super().__init__(
            table,
            timeline=self,
            members=members,
            bound_s=run["bound_s"],
            client=TRAFFIC,
            client_runs=math.inf if count is None else count,
            ceilings=local,
            wide_ceilings=wide,
            # The authority's opt-in switches, read here: the clock package
            # reads no environment.
            pp_quiet=switch_on(PP_QUIET),
            ner_wide=switch_on(NER_WIDE),
            tar_cut=switch_on(TAR_CUT),
            router_cause=switch_on(ROUTER_CAUSE),
        )

    def record(self, lp, time_from, time_to, kind, recovered, released=(), *_):
        self._clock_before[lp] = time_from
        # `StepTable.record`'s rows, appended here: a row per step of every LP,
        # a few a request (jgong5/ATOM#5151).
        row = self.steps.rows.append
        row((lp, time_from, time_to, kind, "", "", "recovered" * recovered))
        for ch, seq, arrival in released:
            # From the receiver's clock as the grant found it.
            row((lp, time_from, arrival, "release", ch, seq, ""))

    def on_bind(self, lp):
        self.client_run_open |= lp == TRAFFIC
        return super().on_bind(lp)

    def on_request(
        self,
        lp,
        kind,
        t,
        log,
        t_daemon=math.inf,
        member=None,
        steps=(),
        ahead=False,
        rounds=(),
        promises=(),
        floor=None,
        floors=(),
    ) -> list:
        first = lp == TRAFFIC and len(self.starts) == len(self.ends)
        if first and self.final_clocks is None:  # none opens after the finish
            self.starts.append(time.monotonic())
        stop = kind == TAR and t == math.inf and lp.name.startswith(FRONTEND.name)
        if stop and self.final_clocks is None:
            self.requests_served[lp.name] += 1
            for ch, seq, arrival in self._catch_up(lp, steps, log, member):
                self._register(lp, ch, seq, arrival, member)
            self.stopped = True
            self.stopped_whole = (
                self._client_runs == math.inf and not self.client_run_open
            )
            replies = []
            for to, g, held in self._address(self._finish()):
                if to == TRAFFIC and not self.client_run_open:
                    continue
                # What the stop releases, which no recorded grant does, beside
                # what was held for a member, which its own grant recorded.
                added = self._release_all(held)
                i = to[0] if isinstance(to, tuple) else to  # a member's: (lp, member)
                for ch, msgs in added.items():
                    for seq, arrival in msgs:
                        clock = self._clock_before[i]
                        self.steps.record(i, clock, arrival, "release", ch, seq)
                released = Released((ch, [*held[ch], *added[ch]]) for ch in held)
                released.stopped = True
                replies.append((to, g, released))
        else:
            replies = super().on_request(
                lp,
                kind,
                t,
                log,
                t_daemon,
                member,
                steps,
                ahead,
                rounds,
                promises,
                floor=floor,
                floors=floors,
            )
        while len(self.ends) < len(self.ended):
            self.ends.append(time.monotonic())
            self.client_run_open = False
            if self.final_clocks is None:  # an end before the last
                self.write_step_table()
                self.client_run_ended(len(self.ends) - 1)
        if self.final_clocks is not None and self.finished is None:
            self.finished = time.monotonic()
            self.done.set()
        return replies

    def wall(self, k: int | None = None) -> float:
        """The wall seconds client runs 0 to `k` served, all of them with `k`
        None, each from its client's first request to its end: for one still
        open, the finish a stop brought or, before the finish, now."""
        if k is None:
            ends = [*self.ends, self.finished or time.monotonic()]
        else:
            ends = self.ends[: k + 1]
        return sum(end - start for start, end in zip(self.starts, ends))

    def _release_all(self, into: dict) -> dict:
        """Every message registered on the channels of `into` and not yet
        released, now released: by channel, its ``(seq, arrival)`` pairs."""
        released = {ch: [*self._undelivered[ch].items()] for ch in into}
        for ch in into:
            self._undelivered[ch].clear()
        return released

    def write_step_table(self) -> None:
        write_whole(Path(self.run["out_dir"]) / STEP_TABLE_FILE, self.steps.text())

    def client_run_ended(self, k: int) -> None:
        """Client run `k`, not the last, has ended and its step table is written."""

    def ended_early(self) -> bool:
        """Whether the run was refused, as when an LP ends before the finish."""
        return self.refusal is not None

    def until_end(self) -> bool:
        """Wait for the finish, or for an early end (`ended_early`); True for the
        latter. Gives up, False, once this process's main thread ends. It looks
        once a wall second."""
        while not self.done.wait(1.0):
            # An LP ends after the finish sets `done`, so read it second.
            if self.ended_early() and not self.done.is_set():
                return True
            if not threading.main_thread().is_alive():
                return False
        return False

    def write_at_end(self, ended: bool) -> None:
        """Write what the run recorded, after the finish or an early end, `ended`."""
        self.write_step_table()


def serve(authority: RecordingAuthority, endpoint: str) -> bool:
    """Name `endpoint` in the out_dir's `AUTHORITY_FILE`, serve `authority`
    there until the finish or an early end, then write what it recorded; returns
    whether the end was early. After the finish it returns once the last replies
    are sent, as the process that called it may exit then, or `LAST_REPLIES_S`
    later if a peer takes none."""
    run = authority.run
    write_whole(Path(run["out_dir"]) / AUTHORITY_FILE, endpoint)
    clock_transport.serve(authority, endpoint, run.get(SELECT_SERVE, False))
    ended = authority.until_end()
    authority.write_at_end(ended)
    # The request that set `done` holds the lock until its replies are sent.
    if authority.done.is_set() and authority.serving.acquire(timeout=LAST_REPLIES_S):
        authority.serving.release()
    return ended
