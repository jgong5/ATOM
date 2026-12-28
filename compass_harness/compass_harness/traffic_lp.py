# SPDX-License-Identifier: MIT
"""The traffic LP: aiperf's ``timing_manager`` as one logical process on the Compass clock.

Its clock owner is the event loop thread, which blocks inside each clock call;
worker reports and credit returns queue in ZMQ meanwhile. It is the clock
``ClockPacedLoopScheduler`` paces on, stamps every request the router sends,
and publishes the stamp to the workers.

Before each clock call it holds until aiperf has caught up with the clock:
every stream event the Clock Authority released has been reported by a worker,
every credit whose final event is released has had its return passed to
aiperf (a return that comes before its final event's release waits for it, so
the next turn is scheduled from the final arrival either way), no return is
still inside aiperf's callback, every task on the loop is waiting on
something, and the done callbacks of a task that ended have run: the
scheduler's drain observer, which rechecks the system idle cap once a timer's
task ends, is one, and the clock moving on before it would let an idle gap run
past the cap. It asks for time only while a request is open, a clock wait (a
pacing timer, a phase deadline, the idle watchdog) is pending or the run is
finishing; between phases aiperf works on the wall clock and the simulation
waits for it. While a request is open it asks for a phase deadline as a
daemon deadline, and for no other wait due at or past it: the deadline fires
once the open requests' work reaches it, and when the last one ends first and
aiperf withdraws the deadline, nothing it asked for keeps an LP running past
that end. The Clock Authority's essential horizon only grows, so a wait asked
for and then withdrawn, or a pacing timer aiperf pulls earlier, would.

Once aiperf has finished (`finish`), every clock wait still pending is a timer
it left armed, such as a trace's idle cap from the trace's last return, 300 s
under ``client.sh --agentx``. A real client's event loop drops such timers as
it ends. The traffic LP asks for none of them, only for ``+inf``, and that
grant cancels them. Asking for them would raise the essential horizon to the
last of them, and every LP's daemon deadlines would run on to it.

The requests aiperf sends at one instant are stamped together at the end of
the hold, when it has sent them all, before the clock call. aiperf sends them
in the order its tasks happen to run, which follows when, on the wall clock,
each worker's return reached it; the frontend takes them in seq order, and its
router places them in that order. So their seqs follow each one's rank
(`router.send_rank`: its phase, conversation and turn), and a run repeats
under the same inputs. With ``SEND_ORDER_SEED_ENV`` set, they follow a digest
of the seed and the rank instead: each seed is one draw of that order, the
same in every run, so the router's placements can be sampled on purpose.

The frontend hands one instant's requests on in the order their bodies are
in, smallest first (`compass.core.loop.HttpChannel`), so seqs only break
its ties. A seed therefore also gives each request an intake jitter (`jitter`),
which its stamp carries to the frontend: its body is ordered as if it were that
many bytes longer. It stands for the real client's wall spread of one
instant's sends, which the real frontend's concurrent reads mix with the
bodies' sizes. Each is a draw per seed and rank, its phase, conversation and
turn, log-normal with median ``INTAKE_JITTER_ENV`` bytes (by default
`INTAKE_JITTER_BYTES`) and the spread `INTAKE_JITTER_SIGMA` of the real burst's
send offsets. With no seed, or a median of 0, no request carries one and the
frontend takes the exact intake order. A frontend under
``COMPASS_HTTP_INTAKE_ORDER=send`` takes one instant's requests in seq order,
its bodies and their jitters ordering nothing (`compass.core.loop`).

With ``CLIENT_CREDIT_ENV`` set to ``s`` (``COMPASS_CLIENT_CREDIT_S=0.00046``,
bench 3 E5), aiperf's credit issue is serial: each request the hold
stamps leaves ``s`` after the one before it, in seq order, and a later
instant's requests queue behind an earlier instant's still issuing, so a
burst's sends spread as the real client's do (0.46 ms a credit). Unset or 0,
every request sent at one instant leaves at that instant.

With ``aiperf_start.ENV`` set (``COMPASS_HARNESS_AIPERF_START=<params.json>``),
the hold stamps no request before its worker has reported its body's
size, as behind an ingress, and prices aiperf's own start order
(`compass_harness.aiperf_start`): one instant's sends leave in aiperf's issue
order, those its timers fired first, in their order (`aiperf_start.ORIGIN`),
then trigger by trigger (a phase start's dispatch, the return whose callback
sent them, `aiperf_start.triggered`) in the seeded order above, each trigger's
sends in their ranks' order, or with ``SEND_ORDER_ENV`` in the order aiperf
issued them (`TrafficLP._issue_order`); each a credit after the one before;
each to a worker its sticky router would name; each worker serves its credits
in turn before their sends start. A send arrives that long after its start
plus the channel's lookahead, where its record, and TTFT, start; the seqs
follow the arrivals. A cancel arrives no earlier than its request. Refused
together with an ingress or ``CLIENT_CREDIT_ENV``, which price the same span,
and with ``CONN_POOL_ENV``, whose new-connection marks it does not stamp.

A run file that states an encoding ingress (``ingress``, `compass.pricing.step.ingress`)
puts it in front of the HTTP channel's receiver, and the traffic LP prices its
hop: each worker reports its request's body size before the request is sent,
the hold stamps no request before its size is in, and `Ingress.admit` gives
each, in seq order, its arrival at the receiver past the ingress's queue,
encode and the router's parse. Its stamp then ends ``"start", <time>``, its
arrival at the ingress, where its record starts, so a client run's TTFT and
latency hold the hop. A cancel arrives no earlier than its request: in the real
ingress a request whose client has left is still encoded and sent on. With no
``ingress`` nothing of this runs and no worker reports a size.

With ``CONN_POOL_ENV`` set to 1, the traffic LP also keeps aiperf's pooled
HTTP connections on the clock (`ConnPool`): one pool per aiperf worker, as each
worker's aiohttp connector is one. A request's worker is the one aiperf's sticky
router would name (`aiperf_start.StickyMirror`, as under the start model),
routed as its stamp is made, in seq order, on the traffic LP's own view of the
credits in flight: aiperf's own choice reads when, on the wall clock, each
return reached its router, and breaks ties by the wall time of each worker's
last send, so a pool keyed by it marks other requests new from one run to the
next. A request takes its connection from its worker's pool when its stamp is
made, the oldest idle one first, kept alive for aiperf's
``AIPERF_HTTP_KEEPALIVE_TIMEOUT`` (300 s by default), and which a request
gives its connection back to at its final event's arrival; a cancelled
request's connection is closed. A request with no idle connection left opens a
new one, and its stamp ends ``"new", True``, which its worker writes into its
``tracestate`` (`compass.core.carriers`): the frontend takes new connections
in one at a time, in their seqs' order, and only kept-alive ones' bodies at
once (`compass.core.loop.HttpChannel`). #752 DeepSeek-V4.1 Cell A v2:
replayed on the records' own client timelines, each request on the aiperf
worker its record names, this pool gives aiperf's own reuse of every request
in 99.6-100% of the 16 target records' requests, at c1-c512 in both configs;
DEPA2 c512's 300 s burst comes 91-93% on new connections, DPA4 c512's 7-13%.
The figures hold on the records' own workers; that replay did not route
through the copy of aiperf's router above.

When aiperf cancels the requests in flight at its grace deadline, the traffic
LP closes them at that time (`cancel`): each one's cancel is a stamped request
of its own, which its worker sends and the frontend answers by hanging the
cancelled request up at the cancel's arrival. Behind a PD router the router LP
answers it and hands it on to the frontend that holds the request. A PD router
that is no LP answers a cancel 400, as a chat request it cannot read, so behind
one, where the HTTP channel leads to frontend-P, each cancel goes to
frontend-P's own URL, from ``PREFILL_URL_ENV``. A cancel its worker has not
reported written after ``DIAG_S`` wall seconds is named in the log.

Every stamp, a send's or a cancel's, goes to every worker, and none may be
lost: a worker that never gets its request's stamp never sends it, and one that
never gets its cancel never writes it, so `cancel` and the clock wait forever.
So the stamp socket has no high-water mark. A PUB socket drops a subscriber's
messages once its pipe holds the mark's worth, by the count the I/O thread last
reported read, which it does only every half mark; at the default 1000, two
c=512 runs on a loaded node lost the last 114 of 769 cancels to every worker
(the burst's 655th took each pipe to 9,000 messages written, the last report
8,000 read).

Under a stream bypass (the run file's ``stream_bypass``) each decode
frontend's stream comes straight in on a channel of its own, and only each
stream's last event through the router, on ``final``: a worker's report of an
event names the channel its stamp names, and one that names none is on the
router's. The hold reads each channel in its own seq order.

Under a decode lead (the run file's ``decode_lead``) traffic's cancels take a
channel of their own to the router LP, ``cancel``, each one's stamp naming it,
and traffic promises no cancel before the earliest grace deadline of the
phases running (`phase_deadline`), a phase that ends keeping it while no other
runs; its promise rides its next clock call (`LPRuntime.promise`), and a phase
that starts with an earlier deadline lowers it, which the Clock Authority
checks.

A request the frontend refuses before it streams reports its answer's stamp as
its final event, which closes it with its return (`compass.core.carriers`). A
prefill-decode run's prefill frontend refuses on a channel of its own,
``answer``, through the router LP where there is one, and the report names it.
A request that errors mid-stream never reports the events after its last read.
When released events stay unreported for ``DIAG_S`` wall seconds while an
errored request is still open, the hold fails, naming those requests.
"""

import asyncio
import collections
import hashlib
import heapq
import itertools
import logging
import math
import os
import pickle
from statistics import NormalDist

import zmq
import zmq.asyncio

from compass import engines
from compass.core import clock_transport, runfile
from compass.core.clock import LpId
from compass.core.runtime import DIAG_S, LPRuntime
from compass.pricing.step import ingress as compass_ingress
from compass_harness import ADDRESS_ENV, aiperf_start
from compass_harness.transport import addresses, credit_key

# The single-engine run's two channels; a run file names its own (`from_env`).
HTTP = "traffic->frontend:http"
STREAM = "frontend->traffic:stream"
TRAFFIC = LpId("traffic")
#: The HTTP channel behind a PD router that is no LP, and the variable naming
#: the URL of frontend-P, where a cancel on that channel goes.
PREFILL_HTTP = "traffic->frontend-P:http"
PREFILL_URL_ENV = "COMPASS_HARNESS_PREFILL_URL"
#: The seed of the order the requests sent at one instant are stamped in; unset
#: or empty, they follow their ranks.
SEND_ORDER_SEED_ENV = "COMPASS_HARNESS_SEND_ORDER_SEED"
#: ``aiperf``: the requests sent at one instant take their seqs in aiperf's
#: order, its scheduler's fire order of the timers that issued them, then credit
#: order (`TrafficLP._aiperf_place`), as the real client's sends go out; unset or
#: empty, by rank or seed (`TrafficLP._place`). Under the start model, which
#: orders the timers and the triggers itself, the sends of one timer or one
#: trigger go in credit order in place of rank order (`TrafficLP._issue_order`).
SEND_ORDER_ENV = "COMPASS_HARNESS_SEND_ORDER"
#: Seconds between two credits aiperf issues (`TrafficLP._stamp_sends`); unset
#: or 0, none.
CLIENT_CREDIT_ENV = "COMPASS_CLIENT_CREDIT_S"
#: The median, in body bytes, of a seeded run's intake jitter (`TrafficLP.jitter`);
#: unset or empty, `INTAKE_JITTER_BYTES`; 0, none.
INTAKE_JITTER_ENV = "COMPASS_HARNESS_INTAKE_JITTER_BYTES"
#: Cell A c=256's 300 s burst (#3742), whose bodies run 3.8 bytes a token: the
#: median at which a simulated burst's order matches the real one's. Within the
#: burst, Spearman of route order against input size reads +0.943 real (each
#: rank's prefill entry +0.935); a Monte Carlo over the burst's sizes gives
#: +0.942 +- 0.019 at this median, and ten seeded runs +0.941 +- 0.020 (each
#: rank's entry +0.940 +- 0.021).
INTAKE_JITTER_BYTES = 48_000.0
#: The log-normal sigma of the intake jitter: the real burst's send offsets
#: from its first send, p10 / p50 / p90 2.8 / 12.2 / 67 ms, ln(67 / 12.2) / 1.2816.
INTAKE_JITTER_SIGMA = 1.33
#: ``1``: the traffic LP keeps aiperf's pooled connections (`ConnPool`) and
#: marks each request sent on a new one; unset or empty, no pool.
CONN_POOL_ENV = "COMPASS_HARNESS_CONN_POOL"
#: Loop turns the hold waits for aiperf to block before it says so in the log.
SPIN_DIAG = 100_000
#: Seconds a phase's promise lies before its grace deadline, which aiperf's
#: timer fires at: the two read the same instant through different sums.
PROMISE_MARGIN_S = 1e-6
_NORMAL = NormalDist()

logger = logging.getLogger(__name__)


def conn_pool_on() -> bool:
    """Whether `CONN_POOL_ENV` asks for the pool: ``1``; unset or empty, no;
    any other value is refused."""
    value = os.environ.get(CONN_POOL_ENV) or ""
    if value not in ("", "1"):
        raise ValueError(f"{CONN_POOL_ENV}={value!r}; it takes 1, or unset")
    return value == "1"


def send_order_aiperf() -> bool:
    """Whether `SEND_ORDER_ENV` asks for aiperf's own send order: ``aiperf``;
    unset or empty, no; any other value is refused."""
    value = os.environ.get(SEND_ORDER_ENV) or ""
    if value not in ("", "aiperf"):
        raise ValueError(f"{SEND_ORDER_ENV}={value!r}; it takes aiperf, or unset")
    return value == "aiperf"


#: How close to aiperf's keepalive a pooled connection's idle time may come and
#: still count as closed (`ConnPool.take`): the clock's rounding, no more.
KEEPALIVE_SLACK_S = 1e-3


class ConnPool:
    """aiperf's pooled HTTP connections on the clock, one pool per worker.

    Each aiperf worker sends on its own aiohttp connector (aiperf's default
    ``POOLED`` reuse). A request takes the oldest idle connection, closing on
    the way those idle past `keepalive_s` (aiohttp 3.13 ``BaseConnector._get``,
    its ``popleft``; a connection idle the keepalive itself counts as closed,
    see `take`), or opens a new one; a request that ends gives its connection
    back at its end. With `force_close` every request opens one. Its workers
    are those `router` names, aiperf's sticky router's choice on the traffic
    LP's view of the credits in flight.
    """

    def __init__(self, keepalive_s: float, force_close: bool = False) -> None:
        if not (keepalive_s > 0 and math.isfinite(keepalive_s)):
            raise ValueError(
                f"keepalive {keepalive_s!r} s: the pool models a finite keepalive > 0"
            )
        self.keepalive_s, self.force_close = float(keepalive_s), force_close
        self.router = aiperf_start.StickyMirror()
        self.idle: dict[int, collections.deque[float]] = {}

    def release(self, worker: int | None, t: float) -> None:
        """A request on `worker` ended at `t`: its connection goes back idle."""
        if worker is not None and not self.force_close:
            self.idle.setdefault(worker, collections.deque()).append(t)

    def take(self, worker: int, t: float) -> bool:
        """A request on `worker` takes a connection at `t`: whether it is a
        kept-alive one (else a new one).

        A connection idle `keepalive_s` - `KEEPALIVE_SLACK_S` or longer counts as
        closed. aiperf's idle cap resends a turn at exactly its previous request's
        end plus the keepalive, and on the clock that request's connection came
        back at the same end, so its idle time is the keepalive itself up to float
        rounding, and aiohttp's ``<=`` would decide the reuse by that rounding. In
        the real client the connection goes back to the pool as the response
        ends, before aiperf stamps the end, so the resend finds it just past the
        keepalive and opens a new one: #752 DPA4 c8, both real records opened a
        new connection for every one of their 7 sends at that boundary.
        """
        idle = self.idle.get(worker)
        while idle:
            if t - idle.popleft() < self.keepalive_s - KEEPALIVE_SLACK_S:
                return True
        return False


class UnansweredRequests(RuntimeError):
    """Requests that never had their final response."""


class SendAfterCancel(RuntimeError):
    """A request sent after `TrafficLP.cancel` closed others."""


class TrafficLP:
    #: aiperf's start order (`aiperf_start.StartModel`), or None: off.
    start_model = None
    #: The other frontends each request goes to at once, under a chunked
    #: transfer (`from_env`); none otherwise.
    also: tuple[str, ...] = ()

    def __init__(
        self,
        rt: LPRuntime,
        prefix: str,
        http: str = HTTP,
        stream: str = STREAM,
        cancel_url: str | None = None,
        seed: str | None = None,
        jitter_median: float = INTAKE_JITTER_BYTES,
        ingress: compass_ingress.Ingress | None = None,
        bypass: tuple[str, ...] = (),
        cancel: str | None = None,
        aiperf_order: bool = False,
        credit_s: float = 0.0,
        start_model: aiperf_start.StartModel | None = None,
    ) -> None:
        # credit_s: seconds between two credits aiperf issues, 0 for none.
        # start_model: aiperf's start order (`aiperf_start`), or None.
        # cancel_url: where each cancel goes, if not to its request's URL.
        # seed: the send order's (`SEND_ORDER_SEED_ENV`), or None.
        # jitter_median: of a seeded request's intake jitter, in bytes.
        # ingress: the encoding ingress in front of the HTTP channel, or None.
        # bypass: the channels into traffic but `stream`: a stream bypass's,
        # which take decode streams in, `stream` then carrying each one's last
        # event, and a prefill frontend's refusals' (`answer`). A report that
        # names no channel is on `stream`.
        # cancel: a decode lead's channel for cancels, promised; else they go
        # on `http`.
        self.rt, self.http, self.stream = rt, http, stream
        self.cancel_ch = cancel
        # Each running phase's grace deadline, less `PROMISE_MARGIN_S`.
        self._phase_deadlines: dict[int, float] = {}
        self.streams = (stream, *bypass)
        self.cancel_url, self.seed = cancel_url, seed
        # aiperf_order: one instant's sends take seqs in aiperf's send order;
        # each one's scheduler fire order, None for one no timer fired, but under
        # the start model, whose `_origins` hold it.
        self.aiperf_order = aiperf_order
        self._fired: dict[tuple, int | None] = {}
        self.ingress = ingress
        # Behind an ingress: each sent request's body bytes, None for none, as
        # its worker reported it; and each open one's arrival past the ingress.
        self._bodies: dict[tuple, int | None] = {}
        self._arrivals: dict[tuple, float] = {}
        if not (math.isfinite(jitter_median) and jitter_median >= 0):
            raise ValueError(
                f"intake jitter median {jitter_median!r} is no count of bytes >= 0"
            )
        self.jitter_median = jitter_median
        if not (math.isfinite(credit_s) and credit_s >= 0):
            raise ValueError(f"client credit {credit_s!r} s is no time >= 0")
        self.credit_s = credit_s
        self._issue_free = -math.inf  # when the client issues its next credit
        if start_model is not None and (ingress is not None or credit_s):
            raise ValueError(
                f"{aiperf_start.ENV} prices the client's issue and start itself: "
                f"refused with an ingress or {CLIENT_CREDIT_ENV}"
            )
        self.start_model = start_model
        # Under the start model: each send not yet stamped, its order in
        # aiperf's issue (or None) and what the model reads of it; each send
        # placed but not yet stamped, its rank.
        self._origins: dict[tuple, tuple] = {}
        self._ranks: dict[tuple, tuple] = {}
        stamps, reports = addresses(prefix)
        ctx = zmq.asyncio.Context.instance()
        self._pub = ctx.socket(zmq.XPUB)
        self._pub.setsockopt(zmq.XPUB_VERBOSE, 1)
        # No high-water mark: past one, a stamp a worker lags behind is dropped
        # (see the module docstring). Set before the bind, which makes the pipes.
        self._pub.setsockopt(zmq.SNDHWM, 0)
        self._pub.bind(stamps)
        self._pull = ctx.socket(zmq.PULL)
        self._pull.bind(reports)
        # The same socket, whose queued reports `_take_queued` reads with no
        # future each; every report is taken there, in the order it came.
        self._pull_queued = zmq.Socket.shadow(self._pull.underlying)
        self._subscribers = 0
        # sent at this instant, not yet stamped: (rank, key), in aiperf's order
        self._unstamped: list[tuple[tuple, tuple]] = []
        # stamped, return not yet passed to aiperf; in seq order, as cancels go
        self.open: dict[tuple, None] = {}
        self.cancelled: set[tuple] = set()  # closed by `cancel`
        self.closed: dict[tuple, None] = {}  # cancelled, return not yet passed
        self._written: set[tuple] = set()  # cancels a worker has written
        self._caught_up: list[asyncio.Future] = []
        # channel in -> its seq -> (key, final)
        self._reports: dict[str, dict[int, tuple]] = {ch: {} for ch in self.streams}
        # key -> its return, for aiperf; None once passed
        self._held: dict[tuple, object] = {}
        self._returns: asyncio.Queue = asyncio.Queue()  # passed in order, as upstream
        # Each clock wait neither resolved nor withdrawn, future -> (t, phase
        # deadline), in the order asked, which is the order due waits resolve
        # in; and the same waits by (t, that order) in two heaps, plain waits
        # and phase deadlines, where a resolved or withdrawn one is skipped
        # when it comes to the top. One clock call reads the earliest of each
        # and resolves the due ones without a pass over every open session's.
        self._waiters: dict[asyncio.Future, tuple[float, bool]] = {}
        self._plain: list[tuple[float, int, asyncio.Future]] = []
        self._deadlines: list[tuple[float, int, asyncio.Future]] = []
        self._asked = itertools.count()
        self._passing = False  # a return is inside aiperf's callback
        self._finishing = False
        self._changed = asyncio.Event()
        self._tasks = [
            asyncio.ensure_future(self._read_reports()),
            asyncio.ensure_future(self._pass_returns()),
        ]
        # With `CONN_POOL_ENV`: aiperf's connections (`ConnPool`), set by the
        # router; each request's credit until it is stamped, each open one's
        # worker, and each ended one's final arrival.
        self.conn_pool: ConnPool | None = None
        self._sent: dict[tuple, aiperf_start.Sent] = {}
        self._workers: dict[tuple, int] = {}
        self._finals: dict[tuple, float] = {}
        self.done = asyncio.ensure_future(self._own())
        self._loop_tasks = _LoopTasks(self.done.get_loop())
        self.done.add_done_callback(lambda _: self._loop_tasks.close())

    @classmethod
    def from_env(cls) -> "TrafficLP":
        """Join the run the deployment's run file describes: its Clock Authority
        at ``clock_endpoint`` and its channel table."""
        run = runfile.spec()
        if run is None:
            raise RuntimeError(
                f"{runfile.ENV} is not set: the traffic LP has no run file naming "
                "the Clock Authority and the channel table."
            )
        conn = clock_transport.connect(TRAFFIC, run["clock_endpoint"])
        table, _ = engines.topology(run)
        # One channel each way: into the frontend (frontend-P, or the router
        # LP, behind a PD router) and back from the one that streams
        # (frontend-D, or the router LP). Under a chunked transfer the router
        # sends each request to both frontends at once: it takes both, each
        # request stamped alike on each (`also`). Under a stream bypass, the
        # router's `final` and each decode frontend's own; under a decode lead,
        # the router's `cancel` beside `http`. A prefill frontend's refusals come
        # on `answer`.
        outs, into = table.channels_from(TRAFFIC), table.channels_into(TRAFFIC)
        http, *also = sorted(
            (c for c in outs if not c.name.endswith(":cancel")),
            key=lambda c: c.name != PREFILL_HTTP,
        )
        cancel = next((c.name for c in outs if c.name.endswith(":cancel")), None)
        (stream,) = [c for c in into if c.name.endswith(":final")] or [
            c for c in into if not c.name.endswith(":answer")
        ]
        entry = compass_ingress.stated(run)
        lp = cls(
            LPRuntime(TRAFFIC, table, conn),
            os.environ[ADDRESS_ENV],
            http.name,
            stream.name,
            os.environ.get(PREFILL_URL_ENV) if http.name == PREFILL_HTTP else None,
            os.environ.get(SEND_ORDER_SEED_ENV) or None,
            float(os.environ.get(INTAKE_JITTER_ENV) or INTAKE_JITTER_BYTES),
            (
                None
                if entry is None
                else compass_ingress.Ingress(entry, table.lookahead(http.name))
            ),
            tuple(c.name for c in into if c != stream),
            cancel,
            send_order_aiperf(),
            float(os.environ.get(CLIENT_CREDIT_ENV) or 0.0),
            aiperf_start.StartModel.from_env(),
        )
        lp.also = tuple(c.name for c in also)
        return lp

    def _stamp(self, at: float | None = None) -> tuple[float, int]:
        """Stamp one request on `http`, and alike on each of `also`."""
        if at is None:
            arrival, seq = self.rt.stamp_send(self.http)
        else:
            arrival, seq = self.rt.stamp_send(self.http, at)
        for ch in self.also:
            if self.rt.stamp_send(ch, arrival) != (arrival, seq):
                raise RuntimeError(
                    f"{ch} and {self.http} take every request together, so each "
                    "stamp is the same on both"
                )
        return arrival, seq

    # ---- the clock ClockPacedLoopScheduler paces on ----

    def now(self) -> float:
        return self.rt.now

    def wait(self, t: float, phase_deadline: bool = False) -> asyncio.Future:
        """A clock wait for ``t``, resolved at the grant that reaches it or by
        ``withdraw``; one still pending once aiperf has finished (`finish`) is
        cancelled at the ``+inf`` grant instead.

        A `phase_deadline` is asked for as a daemon deadline while a request
        is open, and a wait due at or past it only once it has fired.
        """
        fut = _ClockWait(self._loop_tasks)
        self._waiters[fut] = (t, phase_deadline)
        heap = self._deadlines if phase_deadline else self._plain
        heapq.heappush(heap, (t, next(self._asked), fut))
        self._changed.set()
        return fut

    def withdraw(self, fut: asyncio.Future) -> None:
        """Drop a wait, so it asks the clock for nothing, and resolve it now."""
        self._waiters.pop(fut, None)
        if not fut.done():
            fut.set_result(None)
        self._changed.set()

    # ---- the router's side ----

    def send(
        self,
        key: tuple,
        rank: tuple | None = None,
        fired: int | None = None,
        sent=None,
    ) -> None:
        """Take one request for the HTTP channel, ranked `rank` among those
        sent at this instant (by default by `key`); the hold stamps it and
        publishes the stamp (`_stamp_sends`). With `aiperf_order`, `fired` is
        the scheduler's fire order of the timer that issued it, None for none
        (`_aiperf_place`). Under the start model or with a connection pool
        `sent` is what each reads of the credit (`aiperf_start.Sent`); under
        the start model the send's order in aiperf's issue comes from the task
        sending it (`aiperf_start.ORIGIN`).

        A send after `cancel` closed a request is refused and fails the run: the
        closed request's worker stopped reading, so a stream seq released for it
        later is never reported and the hold would wait for it forever.
        """
        if self.cancelled:
            refused = SendAfterCancel(
                f"request {key} sent after a cancel closed requests "
                f"{sorted(self.cancelled)}: their stream seqs released later on "
                f"{self.stream} are never reported, so the hold would wait forever"
            )
            failed = asyncio.get_running_loop().create_future()
            failed.set_exception(refused)
            self._tasks.append(failed)  # the hold raises it, failing `done`
            self._changed.set()
            raise refused
        if self.start_model is not None:
            if sent is None:
                raise ValueError(f"request {key}: the start model reads its credit")
            self._origins[key] = (aiperf_start.ORIGIN.get(), sent)
        elif self.conn_pool is not None:
            if sent is None:
                raise ValueError(
                    f"request {key}: the connection pool routes its credit"
                )
            self._sent[key] = sent
        self._unstamped.append((key if rank is None else rank, key))
        if self.aiperf_order and self.start_model is None:
            self._fired[key] = fired  # the scheduler's fire order of its timer, if one
        self._changed.set()

    def _stamp_sends(self) -> None:
        """Stamp the requests sent at this instant and publish their stamps.

        Called once aiperf has caught up with the clock, before the clock call
        or a cancel, so aiperf has sent every one: they take their seqs in
        their ranks' order, or with a seed in the order of a digest of it and
        each rank, not in the order aiperf sent them in (but see below). A stamp is
        ``(key, arrival, seq)``, then ``"jitter", <bytes>`` with a seed
        (`jitter`), then, behind an ingress, ``"start", <time>``, its arrival
        at the ingress, which takes them in that order (`Ingress.admit`), each
        with the body size its worker reported, then with a connection pool
        ``"new", True`` for one that takes no kept-alive connection: each is
        routed to its worker (`ConnPool.router`) and takes its connection in
        seq order, as aiperf's tasks take them in send order.
        With `aiperf_order` (`SEND_ORDER_ENV`) they take their seqs in the
        order aiperf sent them instead (`_aiperf_place`): #752 DeepSeek-V4.1
        Cell A v2's real client sends a 300 s burst in its credit issue order
        (Spearman +0.73..+0.77 with it in DEPA2 c512's three records, which
        agree with each other at +0.84..+0.89), and that order carries the
        trace: output length -0.21 in all three. With a credit time
        (`CLIENT_CREDIT_ENV`) each leaves one credit after the one before it
        (`_issue`), and a request takes its connection then. Under the start
        model, `_stamp_started`.
        """
        if self.start_model is not None:
            return self._stamp_started()
        if self.aiperf_order:
            ordered = sorted(self._unstamped, key=self._aiperf_place)
        else:
            ordered = sorted(self._unstamped, key=lambda sent: self._place(sent[0]))
        for rank, key in ordered:
            issue = self._issue()
            if self.ingress is None and issue is None:
                arrival, seq = self._stamp()
            elif self.ingress is None:
                at = issue + self.rt.table.lookahead(self.http)
                arrival, seq = self._stamp(at)
            else:
                now = self.rt.now if issue is None else issue
                start, at = self.ingress.admit(now, self._bodies.pop(key))
                arrival, seq = self._stamp(at)
                self._arrivals[key] = arrival
            self.open[key] = None
            jitter = self.jitter(rank)
            more = () if jitter is None else ("jitter", jitter)
            if self.conn_pool is not None:
                pool = self.conn_pool
                worker = self._workers[key] = pool.router.route(self._sent.pop(key))
                if not pool.take(worker, self.rt.now if issue is None else issue):
                    more += ("new", True)
            if self.ingress is not None:
                more += ("start", start)
            self._pub.send_pyobj((key, arrival, seq, *more))
        self._unstamped.clear()

    def _aiperf_place(self, sent: tuple) -> tuple:
        """Where a send goes among one instant's in aiperf's order: by the order
        aiperf's scheduler fired the timer that issued it, the order the real
        client's due timers fire in (the order they were armed), then those no
        timer fired, by credit number, the order aiperf issued them in. Its
        tasks' later awaits, which wall time orders, move nothing."""
        key = sent[1]
        fired = self._fired.pop(key, None)
        return (fired is None, fired or 0, key[2])

    def _stamp_started(self) -> None:
        """The start model's stamps: this instant's sends in aiperf's issue
        order (`_issue_order`), each priced by the model from its worker's
        report of its body; stamped in the order of their arrivals, each its
        start plus the channel's lookahead, ties in issue order."""
        self._stamp_placed(force=False)

    def _stamp_placed(self, force: bool) -> None:
        """`_stamp_started`'s work: first the misses whose decode ended by now
        (every one with `force`, as a cancel needs), then this instant's sends;
        a miss whose decode outlasts the instant (the parameters' ``miss_yield``)
        waits for the clock to reach its end."""
        model = self.start_model
        placed = model.due(math.inf if force else self.rt.now)
        issued = sorted(self._unstamped, key=self._issue_order)
        sends = []
        for rank, key in issued:
            origin, sent = self._origins.pop(key)
            released = origin is not None and origin[0] == 0
            sends.append((key, sent, self._bodies.pop(key, None), released))
            self._ranks[key] = rank
        placed += model.place(self.rt.now, sends)
        for key, end in model.last_deferred:
            self.wait(end)  # the clock reaches the decode's end
        if force:
            placed += model.due(math.inf)
        lookahead = self.rt.table.lookahead(self.http)
        for n, (key, start) in sorted(enumerate(placed), key=lambda e: (e[1][1], e[0])):
            arrival, seq = self._stamp(start + lookahead)
            self._arrivals[key] = arrival
            self.open[key] = None
            jitter = self.jitter(self._ranks.pop(key))
            more = () if jitter is None else ("jitter", jitter)
            self._pub.send_pyobj((key, arrival, seq, *more))
        self._unstamped.clear()

    def _issue_order(self, sent: tuple):
        """Where a send ``(rank, key)`` leaves among those at its instant under
        the start model: one a timer fired by that timer's order, then the
        others by their trigger's place (`_place`; a send with none is its own
        trigger); one timer's or one trigger's by their ranks, or with
        `aiperf_order` by their credits' numbers, the order aiperf issued them
        in. Those order no triggers, whose callbacks meet in the order the wall
        clock gives: two returns of one rank (a turn two lanes replay, unmarked)
        stay two triggers by their own numbers (`hold`)."""
        rank, key = sent
        origin = self._origins[key][0]
        own = key[1:] if self.aiperf_order else rank
        if origin is None:
            return (1, self._place(rank), own)
        if origin[0] == aiperf_start.TRIGGER:
            return (1, self._place(origin[1]), *origin[2:], own)
        return (0, origin, own)

    def _issue(self) -> float | None:
        """When the next credit leaves the client: None with no credit
        time, else no earlier than now and one credit after the last."""
        if not self.credit_s:
            return None
        issue = max(self.rt.now, self._issue_free)
        self._issue_free = issue + self.credit_s
        return issue

    def _unsized(self) -> list[tuple]:
        """Behind an ingress or under the start model, the requests sent at
        this instant whose body size no worker has reported yet."""
        if self.ingress is None and self.start_model is None:
            return []
        return [key for _, key in self._unstamped if key not in self._bodies]

    def _place(self, rank: tuple):
        """Where a send ranked `rank` goes among those at its instant: by its
        rank, or with a seed by a digest of the seed and its rank, which no
        hash seed or platform moves."""
        if self.seed is None:
            return rank
        return hashlib.sha256(repr((self.seed, rank)).encode()).digest(), rank

    def jitter(self, rank: tuple) -> float | None:
        """The intake jitter, in bytes, of a send ranked `rank`: None with no
        seed or a median of 0; else log-normal, its median `jitter_median` and its
        sigma `INTAKE_JITTER_SIGMA`, drawn from a digest of the seed and the
        rank, which no hash seed or platform moves, apart from `_place`'s."""
        if self.seed is None or self.jitter_median == 0:
            return None
        digest = hashlib.sha256(repr((self.seed, "intake", rank)).encode()).digest()
        u = (int.from_bytes(digest[:8], "big") + 0.5) / 2**64
        return self.jitter_median * math.exp(INTAKE_JITTER_SIGMA * _NORMAL.inv_cdf(u))

    def phase_deadline(self, phase, t: float | None) -> None:
        """`phase`'s grace deadline is `t`, the earliest told of it standing,
        such as an accelerated warmup's handoff's below its sending wait's, or
        it ended (None). Under a decode lead traffic promises no cancel before
        the earliest of the running phases' deadlines, less
        `PROMISE_MARGIN_S`, keeping its promise while none runs."""
        if t is None:
            self._phase_deadlines.pop(id(phase), None)
        else:
            told = self._phase_deadlines.get(id(phase), math.inf)
            self._phase_deadlines[id(phase)] = min(told, t - PROMISE_MARGIN_S)
        if self.cancel_ch is not None and self._phase_deadlines:
            self.rt.promise(self.cancel_ch, min(self._phase_deadlines.values()))

    async def cancel(self) -> None:
        """aiperf cancels what is in flight: close every open request.

        Once aiperf has caught up with the clock, stamps one cancel per open
        request, in their seqs' order, publishes it for the worker that sent
        the request, with `cancel_url` when set, and returns once every one is
        written, naming those that are not every ``DIAG_S`` wall seconds until
        then. The hold passes each closed request's return before the next
        clock call; its stream events still to come are dropped. Behind an
        ingress, or under the start model, a cancel arrives no earlier than
        its request does.
        """
        fut = asyncio.get_running_loop().create_future()
        self._caught_up.append(fut)
        self._changed.set()
        await fut
        while self._unsized():  # one sent since the hold, as below
            self._changed.clear()
            await self._changed.wait()
        self._stamp_sends()  # none left by the hold; one sent since is closed too
        if self.start_model is not None:  # a miss still decoding goes now, to be closed
            self._stamp_placed(force=True)
        keys = list(self.open)
        self.open.clear()
        self.cancelled.update(keys)
        for key in keys:  # a cancelled request's connection is closed
            if (worker := self._workers.pop(key, None)) is not None:
                self.conn_pool.router.returned(worker)
        self.closed.update(dict.fromkeys(keys))
        ch = self.cancel_ch or self.http
        to = (self.cancel_url,) if self.cancel_url else ()
        if self.cancel_ch is not None:  # a decode lead's names its channel
            to = (self.cancel_url, self.cancel_ch)
        for key in keys:
            if self.start_model is not None:
                self.start_model.returned(key)
                at = self.rt.now + self.rt.table.lookahead(ch)
                at = max(at, self._arrivals.pop(key, -math.inf))
                arrival, seq = self.rt.stamp_send(ch, at)
            elif self.ingress is None:
                arrival, seq = self.rt.stamp_send(ch)
            else:
                at = self.rt.now + self.ingress.lookahead_s
                at = max(at, self._arrivals.pop(key))
                arrival, seq = self.rt.stamp_send(ch, at)
            self._pub.send_pyobj((key, arrival, seq, "cancel", *to))
        while not self._written.issuperset(keys):
            self._changed.clear()
            try:
                await asyncio.wait_for(self._changed.wait(), DIAG_S)
            except TimeoutError:
                logger.warning(
                    "traffic at %s: cancels of %s not reported written by their "
                    "workers after %s wall seconds; still waiting",
                    self.rt.now,
                    [key for key in keys if key not in self._written],
                    DIAG_S,
                )

    def hold(self, callback, rank=None):
        """aiperf's return callback, behind the hold. Under the start model
        with `rank` (`router.send_rank`), the callback runs as its credit's
        trigger (`aiperf_start.triggered`), with `aiperf_order` by the credit's
        number too: `_issue_order` keeps two of one rank apart by it."""

        async def held(worker_id, message) -> None:
            credit = message.credit
            key = credit_key(credit.phase, credit.phase_index, credit.id)
            if self.start_model is not None and rank is not None:
                number = (key[1:],) if self.aiperf_order else ()
                call = self._as_trigger(callback, rank(credit), *number)
            else:
                call = callback
            if message.error is not None:
                # Passed now, as upstream. A released final event counts as its
                # return; with none, the key stays open and the finish names it.
                self._returns.put_nowait(lambda: call(worker_id, message))
                self._held[key] = None
                if (
                    self.ingress is not None or self.start_model is not None
                ) and key not in self._arrivals:
                    # It failed before its worker sent it, so no size comes.
                    self._bodies.setdefault(key, None)
                if self.start_model is not None:
                    self.start_model.returned(key)
            else:
                self._held[key] = lambda: call(worker_id, message)
            self._changed.set()

        return held

    @staticmethod
    def _as_trigger(callback, *trigger):
        async def run(worker_id, message) -> None:
            with aiperf_start.triggered(*trigger):
                await callback(worker_id, message)

        return run

    async def subscribed(self, workers: int) -> None:
        """Wait until `workers` stamp subscriptions have reached the publisher."""
        while self._subscribers < workers:
            if (await self._pub.recv())[:1] == b"\x01":
                self._subscribers += 1

    def finish(self) -> None:
        """aiperf has run every phase: ask for nothing but the ``+inf`` grant.
        A wait still pending is not asked for, and that grant cancels it."""
        self._finishing = True
        self._changed.set()

    # ---- the owner ----

    async def _read_reports(self) -> None:
        # Once the socket holds a report, takes every queued one as the hold
        # does: a report this task received itself would be taken only turns of
        # the loop later, after those the hold read behind it meanwhile. The
        # hold relies on each worker's order: it takes the final's channel
        # first, and an event unreported once no request is open is then a
        # closed request's.
        while True:
            await self._pull.poll()
            self._take_queued()

    def _take_queued(self) -> None:
        """Take the reports already queued, in the order they came, without a
        turn of the event loop: the hold's read, as most reach the socket while
        the owner is blocked in a clock call, and the reader's."""
        recv = self._pull_queued.recv
        while True:
            try:
                frame = recv(zmq.NOBLOCK)
            except zmq.Again:
                return
            self._take(pickle.loads(frame))

    def _take(self, report) -> None:
        self._changed.set()
        if len(report) == 1:  # a worker wrote this request's cancel
            self._written.add(report[0])
            return
        if len(report) == 2:  # behind an ingress, a request's body bytes
            key, nbytes = report
            self._bodies[key] = nbytes
            return
        key, seq, arrival, final, *named = report
        ch = named[0] if named else self.stream
        # A cancelled request's seq may be dropped already, before its report.
        if key not in self.cancelled:
            self.rt.check_arrival(ch, arrival, seq)
        self._reports[ch][seq] = (key, final)
        if final and self.conn_pool is not None:
            self._finals[key] = arrival

    async def _pass_returns(self) -> None:
        while True:
            ret = await self._returns.get()
            self._passing = True
            try:
                await ret()
            except Exception:  # upstream loses that one return, not the rest
                logger.exception("traffic: a return callback raised")
            finally:
                self._passing = False
                self._changed.set()

    async def _own(self) -> None:
        while True:
            await self._settle()
            if not (self.open or self._waiters or self._finishing):
                self._changed.clear()
                await self._changed.wait()
                continue
            t, deadline = self._earliest(self._plain), self._earliest(self._deadlines)
            if self._finishing:  # a wait left pending asks for nothing (`finish`)
                t = deadline = math.inf
            elif not self.open:
                t, deadline = min(t, deadline), math.inf
            elif t >= deadline:  # asked for once the deadline has fired
                t = math.inf
            g = self.rt.next_event(t, deadline)
            if g == math.inf:
                return self._close()

    async def _settle(self) -> None:
        """Hold until every released event is reported and aiperf has caught up."""
        # Resolve the waits this grant made due, in the order they were asked.
        due = []
        for heap in (self._plain, self._deadlines):
            while heap and heap[0][0] <= self.rt.now:
                _, asked, fut = heapq.heappop(heap)
                if self._waiters.pop(fut, None) is not None:
                    due.append((asked, fut))
        for _, fut in sorted(due, key=lambda wait: wait[0]):
            fut.set_result(None)
        spins = 0
        while True:
            # A reader that raised fails the run instead of leaving the hold waiting.
            for task in self._tasks:
                if task.done():
                    task.result()
            # Read the queued reports only when a released event or a body size
            # lacks one: this loop turns several times between two clock calls,
            # and a read that finds nothing costs a ZMQ call and its exception.
            # The reader task (`_read_reports`) takes the others.
            reports, released = self._reports, self.rt.released
            if (
                any(not reports[ch].keys() >= released[ch] for ch in self.streams)
                or self._unsized()
            ):
                self._take_queued()
            unreported, unreturned = [], []
            # A handled seq leaves the runtime's released set, so a pass scans
            # only the open events, not every event of the run. On each channel
            # it stops at the first event it cannot handle yet, so returns pass
            # in stream order whatever order they reach the hold in.
            for ch in self.streams:
                for seq in sorted(released[ch]):
                    key, final = reports[ch].get(seq, (None, False))
                    if key is None and self.open:
                        # Named by its seq on `stream`, as `ch#seq` on another.
                        unreported.append(seq if ch == self.stream else f"{ch}#{seq}")
                        break
                    # With no request open, an unreported event is a closed one's.
                    if final and key not in self.cancelled:
                        if key not in self._held:
                            unreturned.append(key)
                            break
                        self.open.pop(key, None)
                        self._arrivals.pop(key, None)
                        if self.start_model is not None:
                            self.start_model.returned(key)
                        if self.conn_pool is not None:  # finals pass in stream order
                            worker = self._workers.pop(key)
                            self.conn_pool.router.returned(worker)
                            self.conn_pool.release(
                                worker, self._finals.pop(key, self.rt.now)
                            )
                        if (ret := self._held.pop(key)) is not None:
                            self._returns.put_nowait(ret)
                    released[ch].discard(seq)
            unreturned += [key for key in self.closed if key not in self._held]
            if self.closed and not unreturned:
                for key in self.closed:
                    if (ret := self._held.pop(key)) is not None:
                        self._returns.put_nowait(ret)
                self.closed.clear()
            # Behind an ingress no request is stamped before its body size is in.
            unsized = self._unsized()
            if unreported or unreturned or self._passing or unsized:
                self._changed.clear()
                try:
                    await asyncio.wait_for(self._changed.wait(), DIAG_S)
                except TimeoutError:
                    # An errored return leaves its key open with no return to pass.
                    errored = [k for k, ret in self._held.items() if ret is None]
                    if unreported and errored:
                        raise UnansweredRequests(
                            f"requests {errored} failed mid-stream: released stream "
                            f"seqs {unreported} were not reported after {DIAG_S} wall "
                            "seconds"
                        ) from None
                    if unsized:
                        logger.warning(
                            "traffic at %s: no worker reported the body size of %s "
                            "after %s wall seconds; still waiting",
                            self.rt.now,
                            unsized,
                            DIAG_S,
                        )
                    if unreported or unreturned or self._passing:
                        logger.warning(
                            "traffic at %s: released stream seqs %s not reported, "
                            "returns of %s not received after %s wall seconds; "
                            "still waiting",
                            self.rt.now,
                            unreported,
                            unreturned,
                            DIAG_S,
                        )
                continue
            ready, ended = self._loop_tasks.look()
            if not ready and not ended:
                self._stamp_sends()
                if not self._caught_up:
                    return
                for fut in self._caught_up:
                    fut.set_result(None)
                self._caught_up.clear()
                continue
            spins += 1
            if spins == SPIN_DIAG:
                logger.warning("traffic: tasks %s never block; still waiting", ready)
            await asyncio.sleep(0)

    def _earliest(self, heap: list) -> float:
        """The earliest wait open in `heap`, dropping those above it that are
        not; ``+inf`` for none."""
        while heap and heap[0][2] not in self._waiters:
            heapq.heappop(heap)
        return heap[0][0] if heap else math.inf

    def _close(self) -> None:
        self.rt.close()
        for task in self._tasks:
            task.cancel()
        # The waits aiperf left pending (`finish`), in the order asked: each
        # task waiting on one ends there, its callback never run.
        waits, self._waiters = self._waiters, {}
        for fut in waits:
            fut.cancel()
        self._pub.close(linger=0)
        self._pull.close(linger=0)
        if self.open:
            raise UnansweredRequests(
                f"the run finished with requests {list(self.open)} sent but never "
                "given their final response"
            )


class _ClockWait(asyncio.Future):
    """A clock wait (`TrafficLP.wait`). However it completes, by its result, an
    exception or a cancel (a waiting task's cancel cancels it), it hands the
    tasks waiting on it to its loop's next look at once, before its callbacks,
    the tasks' wakeups among them, can run."""

    def __init__(self, tasks: "_LoopTasks") -> None:
        super().__init__(loop=tasks.loop)
        self.tasks = tasks

    def set_result(self, result) -> None:
        super().set_result(result)
        self.tasks.woke(self)

    def set_exception(self, exception) -> None:
        super().set_exception(exception)
        self.tasks.woke(self)

    def cancel(self, msg=None) -> bool:
        if not super().cancel(msg):
            return False
        self.tasks.woke(self)
        return True


class _LoopTasks:
    """The tasks of one event loop, each as its last read found it.

    The loop's task factory hands each task it creates to the next look. A read
    keeps the future a task waits on, and a task cannot run while that future
    is pending, so a look reads again only the tasks whose futures are done
    and those its last read found waiting on none. A clock wait says when it
    completes (`_ClockWait`); the done ones among the other futures kept, one
    pass in C finds (`asyncio.Future.done` over each). So the Python a look
    runs grows with what changed since the last look, and its pass with the
    tasks waiting on something other than the clock, not with the loop's
    tasks: most of aiperf's parked tasks wait on the clock.
    """

    def __init__(self, loop) -> None:
        self.loop = loop
        # Each task its last read found waiting on a pending asyncio future
        # other than one of this loop's clock waits.
        self._waiting: dict[asyncio.Task, asyncio.Future] = {}
        # The tasks its last read found waiting on each pending clock wait.
        self._clocked: dict[_ClockWait, list[asyncio.Task]] = {}
        # The tasks to read at the next look: those created since the last one,
        # and those it found ready or waiting on a future asyncio's C pass
        # cannot read.
        self._unread = set(asyncio.all_tasks(loop))
        self._previous = loop.get_task_factory()
        self._factory = self._create
        loop.set_task_factory(self._factory)

    def _create(self, loop, coro, **kwargs) -> asyncio.Task:
        if self._previous is None:
            task = asyncio.Task(coro, loop=loop, **kwargs)
        else:
            task = self._previous(loop, coro, **kwargs)
        self._unread.add(task)
        return task

    def look(self) -> tuple[list[str], bool]:
        """The names of the loop's tasks, but the current one, not waiting on a
        pending future, and whether one has ended since the last look.

        A task that ends queues its done callbacks behind the current task, so
        they run only on the loop's next turn.
        """
        if self.loop.get_task_factory() != self._factory:
            raise RuntimeError(
                "the event loop's task factory was replaced after the traffic LP "
                "set its own: the hold no longer sees the tasks the loop creates"
            )
        me = asyncio.current_task()
        waiting = self._waiting
        woken = list(
            itertools.compress(waiting, map(asyncio.Future.done, waiting.values()))
        )
        unread, self._unread = self._unread, set()
        ready, ended = [], False
        for task in itertools.chain(woken, unread):
            waiting.pop(task, None)
            if task is me:
                continue
            if task.done():
                ended = True
            # ponytail: Task._fut_waiter is private; a loop-level idle hook would not be.
            elif (waiter := task._fut_waiter) is None or waiter.done():
                ready.append(task.get_name())
                self._unread.add(task)
            elif isinstance(waiter, _ClockWait) and waiter.tasks is self:
                self._clocked.setdefault(waiter, []).append(task)
            elif isinstance(waiter, asyncio.Future):
                waiting[task] = waiter
            else:
                self._unread.add(task)
        return ready, ended

    def woke(self, wait: _ClockWait) -> None:
        """`wait` completed: the next look reads the tasks waiting on it."""
        self._unread.update(self._clocked.pop(wait, ()))

    def close(self) -> None:
        """Give the loop back the task factory it had, unless another replaced ours."""
        if self.loop.get_task_factory() == self._factory:
            self.loop.set_task_factory(self._previous)
