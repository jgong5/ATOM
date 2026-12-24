# SPDX-License-Identifier: MIT
"""aiperf's credit router with the traffic LP on both directions.

Every credit leaves through ``send_credit`` (``CreditIssuer._send_admitted_turn``
is its one call site), so the traffic LP takes it there, with its rank among
the requests sent at its instant (`send_rank`) and what it reads of the credit
(`aiperf_start.sent_of`); every return of a request reaches the strategy only
through the return callback, so the hold wraps it. aiperf's cancel of the requests
in flight goes through the traffic LP first. The controller hears when the traffic LP is done, or the error that failed it.

Under ``COMPASS_HARNESS_AIPERF_START`` the traffic LP's start model reads the
conversation sizes from aiperf's own memory-map index for this benchmark.
The start model, or with ``COMPASS_HARNESS_CONN_POOL`` the connection pool,
routes each credit on a copy of this router's choice of worker
(`aiperf_start.StickyMirror`), which mirrors the sticky entries aiperf's
branch orchestrator moves.
"""

import asyncio

from aiperf.common.enums import CommAddress
from aiperf.common.messages import BaseServiceErrorMessage
from aiperf.common.models.error_models import ErrorDetails
from aiperf.credit.sticky_router import StickyCreditRouter

from compass_harness import aiperf_start
from compass_harness.controller import TrafficDone
from compass_harness.scheduler import FIRE_ORDER, ClockPacedLoopScheduler
from compass_harness.timesource import SimTime
from compass_harness.traffic_lp import (
    CONN_POOL_ENV,
    ConnPool,
    TrafficLP,
    conn_pool_on,
)
from compass_harness.transport import credit_key


def send_rank(credit) -> tuple:
    """A credit's rank among the requests sent at its instant, the same in every run.

    Its phase, its conversation (a trace id, which aiperf suffixes for a
    subagent) and its turn, then its cache-bust marker, digested from the
    benchmark id, which tells two replays of one trace apart where aiperf marks
    them. Not its id: aiperf numbers credits in the order it sends them, the
    order that varies from run to run; nor its correlation id, which
    ``session_ids`` draws from the trace and branch ranked here. Two credits
    that tie are one trace's turn replayed twice unmarked, the same body either
    way round.
    """
    return (
        -1 if credit.phase_index is None else credit.phase_index,
        str(credit.phase),
        credit.conversation_id,
        credit.turn_index,
        credit.cache_bust_marker or "",
    )


class CompassCreditRouter(StickyCreditRouter):
    def __init__(self, *args, service_id: str, **kwargs) -> None:
        super().__init__(*args, service_id=service_id, clock=SimTime, **kwargs)
        self.service_id = service_id
        # Tells the controller when the traffic LP is done or fails.
        self._bus = self.comms.create_pub_client(CommAddress.EVENT_BUS_PROXY_FRONTEND)
        self.traffic = TrafficLP.from_env()
        if conn_pool_on():
            if self.traffic.start_model is not None:
                raise ValueError(
                    f"{aiperf_start.ENV} stamps no request's connection: refused "
                    f"with {CONN_POOL_ENV}"
                )
            # aiperf's own connector settings, as its workers' transports read them.
            from aiperf.common.environment import Environment

            self.traffic.conn_pool = ConnPool(
                Environment.HTTP.KEEPALIVE_TIMEOUT, Environment.HTTP.FORCE_CLOSE
            )
        if (model := self.traffic.start_model) is not None:
            model.sizes = aiperf_start.ConversationSizes.for_benchmark(
                self.run.benchmark_id
            )
        ClockPacedLoopScheduler.clock = self.traffic
        self.traffic.done.add_done_callback(self._on_finish)

    async def send_credit(self, credit) -> None:
        if credit.no_request:
            # aiperf answers it itself, in wall time, and no worker sends anything.
            raise ValueError(
                f"Compass does not pace a turn that sends no request: turn "
                f"{credit.turn_index} of {credit.conversation_id}"
            )
        key = credit_key(credit.phase, credit.phase_index, credit.id)
        sent = None  # read only for a copy of this router's choice of worker
        if self._mirror is not None:
            sent = aiperf_start.sent_of(credit, len(self._workers))
        self.traffic.send(key, send_rank(credit), FIRE_ORDER.get(), sent)
        await super().send_credit(credit)

    @property
    def _mirror(self) -> aiperf_start.StickyMirror | None:
        """The traffic LP's copy of this router's choice of worker: the start
        model's or the connection pool's, refused together; None with neither."""
        if (model := self.traffic.start_model) is not None:
            return model.router
        if (pool := self.traffic.conn_pool) is not None:
            return pool.router
        return None

    def register_child_routing(
        self, parent_correlation_id: str, child_correlation_id: str | None = None
    ) -> None:
        super().register_child_routing(parent_correlation_id, child_correlation_id)
        if (mirror := self._mirror) is not None:
            mirror.register_child(parent_correlation_id, child_correlation_id)

    def release_child_routing(self, parent_correlation_id: str) -> None:
        super().release_child_routing(parent_correlation_id)
        if (mirror := self._mirror) is not None:
            mirror.release_child(parent_correlation_id)

    def evict_unclaimed_sticky(self, parent_correlation_id: str) -> None:
        super().evict_unclaimed_sticky(parent_correlation_id)
        if (mirror := self._mirror) is not None:
            mirror.evict_unclaimed(parent_correlation_id)

    def set_return_callback(self, callback) -> None:
        super().set_return_callback(self.traffic.hold(callback, send_rank))

    async def wait_for_workers(self, timeout: float) -> None:
        await super().wait_for_workers(timeout)
        await self.traffic.subscribed(len(self._workers))

    async def cancel_all_credits(self) -> None:
        """Close the requests in flight on the clock first, then cancel upstream:
        each one's stamped cancel is written before its worker drops it."""
        if not self.traffic.done.done():
            await self.traffic.cancel()
        await super().cancel_all_credits()

    def mark_credits_complete(self) -> None:
        super().mark_credits_complete()
        self.traffic.finish()

    def _on_finish(self, done: asyncio.Future) -> None:
        if done.cancelled():
            return
        if done.exception() is None:
            # The controller's shutdown waits for this: until the +inf grant the
            # loop was blocked in the traffic LP's last clock wait.
            asyncio.ensure_future(
                self._bus.publish(TrafficDone(service_id=self.service_id))
            )
        else:
            # The traffic LP failed: a request was open at the +inf grant, or one
            # failed mid-stream before it.
            self.exception(f"traffic LP: {done.exception()!r}")
            asyncio.ensure_future(self._fail(done.exception()))

    async def _fail(self, error: BaseException) -> None:
        """Fail the run in aiperf, and leave this service up.

        The controller records the error, cancels the run, as this service is
        one it requires, and exits non-zero; its shutdown ends this process.
        Ending it here would drop what ZeroMQ has not sent yet."""
        await self._bus.publish(
            BaseServiceErrorMessage(
                service_id=self.service_id, error=ErrorDetails.from_exception(error)
            )
        )
