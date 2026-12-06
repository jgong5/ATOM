# SPDX-License-Identifier: MIT
"""aiperf's credit router with the traffic LP on both directions.

Every credit leaves through ``send_credit`` (``CreditIssuer._issue_credit_internal``
is its one call site), so the traffic LP takes it there, with its rank among
the requests sent at its instant (`send_rank`) and the worker upstream gives
it, whose connections it takes one from (`TrafficLP.route`); every return
reaches the strategy only through the return callback, so the hold wraps it. aiperf's
cancel of the requests in flight goes through the traffic LP first. The
controller hears when the traffic LP is done, or the error that failed it.

Under ``COMPASS_HARNESS_AIPERF_START`` the traffic LP's start model reads each
credit as it is sent (`aiperf_start.sent_of`), the conversation sizes from
aiperf's own memory-map index for this benchmark, and mirrors the sticky
entries aiperf's branch orchestrator moves (`aiperf_start.StickyMirror`).
"""

import asyncio

from aiperf.common.enums import CommAddress
from aiperf.common.messages import BaseServiceErrorMessage, ProfileCancelCommand
from aiperf.common.models.error_models import ErrorDetails
from aiperf.credit.sticky_router import StickyCreditRouter

from compass_harness import aiperf_start
from compass_harness.controller import TrafficDone
from compass_harness.scheduler import FIRE_ORDER, ClockPacedLoopScheduler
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
        super().__init__(*args, service_id=service_id, **kwargs)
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
        self._routing = None  # the key send_credit is routing, for the pool
        if (model := self.traffic.start_model) is not None:
            model.sizes = aiperf_start.ConversationSizes.for_benchmark(
                self.run.benchmark_id
            )
        ClockPacedLoopScheduler.clock = self.traffic
        self.traffic.done.add_done_callback(self._on_finish)

    async def send_credit(self, credit) -> None:
        key = credit_key(credit.phase, credit.phase_index, credit.id)
        if self.traffic.start_model is None:
            self.traffic.send(key, send_rank(credit), FIRE_ORDER.get())
        else:
            self.traffic.send(
                key,
                send_rank(credit),
                sent=aiperf_start.sent_of(credit, len(self._workers)),
            )
        # Upstream picks the worker and tracks it before its first await.
        self._routing = key
        await super().send_credit(credit)

    def _track_credit_sent(self, worker_id: str, credit_id: int) -> None:
        if self._routing is not None:
            self.traffic.route(self._routing, worker_id)
            self._routing = None
        super()._track_credit_sent(worker_id, credit_id)

    def register_child_routing(self, parent_correlation_id: str) -> None:
        super().register_child_routing(parent_correlation_id)
        if (model := self.traffic.start_model) is not None:
            model.router.register_child(parent_correlation_id)

    def release_child_routing(self, parent_correlation_id: str) -> None:
        super().release_child_routing(parent_correlation_id)
        if (model := self.traffic.start_model) is not None:
            model.router.release_child(parent_correlation_id)

    def evict_unclaimed_sticky(self, parent_correlation_id: str) -> None:
        super().evict_unclaimed_sticky(parent_correlation_id)
        if (model := self.traffic.start_model) is not None:
            model.router.evict_unclaimed(parent_correlation_id)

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
        """Fail the run in aiperf, then stop the loop, which fails this service.

        The controller records the error and exits non-zero once the records
        manager has finished on the cancel; nothing else would tell it, since
        it never watches a service process after registration."""
        try:
            await self._bus.publish(
                BaseServiceErrorMessage(
                    service_id=self.service_id, error=ErrorDetails.from_exception(error)
                )
            )
            await self._bus.publish(
                ProfileCancelCommand(
                    service_id=self.service_id, reason_detail=f"traffic LP: {error!r}"
                )
            )
        finally:
            asyncio.get_running_loop().stop()
