# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""aiperf's proxy manager, which ends each proxy's thread before its sockets close."""

import asyncio

import zmq
from aiperf.common.hooks import on_stop
from aiperf.controller.proxy_manager import ProxyManager


class CompassProxyManager(ProxyManager):
    """aiperf's own stop closes the sockets under the thread still running
    ``zmq.proxy_steerable`` on them, which can crash the process."""

    def __init__(self, run, **kwargs) -> None:
        super().__init__(run=run, **kwargs)
        comm = run.cfg.comm_config
        for config in (
            comm.event_bus_proxy_config,
            comm.dataset_manager_proxy_config,
            comm.raw_inference_proxy_config,
        ):
            config.enable_control = True

    @on_stop  # aiperf runs a subclass's stop hooks before its base's
    async def _end_proxy_threads(self) -> None:
        for proxy in self.proxies:
            if proxy.proxy_task is None:  # never started
                continue
            with proxy.context.socket(zmq.REQ) as control:
                control.linger = 0
                control.connect(proxy.config.control_address)
                await control.send(b"TERMINATE")
                await asyncio.wait([proxy.proxy_task])
