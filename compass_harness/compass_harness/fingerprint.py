# SPDX-License-Identifier: MIT
"""The sha256 of each aiperf function compass_harness overrides, calls or relies on.

Read from the installed aiperf's source files with ``ast``, never by importing
them: the package bootstrap runs this while aiperf's plugin registry is still
loading.
"""

import ast
import hashlib
import importlib.util
from pathlib import Path

PINNED = {
    # ClockPacedLoopScheduler overrides or calls these.
    "aiperf.common.loop_scheduler:LoopScheduler.__init__": "1574bde815f4694c85eb5bde12d15be4a974eb7ca051108ba09a61191cb1876c",
    "aiperf.common.loop_scheduler:LoopScheduler._safe_callback": "e6c686b7c1071305a99f1813b71f93e8e42247e7bf3ecf9b19a9da969f3aa685",
    "aiperf.common.loop_scheduler:LoopScheduler._track_handle_and_return_id": "cbfbeb17b022c775435a5383e98e0042af5c23ee9dc9108dc87add6ce3f63b4a",
    "aiperf.common.loop_scheduler:LoopScheduler.execute_async": "6cf85a7ae70cfd91d4b188c4882d81cebfc0217fe2c41f0c3bd9a158b607786e",
    "aiperf.common.loop_scheduler:LoopScheduler.schedule_later": "d8f82f53741e9fa6a0abade24378645878ed471ced9f19c6fd489ae029f5253c",
    "aiperf.common.loop_scheduler:LoopScheduler.schedule_at": "0f1b5a3dc48dd4b390fe0962b96ebef3c75f615f04a1dd10184c6eba7fbb09b5",
    "aiperf.common.loop_scheduler:LoopScheduler.schedule_at_perf_sec": "88b7aeddab87e3d362890d3ee885989dbb0b6b616f6cb6658332f5cee16a78c8",
    "aiperf.common.loop_scheduler:LoopScheduler.schedule_at_perf_ns": "853e3aae8ffce1c3dcf0555aee3936df57359f4a7ddc4cd42de92627fc75a4ca",
    "aiperf.common.loop_scheduler:LoopScheduler.cancel_handle_id": "d663bfc46cc0fdec980a0db888e05b45549bb3922a50695b9efd9356cc514f66",
    "aiperf.common.loop_scheduler:LoopScheduler.cancel_all_pending": "d14a971cd9ed638d54f740d3ce453328c255b051032f9165e43df85487e55094",
    "aiperf.common.loop_scheduler:LoopScheduler.cap_pending_delay": "56ee36b0bb017ffeff60db41f3b72b484e7858d0b1809c0df1d4aa1c72a7e5c2",
    "aiperf.common.loop_scheduler:LoopScheduler.cap_pending_delay_for_group": "116cae01d07c61e3cafcb138eaa70f56862066c9e6e9e40e662af63e32b78e12",
    # CompassTransport: headers, the send, the per-event callback on the SSE
    # read path, the comment packet, and the record fields read after the send.
    "aiperf.transports.base_transports:BaseTransport.build_headers": "b767c54d1eeffe4c4ebe26a908d5a4e8db35b213c3422c9909904d98a1c180cd",
    "aiperf.transports.aiohttp_transport:AioHttpTransport.send_request": "c111b77abe87c681350f8f1d17cf0622043f2398fcb36b2034220dbf1911bf8b",
    "aiperf.transports.aiohttp_client:AioHttpClient.post_request": "d8f6eb56b4f951a70c8aa988a156f6d8f119b3497c4036bb97420c3c11b7f0ad",
    "aiperf.transports.aiohttp_client:AioHttpClient._request": "463f3c840c24c8eaef0a58bc1dfed89f1da98adb3adae0e92560606a0c9b3a45",
    "aiperf.common.models.record_models:SSEMessage.parse": "cc2d0c293b306d913495ab66408b621a69e62a18b2b4831aeac9d743abfcb0ee",
    "aiperf.workers.inference_client:InferenceClient._finalize_request_record": "67cf49d73d693cb3d27b57a536db40c8023ce310833efa307c6aad6b9f85fbce",
    # CompassCreditRouter: the stamp on the one send, the hold on the one return
    # path, the callback that no turn Compass sends reaches, the worker wait, the
    # finish, the clock its phases take, and the manager that builds the router.
    "aiperf.credit.sticky_router:StickyCreditRouter.__init__": "256fc0daaaf9ad9988405d82e7829f026aa924830feae2439a4c16d905d003de",
    "aiperf.credit.sticky_router:StickyCreditRouter.send_credit": "a17e9909bbfde559f43401d85a9b9a0a0d6991b4adbc3c869357ea872db895c6",
    "aiperf.credit.sticky_router:StickyCreditRouter.set_return_callback": "4debf458e16ad7f804e0700572ace0c210c2bb3a586906545a72643445c401de",
    "aiperf.credit.sticky_router:StickyCreditRouter._handle_router_message": "1aa79d5cc24fc79a9d609e4bb33503ffd640220719a80077b204ca5846c7eb43",
    "aiperf.credit.sticky_router:StickyCreditRouter._handle_credit_return": "83478f2ec13cefe742ce65c3eb4c6835f44c6c1dad08693e031dd3321dc60780",
    "aiperf.credit.sticky_router:StickyCreditRouter._fire_virtual_return": "a95480ebbd49fdaa4cac4cf494ec52d90e2a793a943ee982060834182252d6e4",
    "aiperf.credit.sticky_router:StickyCreditRouter.wait_for_workers": "59526cfc2479b662313aafdade5ae8c15fe8c3e1adfd74ba8e782b4cfb49847c",
    "aiperf.credit.sticky_router:StickyCreditRouter.mark_credits_complete": "65c1844f45499a4d94207e446f5fc58919c9ff8341295d9f0fe46134f913b119",
    "aiperf.credit.sticky_router:StickyCreditRouter.clock": "e19c2fa2c0259afb84e700b50666487ebecbaf208deb268cb10d2392dc0bf2b0",
    # The connection pool (traffic_lp.ConnPool): the keepalive and force-close
    # settings each worker's connector takes.
    "aiperf.common.environment:_HTTPSettings": "d1dc17f53cdbdf62283a92c231056f70af9b36bd86e46d0286547970e91a812c",
    "aiperf.credit.issuer:CreditIssuer._send_admitted_turn": "495f24be94e956a58e08ffa318ec83545d1536d808ce47f40b9e260488748cf2",
    "aiperf.timing.phase_orchestrator:PhaseOrchestrator._start_orchestrator": "2f84c93d885c6e68b77d0de540043dc84e62ff996e5b587f39c8722b350b8b30",
    "aiperf.timing.manager:TimingManager.__init__": "4afa8eddb10b8c2b7d1b647adf49a6102f7ce285bc5614b0735be5c55201a9fd",
    # A failed traffic LP: the controller keeps the router's service error as an
    # exit error, and cancels the run for a service it requires.
    "aiperf.controller.system_controller:SystemController._process_service_error_message": "4864bbf8c36710293010f9309e2aed7f034fb8b1b5fba9db6d10d1c83d27e8f0",
    "aiperf.controller.system_controller:SystemController._is_required_service": "83ed2c972f4446ab36b0df4cce091df4f9b0c4244395ca9e006e7f6e10a2562b",
    "aiperf.controller.system_controller:SystemController._abort_for_required_service_failure": "36c9bfdce07a6a6e0cb2231c83e88d70a483da33bddbcce75da830a64b93f88f",
    "aiperf.controller.system_controller:SystemController._cancel_profiling": "311cb0e774f2674eec9c3a1ebb3acad4d90ed070dede612a36790a03e2a895f6",
    # CompassSystemController: the registrations it reads, the configure step it
    # extends, the start step and what it raises on, the shutdown barrier it
    # joins, and the bus that routes TrafficDone.
    "aiperf.controller.system_controller_dispatch:SystemControllerDispatchMixin._on_registration": "67c1e0c9c106a9919c9a27e6957bd41d8ee8724e7ff7bb74eeff55010c851381",
    "aiperf.controller.system_controller:SystemController._start_services": "d095631bcbc7156ead9a2b4e770f7e847984cb0b72753decabfcd22d7ef9374b",
    "aiperf.controller.system_controller:SystemController._bootstrap_services": "ddce668f39067a8b9cc3ec6f7431d72a70ea8d9ba66eec96c164bd42144efe5c",
    "aiperf.controller.system_controller:SystemController._profile_configure_all_services": "21c3b7cf98a8b8af87de0077a8c20a25a7d522a5fa2d66b10f5e93520fae0705",
    "aiperf.controller.system_controller:SystemController._start_profiling_all_services": "96dbb184bacdc5e8d09809c550be7dd6626550058e5f034e0798b37b6f8adc48",
    "aiperf.controller.system_controller:SystemController._parse_responses_for_errors": "3737d106bb5fbf82aaeed65a592e73707e3f4b578195af371f6e2052e7eebf6a",
    "aiperf.controller.system_controller:SystemController._check_and_trigger_shutdown": "7411d850587929eb7d643113b52c9bf35fe8283c561a9c2322ccbbca1ade984b",
    "aiperf.controller.result_join_coordinator:ResultJoinCoordinator": "cd2f8addd6db0783468fdcda1c7968e0f4d3dc15530ce25b5e07b1dbf5f4ffab",
    "aiperf.zmq.pub_client:ZMQPubClient._determine_topic": "6e4985da168ac2055429f2b650d36409a2af5e7cf8ca02cc8c2ebd0d9bd05b94",
    "aiperf.zmq.sub_client:ZMQSubClient._handle_message": "4208e80ca2f197d079e9bc301014d04f83be3d0842f060e0b45d12d0306f4f5f",
    # The time source: what reads the rebound ``time``, ``uuid4`` and
    # ``process_clock``, the idle watchdog the strategy moves onto the clock,
    # the deadline wait ClockPhaseRunner overrides, and the orchestrator that
    # builds the runner.
    "aiperf.workers.worker:Worker._make_content_callback": "6a7fadeea80532c498783a71b8afcafc97937f6473ce95dcb18533d52707b325",
    "aiperf.timing.phase.lifecycle:PhaseLifecycle.now_ns": "4c94cdd511f8581b12bca80b0341b96b72e078ee21b8041abe64ea9be3b07b95",
    "aiperf.timing.phase.lifecycle:PhaseLifecycle.start": "dd03ad4a512ad95034b42316b6dc8821d6276b3221ac8919a79188779e551038",
    "aiperf.timing.phase.lifecycle:PhaseLifecycle.mark_sending_complete": "c20cd3999f24ed0d9c0d2ebf4b510cc8d7ca6f7913a593d4c4407236fd9d24c8",
    "aiperf.timing.phase.lifecycle:PhaseLifecycle.mark_complete": "7d1544cf376b4a338314c802a8788e6c8879df3a90674ba71e25d6de670d3ae1",
    "aiperf.timing.phase.lifecycle:PhaseLifecycle.time_left_in_seconds": "7dfd8c609c21c196a12bbe322e86e0bf495a4f1f409262fd764c363e2fa54337",
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy.enforce_system_idle_cap": "410f76de8a195bb73cc6b1f920c27a48f8fb42f9c38e6ad7f6c45e20772ff22b",
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy._arm_system_idle_watchdog": "a63e64ba62d956ae784fa2aefb480f25dffec6d6cae10599b1157399d8e3f785",
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy._run_system_idle_watchdog": "be75be66b6069177145e672f4ffa7aa26252b95895bfd2c99faf8e49a11b7939",
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy._cancel_system_idle_watchdog": "272b852cce3db18c82e8a85d01588bb280ad9633fa0e88b68f180fc9fef53160",
    "aiperf.timing.phase.runner:PhaseRunner._wait_for_event_with_timeout": "5c75866f2ada42d44db23a86badf211798d649d9beacd777ebf436134f532876",
    "aiperf.timing.phase.runner:PhaseRunner._wait_for_returning_complete": "f65117bf04c89a4ebaec6c34e8d8473be05ee72a5c23441099eed17ba54019c4",
    # The phase's lifetime, whose end withdraws its grace deadline from the
    # traffic LP (ClockPhaseRunner.run).
    "aiperf.timing.phase.runner:PhaseRunner.run": "05d67d606cea7d9b7ace67f486b70a80a797404c0116998be88f78dfe20114e2",
    # The accelerated warmup's drain ClockPhaseRunner moves onto the clock, and
    # the handoff that waits on it.
    "aiperf.timing.phase.runner:PhaseRunner._wait_for_accelerated_warmup_wire_drain": "89b02fa3f70bf569ed244bf8585c148f4574eb8f978f8b34cfcfd422ba92098a",
    "aiperf.timing.phase.runner:PhaseRunner._wait_for_accelerated_warmup_handoff": "c15f372abf4b000bed18051148c7dc5e23741fde65ebf376511ce63150e541cd",
    # The per-trace idle cap ClockReplayBarrierCoordinator moves onto the clock:
    # the arming it overrides, the cap its timer runs, what defers that cap and
    # runs it again, and every cancel of that timer.
    "aiperf.timing.replay_dependencies:ReplayBarrierCoordinator._arm_root_idle_watchdog": "6feb2d1944df2ee7a6ef810ec959ada10d70ddcaed919756fba244bfc18468bc",
    "aiperf.timing.replay_dependencies:ReplayBarrierCoordinator._enforce_root_idle_cap": "e8adb6797609827187f539acb0c6c01807e9152a336cef4d5438aaa4c6c9e1c4",
    "aiperf.timing.replay_dependencies:ReplayBarrierCoordinator._on_root_timer_done": "833685d58e8151e34de6b296c7d4e9667567a9a41e852fdc661eb6b0b831b937",
    "aiperf.common.loop_scheduler:LoopScheduler.running_count_for_group": "f5e47c7b72750780dfa9943bc00087fb4ed3a4353713af806a1a54ae84bac02e",
    "aiperf.timing.replay_dependencies:ReplayBarrierCoordinator.observe_issued": "23f845965ed4ef214d75e01aa617b120afe7e626eebdbf2db31b49825ea3c4ff",
    "aiperf.timing.replay_dependencies:ReplayBarrierCoordinator.close_root": "5fe7fbac0541a1701d8adf0aaecd5f913d80a47c9599c3fa0b28f69ad963e6ae",
    "aiperf.timing.replay_dependencies:ReplayBarrierCoordinator.cancel_pending": "c8cebac957f4a7ef679c8509f8b16144f9aea7c9c717ff113f0f025d452e1921",
    "aiperf.timing.phase_orchestrator:PhaseOrchestrator._execute_phases": "4e3ce03b4ca3328b5a524b7f3e9a263a14972106f1c271ffb10455a56cd72142",
    "aiperf.cli_runner:_make_benchmark_run": "f804f11878e985466855f13604390f7b68143da9f8fccb9f22255d67b884f1cc",
    # Each session id these mint, with the locals session_ids.SITES names.
    "aiperf.timing.conversation_source:ConversationSource.next": "caf76258b60ef19c0496b9519beee7d9161d90d55d037a6a855ebb052a564a31",
    "aiperf.timing.conversation_source:ConversationSource.start_branch_child": "59d9f54e4e8364b4943b510447614a1ea875567b7bbfddd08f4617fdcfd1f97c",
    "aiperf.timing.conversation_source:ConversationSource.start_pre_session_child": "947ab6d2f1e74f6f93ac4e7ddf90210fdc82eea7c8c158c990025d4f57845882",
    "aiperf.timing.trajectory_source:Trajectory": "3f6a4447a770d6f8410fff7d9bec5204bca90b61f7855460450dc5495340531a",
    "aiperf.timing.trajectory_source:TrajectorySource._snapshot_for": "4f5aaca8453e40c3412f3e38b5f672315da6f954c9e8a86fc53a6b87bdb0ed4c",
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy._build_handoff_trajectories": "75dc4d46289b7a5667333b3f762705aaeaf88a55aa2b66dfa74545f0e8a73208",
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy._build_session_for_trace": "2f67d9a0e6786baf71409b4423f17d1848884e39450cbd8d32c3ee427a89a871",
    # Every service starts by fork: a real run's, to take that binding
    # (session_ids.bind_by_fork); a simulated run's, to pass aiperf's
    # parent-death check (start_by_fork): the one start-method setting aiperf
    # makes, its one caller, and the service start.
    "aiperf.cli_runner._process_setup:_configure_multiprocessing_start_method": "09f9ae3d4d97fec66f7c3559af51b638d51a8330cb9c6f2f2da9e18b9a3c5ceb",
    "aiperf.cli_runner._single_run:_run_single_benchmark": "5c290d112a60d38844c03ff81af09d999f4e56b1c23e4bd86ddc56e979482ae3",
    "aiperf.controller.multiprocess_service_manager:MultiProcessServiceManager.run_service": "48903337c37faa542d78a3ff6f9d6175817e1f1484b9ae2e95b854a312f57bc7",
    # The start model (COMPASS_HARNESS_AIPERF_START, aiperf_start) and the
    # connection pool: the sticky entries the router's overrides mirror and
    # the load their StickyMirror copies, each send's included, and when a
    # truncated turn, which the phase runner refuses, would free one; the start
    # model's memory-map index, and the worker's session path it prices.
    "aiperf.credit.sticky_router:StickyCreditRouter._track_credit_sent": "bd42614eeb9938ad85a8abc816c58c2731f9c7b9c6a09a7544af1f2943c408c1",
    "aiperf.credit.sticky_router:StickyCreditRouter.register_child_routing": "ead237ab341f2d3fd3f90ec1aacdbcba0ce2f84479409ab21f441ad79ef2ff24",
    "aiperf.credit.sticky_router:StickyCreditRouter.release_child_routing": "5648239184d9aba127453ea559c66c06da5f93458d06cb3dc5713cb5db2efce3",
    "aiperf.credit.sticky_router:StickyCreditRouter.evict_unclaimed_sticky": "8918fb834df4fd61153e14d5a2f2ca69574d7a2109d4d933422c55e43130e7a6",
    "aiperf.credit.sticky_router:StickyCreditRouter._pop_entry": "9f660105f6e60ba72fb6009f6d99d19affc879b888a24aba0f0b1a61bf998974",
    "aiperf.timing.phase.runner:PhaseRunner._maybe_construct_branch_orchestrator": "69eb92cac760c674b86c8af8c83dfb68b073cf546166d65c111578b75e405fb9",
    "aiperf.credit.sticky_router:StickyCreditRouter._register_worker": "27dbda6ccf5052f2d1e73c10e657eed85f5f83b54c9c86efd32caf1b423720be",
    "aiperf.dataset.dataset_manager:DatasetManager._run_mmap_paths": "ac4d3b5a8926ad45851193b02073dfee7a24c1aafc16e3a3048c401fea7cdb4e",
    "aiperf.workers.worker:Worker._process_credit_with_session": "9d593d3d154100e44414af629c813265f50a38eabb7cbecc392d7cc34c00387d",
    "aiperf.workers.worker:Worker._handle_terminal_disposition": "22213cb528263a8fd9dfb242ea690ed25c1eda9ed9113b67b2db00735b0acac5",
    # The start model's connect_waits: a worker's one HTTP client and its pool,
    # how that hands a connection out, and how the worker's loop takes the
    # credits waiting, a task each.
    "aiperf.transports.aiohttp_transport:AioHttpTransport._init_aiohttp_client": "fbd149fd70f8971589b6cabbf43db554c70d3f13559cf510b3dc97b8286742df",
    "aiperf.transports.aiohttp_client:AioHttpClient.__init__": "0f9c9ee8f81508a45fbca1bfd8caf6caf10778c0809bfcde60191c295609fa84",
    "aiperf.transports.aiohttp_client:create_tcp_connector": "f6cfe18b2b0dda8ebdb9fe641feb068f3a745a9bc1271201e231f831bbd0c7f3",
    "aiperf.transports.http_defaults:AioHttpDefaults": "407bdb0d4b84971e8aa935fbca764e30a272217f789983011283f4eebc9f6349",
    "aiperf.transports.aiohttp_client:PoolCheckingTCPConnector": "7a141b508008fd9af3b7cd13a9f216b51dfc873b4d4a0ba4553b201c35e2708e",
    "aiperf.zmq.fd_reader:FdEdgeReader._pump": "0be7483be49bbae28af654d4fff078aa41b3ebc5b4560ad8535d41a5c7ac5e8b",
    "aiperf.workers.worker:Worker._schedule_credit_drop_task": "cffa2e9d61dade2dca981ccd66196d50711b0e42cee53e43a079df2b74e5b4e7",
    # i3xCA-IR: the phase start's dispatch CompassAgenticReplay.execute_phase wraps as one trigger.
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy.execute_phase": "94804858fdfcc6dbf364ebe43871d182eeb5be5057ebd2ec25ffddf02c598ddc",
}

#: Call sites the router relies on being the only ones: every credit leaves
#: through one ``send_credit`` call; every return reaches aiperf through one
#: callback call, the other being for a turn that sends no request, which the
#: router refuses.
SCANS = {".send_credit(": 1, "._on_return_callback(": 2}


def _digest(root: Path, name: str) -> str | None:
    module, _, qualname = name.partition(":")
    path = root.joinpath(*module.split(".")).with_suffix(".py")
    if not path.is_file():  # a package
        path = path.with_suffix("") / "__init__.py"
    if not path.is_file():
        return None
    text = path.read_text()
    node = ast.parse(text)
    for part in qualname.split("."):
        node = next(
            (n for n in getattr(node, "body", ()) if getattr(n, "name", None) == part),
            None,
        )
        if node is None:
            return None
    return hashlib.sha256(ast.get_source_segment(text, node).encode()).hexdigest()


def _calls(root: Path, pattern: str) -> int:
    return sum(
        line.count(pattern)
        for path in (root / "aiperf").rglob("*.py")
        for line in path.read_text().splitlines()
        if "def " not in line
    )


def changed(root: Path | None = None) -> list[str]:
    """The pinned functions whose source differs in the aiperf under `root`, and
    the scanned call sites whose count does."""
    if root is None:
        spec = importlib.util.find_spec("aiperf")
        if spec is None:
            raise RuntimeError("compass_harness needs aiperf, and it is not installed")
        root = Path(spec.origin).parent.parent
    return [name for name, sha in PINNED.items() if _digest(root, name) != sha] + [
        f"{n} {pattern} call sites, not {want}"
        for pattern, want in SCANS.items()
        if (n := _calls(root, pattern)) != want
    ]


def check(root: Path | None = None) -> None:
    """Raise naming every pinned aiperf function or call-site count that changed."""
    if names := changed(root):
        raise RuntimeError(
            "compass_harness was built against other aiperf source; these "
            "functions changed: " + ", ".join(names)
        )
