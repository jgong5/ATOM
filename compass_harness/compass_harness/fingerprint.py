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
    "aiperf.common.loop_scheduler:LoopScheduler.__init__": "b14a1de8978777687ae825113e71cc1d29216c695ac793c8923f59635ae993a6",
    "aiperf.common.loop_scheduler:LoopScheduler._safe_callback": "e9020b50d48e297a6204765930424fe7be8b3e9d386e28c44d0f6ab201022684",
    "aiperf.common.loop_scheduler:LoopScheduler._track_handle_and_return_id": "87701ddc1c6f57bed48b3c1892dbfc3916763ac00ad6f4bdd9f88432b770f10d",
    "aiperf.common.loop_scheduler:LoopScheduler.execute_async": "b8c686189b3ef7773ec9f04f8c368265f34ed2396f6f5b571071057a3b8626da",
    "aiperf.common.loop_scheduler:LoopScheduler.schedule_later": "be79c87f7893ebd4d89e2c80975992c1ad773492885b1ef3683a1cc616e08afa",
    "aiperf.common.loop_scheduler:LoopScheduler.schedule_at": "0f1b5a3dc48dd4b390fe0962b96ebef3c75f615f04a1dd10184c6eba7fbb09b5",
    "aiperf.common.loop_scheduler:LoopScheduler.schedule_at_perf_sec": "a5c2654fb4d79eaaa9440a2687cd048834fd8eb3c5a039966d052c2a8bfc656a",
    "aiperf.common.loop_scheduler:LoopScheduler.schedule_at_perf_ns": "c09aa30daf6fcbca9b1349f133beedeedc4f331d4496e873481bf96a6bfcc260",
    "aiperf.common.loop_scheduler:LoopScheduler.cancel_handle_id": "922247e9c9b64881c96ccd65ef6d7f564be7771c117ab3eb13c4ab7903f57702",
    "aiperf.common.loop_scheduler:LoopScheduler.cancel_all_pending": "9a3c64a1548d0c8ffc0a518d4cd84672065ce1ac12be447d1a6776197b4e314d",
    "aiperf.common.loop_scheduler:LoopScheduler.cap_pending_delay": "aa479467f2be8ac91fd1e8915f4b3d85b6ca72f96a50fff9276dfd22a633adf5",
    "aiperf.common.loop_scheduler:LoopScheduler.cap_pending_delay_for_group": "05f62588664e2aa36ab99fbc4986c64421e5d4933042bfe7a692152f0cba26a7",
    # CompassTransport: headers, the send, the per-event callback on the SSE
    # read path, the comment packet, and the record fields read after the send.
    "aiperf.transports.base_transports:BaseTransport.build_headers": "1125033199929680f3cc4d9520cdbb571e808aa90476559b93f7c00b6c4dc5f4",
    "aiperf.transports.aiohttp_transport:AioHttpTransport.send_request": "87def9e8157b8e1f11c5461320153c30d4f5afc9e807559cd6f0322f56ddded7",
    "aiperf.transports.aiohttp_client:AioHttpClient.post_request": "fd2102cb373cd08df7712ab366ba2ef6d5e2902241edcda26f69d500d416f435",
    "aiperf.transports.aiohttp_client:AioHttpClient._request": "0435fa598b8182cb0c52d2e9fd35ede3d45af6e469361572d91bc06212abe9a5",
    "aiperf.common.models.record_models:SSEMessage.parse": "eb6bb061a28675669699fa2f34c7a2e5a0b1b968c27d9ef0df109ada64ab3f9b",
    "aiperf.workers.inference_client:InferenceClient._finalize_request_record": "fbe74fd8a5d4754cbe295bb17f187e961da1c958dc746c2e75f8c383823c324b",
    # CompassCreditRouter: the stamp on the one send, the hold on the one return
    # path, the worker wait, the finish, and the manager that builds the router.
    "aiperf.credit.sticky_router:StickyCreditRouter.__init__": "fba91c833a57f0eaabb3b8ba458bb1de7dda142db147c121cd33660b983cbdd8",
    "aiperf.credit.sticky_router:StickyCreditRouter.send_credit": "458eeb8e5eea035abc9fc15f4af3ace27a792e76bec6a93a697c0be589ef60f6",
    "aiperf.credit.sticky_router:StickyCreditRouter.set_return_callback": "4debf458e16ad7f804e0700572ace0c210c2bb3a586906545a72643445c401de",
    "aiperf.credit.sticky_router:StickyCreditRouter._handle_router_message": "0fbe77fb29177ae21af763546c60f08383d02adc2a4c95056f7d4780866497f3",
    "aiperf.credit.sticky_router:StickyCreditRouter.wait_for_workers": "c4caa24397e021c49299899cef718e6038f2dc838c1217d68198a8cb2d0665ed",
    "aiperf.credit.sticky_router:StickyCreditRouter.mark_credits_complete": "65c1844f45499a4d94207e446f5fc58919c9ff8341295d9f0fe46134f913b119",
    # The connection pool (traffic_lp.ConnPool): the keepalive and force-close
    # settings each worker's connector takes.
    "aiperf.common.environment:_HTTPSettings": "d3ee293ebbc01a9567039f947145f352f81589e1c498038af9357ca5d341492e",
    "aiperf.credit.issuer:CreditIssuer._issue_credit_internal": "11e0184be4fc3af1ef5b4e5d71035f97623c05f0c8d1e9047e67967efdd13964",
    "aiperf.timing.phase_orchestrator:PhaseOrchestrator._start_orchestrator": "2f84c93d885c6e68b77d0de540043dc84e62ff996e5b587f39c8722b350b8b30",
    "aiperf.timing.manager:TimingManager.__init__": "fb1667460f69c2f48a8c04a0610cd64c59cf3ff48aba734f183f8c0d5885548a",
    # A failed traffic LP: the controller keeps the router's service error as an
    # exit error, and the records manager finishes on its cancel.
    "aiperf.controller.system_controller:SystemController._process_service_error_message": "a335d7bf50eceae7491304e6446a1005ea705f5e9bd5c5e987f9a9d463dbc2f8",
    "aiperf.records.records_manager:RecordsManager._on_profile_cancel_command": "35a893e20a65736d7eba322512eac6fb0ed6c547d5cf261714d18e11c99b7ff7",
    # CompassSystemController: the registrations it reads, the configure and start
    # steps it extends, what the start step raises on, the shutdown barrier it
    # joins, and the bus that routes TrafficDone.
    "aiperf.controller.system_controller:SystemController._handle_register_service_command": "0edc5a6a8e649410ba574ac704a717c1207c23eefb39431f78aea362006e82f3",
    "aiperf.controller.system_controller:SystemController._start_services": "6e84837b1501ac352b247ef461108ed4b58ab248ab1b730e0d1a028271c8e5e3",
    "aiperf.controller.system_controller:SystemController._profile_configure_all_services": "9e78f32092ccae6cfcfbef42ed982ee467606e06f58c906fc0554624b231d0e0",
    "aiperf.controller.system_controller:SystemController._start_profiling_all_services": "b263ff71a47e2fda37ea210f1811e7d42ac6cc054e2ee8e5324ca92716b8db6e",
    "aiperf.controller.system_controller:SystemController._parse_responses_for_errors": "9568a175e3b46c9fb657361e7f017cbb3292a00c95f4a7d9480cba58658d5b01",
    "aiperf.controller.system_controller:SystemController._check_and_trigger_shutdown": "7bc0ea5878358a526714c99e3df5268ef28034e403ef540278073545b96e31a9",
    "aiperf.controller.result_join_coordinator:ResultJoinCoordinator": "f180e123c7a6fc4f04effc0ffc9c4170152decfdc8185493c5cc5544c54954a1",
    "aiperf.zmq.pub_client:ZMQPubClient._determine_topic": "6e4985da168ac2055429f2b650d36409a2af5e7cf8ca02cc8c2ebd0d9bd05b94",
    "aiperf.zmq.sub_client:ZMQSubClient._handle_message": "4208e80ca2f197d079e9bc301014d04f83be3d0842f060e0b45d12d0306f4f5f",
    # The time source: what reads the rebound ``time`` and ``uuid4``, the idle
    # watchdog the strategy moves onto the clock, the deadline wait
    # ClockPhaseRunner overrides, and the orchestrator that builds the runner.
    "aiperf.timing.phase.lifecycle:PhaseLifecycle.start": "019b5bfaa18a7e0cb59bd53867dbc6169c2601d0e052f4d59b56d819d7d2b254",
    "aiperf.timing.phase.lifecycle:PhaseLifecycle.mark_sending_complete": "b231e566784164c635580f796f650f800c0307430247a29e2a2640f60ae383a3",
    "aiperf.timing.phase.lifecycle:PhaseLifecycle.mark_complete": "4a3f74cbfddc4290b67c2bc05f3fd8844cb0655bee9dd228c5d02dc89f0e2b31",
    "aiperf.timing.phase.lifecycle:PhaseLifecycle.time_left_in_seconds": "7dfd8c609c21c196a12bbe322e86e0bf495a4f1f409262fd764c363e2fa54337",
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy.enforce_system_idle_cap": "410f76de8a195bb73cc6b1f920c27a48f8fb42f9c38e6ad7f6c45e20772ff22b",
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy._arm_system_idle_watchdog": "a63e64ba62d956ae784fa2aefb480f25dffec6d6cae10599b1157399d8e3f785",
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy._run_system_idle_watchdog": "be75be66b6069177145e672f4ffa7aa26252b95895bfd2c99faf8e49a11b7939",
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy._cancel_system_idle_watchdog": "272b852cce3db18c82e8a85d01588bb280ad9633fa0e88b68f180fc9fef53160",
    "aiperf.timing.phase.runner:PhaseRunner._wait_for_event_with_timeout": "02074d907a91cc440a678e5e8648f17d9a89c8cdad83f80e683204de8867c55b",
    "aiperf.timing.phase.runner:PhaseRunner._wait_for_returning_complete": "4e130c806fdb0a7ef884284602eecd2aba15ffef4ad8cc0cb479b73db04b4a12",
    # The phase's lifetime, whose end withdraws its grace deadline from the
    # traffic LP (ClockPhaseRunner.run).
    "aiperf.timing.phase.runner:PhaseRunner.run": "2eb36b02f5dca71bcb06d4a12f74f3577a386f4108c5b68992d0c6bbaefba861",
    # The accelerated warmup's drain ClockPhaseRunner moves onto the clock, and
    # the handoff that waits on it.
    "aiperf.timing.phase.runner:PhaseRunner._wait_for_accelerated_warmup_wire_drain": "89b02fa3f70bf569ed244bf8585c148f4574eb8f978f8b34cfcfd422ba92098a",
    "aiperf.timing.phase.runner:PhaseRunner._wait_for_accelerated_warmup_handoff": "c15f372abf4b000bed18051148c7dc5e23741fde65ebf376511ce63150e541cd",
    # The per-trace idle cap ClockReplayBarrierCoordinator moves onto the clock:
    # the arming it overrides, the cap its timer runs, and every cancel of that
    # timer.
    "aiperf.timing.replay_dependencies:ReplayBarrierCoordinator._arm_root_idle_watchdog": "2974a3589c40ec330014e15780b5993d7fbde899d62f1228f270a647ffbe8399",
    "aiperf.timing.replay_dependencies:ReplayBarrierCoordinator._enforce_root_idle_cap": "b269ac2d805f8b5349999bc7484b21840bafe782f294b6229082c6c3b71af862",
    "aiperf.timing.replay_dependencies:ReplayBarrierCoordinator.observe_issued": "91b831cb2bbf44ba560ad5e1c3501aa753fb8c88117e5d5d27419bcd85924d84",
    "aiperf.timing.replay_dependencies:ReplayBarrierCoordinator.close_root": "d49f0c9c27140f381a6dfd3f1a4835e445b913fcf7caa11646ce150132be4b30",
    "aiperf.timing.replay_dependencies:ReplayBarrierCoordinator.cancel_pending": "c8cebac957f4a7ef679c8509f8b16144f9aea7c9c717ff113f0f025d452e1921",
    "aiperf.timing.phase_orchestrator:PhaseOrchestrator._execute_phases": "7181bf33a2d4e6c440c2291390feb96a8c31f76bab258e9a3df633006f125abd",
    "aiperf.cli_runner:_make_benchmark_run": "f804f11878e985466855f13604390f7b68143da9f8fccb9f22255d67b884f1cc",
    # Each session id these mint, with the locals session_ids.SITES names.
    "aiperf.timing.conversation_source:ConversationSource.next": "6beaae8bfb078f049e60a0bb7e56d4e608208184ce56dafb2bc0896997af9bc9",
    "aiperf.timing.conversation_source:ConversationSource.start_branch_child": "299dd080548ac89b26cfadfa47805ef8d82ea3ab618367feba2a491fb41ea208",
    "aiperf.timing.conversation_source:ConversationSource.start_pre_session_child": "877527bafd4fdb2c3d1f03f3ea39bd516083225c3da0b32edd53010c8ba5e4d5",
    "aiperf.timing.trajectory_source:Trajectory": "3f6a4447a770d6f8410fff7d9bec5204bca90b61f7855460450dc5495340531a",
    "aiperf.timing.trajectory_source:TrajectorySource._snapshot_for": "01c859011e34d7d002c27c8b985f7d247168916b2da2e74bde8f82b514371ed0",
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy._build_handoff_trajectories": "75dc4d46289b7a5667333b3f762705aaeaf88a55aa2b66dfa74545f0e8a73208",
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy._build_session_for_trace": "2f67d9a0e6786baf71409b4423f17d1848884e39450cbd8d32c3ee427a89a871",
    # Every service starts by fork: a real run's, to take that binding
    # (session_ids.bind_by_fork); a simulated run's, to pass aiperf's
    # parent-death check (start_by_fork): the one start-method setting aiperf
    # makes, its one caller, and the service start.
    "aiperf.cli_runner._process_setup:_configure_multiprocessing_start_method": "09f9ae3d4d97fec66f7c3559af51b638d51a8330cb9c6f2f2da9e18b9a3c5ceb",
    "aiperf.cli_runner._single_run:_run_single_benchmark": "b4d42fbb0ee7e23bef8b221451e7a29194cfbc8b22bf21619eff4f9a6936a651",
    "aiperf.controller.multiprocess_service_manager:MultiProcessServiceManager.run_service": "555fbe13a7a51fd7797df905382a8f678752dbb4971bed8092c682d6a1c667ce",
    # The start model (COMPASS_HARNESS_AIPERF_START, aiperf_start) and the
    # connection pool: the sticky entries the router's overrides mirror and
    # the load their StickyMirror copies, each send's included; the start
    # model's memory-map index, and the worker's session path it prices.
    "aiperf.credit.sticky_router:StickyCreditRouter._track_credit_sent": "d6949f97f03c9e173c9c88615ac675775f5ac810886ef77c62c2f926c0a2f137",
    "aiperf.credit.sticky_router:StickyCreditRouter.register_child_routing": "23a2d9664868496a46d6c756dfd87bc18b99b1fc734d4c307c1182e4de5ad339",
    "aiperf.credit.sticky_router:StickyCreditRouter.release_child_routing": "45ba53df50128b67f42a562c3e9b55ffc52a225a49055e1176f5062227a8aaca",
    "aiperf.credit.sticky_router:StickyCreditRouter.evict_unclaimed_sticky": "5b942b68fa228b3dd79d011a57d0c2652a70437880a7274575d96e91dcbf84db",
    "aiperf.credit.sticky_router:StickyCreditRouter._register_worker": "4e3c3c442cb907a34c8e6ca4dd4ab9071a864e56cda67815cae399e90cf1c2c4",
    "aiperf.dataset.dataset_manager:DatasetManager._run_mmap_paths": "ac4d3b5a8926ad45851193b02073dfee7a24c1aafc16e3a3048c401fea7cdb4e",
    "aiperf.workers.worker:Worker._process_credit_with_session": "0ce2167946cfbafbb015690a6a443ef273bc7c8679d79404e7cea133970afed7",
    "aiperf.workers.worker:Worker._handle_terminal_disposition": "4a208ec5ac8d9729833b7d68b562ea1230191d9f3da1933a3b1c563b06ddf754",
    # i3xCA-IR: the phase start's dispatch CompassAgenticReplay.execute_phase wraps as one trigger.
    "aiperf.timing.strategies.agentic_replay:AgenticReplayStrategy.execute_phase": "94804858fdfcc6dbf364ebe43871d182eeb5be5057ebd2ec25ffddf02c598ddc",
    # CompassProxyManager: the three proxies and the stop that closes their
    # sockets, each proxy's control socket, thread and close, and the hook order
    # that runs a subclass's stop hook before its base's.
    "aiperf.controller.proxy_manager:ProxyManager._initialize_proxies": "e7b503fb1ae861f72f58a0ced6c1e7339bd2528e6cf0502114aefa79b1b61fee",
    "aiperf.controller.proxy_manager:ProxyManager._stop_proxies": "e893abd2913b08798a0bb418ba32a30ec6cda78b638be0f114c68d73603e4501",
    "aiperf.zmq.zmq_proxy_base:BaseZMQProxy.__init__": "01ccf05c14342f21353b2f02da60c8f78abc9ba0fe1dae693b7088342dd8bba6",
    "aiperf.zmq.zmq_proxy_base:BaseZMQProxy._start_proxy": "67c1161633ba83fbc25b8d4009bbb2296c5b16990aa241a963ad7321c0349ea2",
    "aiperf.zmq.zmq_proxy_base:BaseZMQProxy._stop_proxy": "3de5b320fdd397d6dfb1163f67d1aeb3935e5f429d01ed49174af0bfd11e74f6",
    "aiperf.common.mixins.aiperf_lifecycle_mixin:AIPerfLifecycleMixin.stop": "745d26df12e04dcc59ee66576ed9b6db994d06dd155303d68a0d3307c6e2bcb5",
    "aiperf.common.mixins.hooks_mixin:HooksMixin.__init__": "3cb16c4e358f3b7e33815fb481c663099f7d15a89f23da6e2bc99e8e8f9d0937",
    "aiperf.common.mixins.hooks_mixin:HooksMixin.get_hooks": "e1c98020d69ce5d1fe615178af198d187b11bca524b8a89cda72bebf3f8d9d87",
    "aiperf.config.comm.ipc:ZMQIPCProxyConfig.control_address": "cdab42693a4b2bb7148ec3e7d3ff99077c9f5d5b7851b7a0ddbccc4734b963eb",
}

#: Call sites the router relies on being the only ones: every credit leaves
#: through one ``send_credit`` call, every return reaches aiperf through one
#: callback call.
SCANS = {".send_credit(": 1, "._on_return_callback(": 1}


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
