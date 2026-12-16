# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The pinned MLPerf Endpoints client, and the simulated time its modules read.

The plugin runs mlcommons/endpoints' own code (`COMMIT`) inside the
simulation: the agentic dataset, the conversation order, the conversation
manager, the agentic strategy, the session's phase, issue and stop rules, and
the metrics aggregator and report. It is installed from a wheel into a
directory of its own, `SITE` (``COMPASS_MLPERF_SITE``), with the packages it
pins that the image lacks or ships at another version
(``scripts/compass/cpu_gate_mlperf_deps.txt``): msgspec among them, 0.20.0
where the image ships 0.23.0, on which the client's event record type does
not build. So that directory leads ``sys.path`` in the client's process
alone (`site_path`); nothing in the image changes version.

`check` reads the installed client's source and refuses any module in
`PINNED` whose sha256 differs: the plugin was checked against these files.
To bump the pin: build the new commit's wheel (``pip wheel --no-deps
"inference-endpoint @ git+https://github.com/mlcommons/endpoints@<commit>"``),
install it into a site with the deps file, run ``python -m
compass.engines.atom.mlperf pin`` there for the new digests, read the diff of
every changed file against what `clock`, `traffic` and `records` assume, set
`COMMIT` and `PINNED`, and re-run the golden test
(``tests/compass/test_mlperf_endpoints.py``).

`install` rebinds ``time`` to `SimTime` in each module of `SIM_TIME`, the
modules that read the clock, once each has executed: an import hook for the
ones not imported yet, as compass_harness rebinds aiperf's. Two reads stay
real and are read by nothing: ``Query.created_at`` and ``EventRecord``'s
default ``timestamp_ns``, each a ``default_factory`` bound to the real
function as ``core.types`` and ``core.record`` execute. Every record the
plugin's publisher takes must carry the clock's stamp (`records.Records`),
so a record that took the default is refused.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path

from compass.core.carriers import EPOCH_NS

PACKAGE = "inference_endpoint"
COMMIT = "4b385eb53cac362e47d3fb14a78a566ebf181e7d"
REFERENCE = f"mlcommons/endpoints@{COMMIT}"
#: The wheel ``pip wheel --no-deps`` builds at `COMMIT`, and its sha256.
WHEEL = "inference_endpoint-0.1.0-py3-none-any.whl"
WHEEL_SHA256 = "3cfc1c5c290923873e95fce9854609ae345bdc49f12bb45882a567db23583ccf"
#: The directory holding the pinned client and the deps file's packages.
SITE_ENV = "COMPASS_MLPERF_SITE"
SITE = "/opt/mlperf-endpoints"
#: The sha256 of each module of the client whose code the plugin runs, or
#: whose interface it supplies, relative to the package.
PINNED = {
    "load_generator/session.py": (
        "f43307f828602b5bbde4a2195259774972c437362e9ec9bcc436c6c1d3f07aa8"
    ),
    "load_generator/agentic_inference_strategy.py": (
        "ce80cbb41c5bd848e1a45e5e361d8cb067ae96dc527ed202f8ee11cf2a187a79"
    ),
    "load_generator/conversation_manager.py": (
        "6bd242f2d607ce9d54142409a1ae40acf29f9ff1a81591dce1accaee51ebe4ff"
    ),
    "load_generator/sample_order.py": (
        "52f60c32c90d7d336968e75338728d5bccff02a3e472de3db68f3a2388f2949b"
    ),
    "dataset_manager/agentic_inference_dataset.py": (
        "1eeabceef91e74698293ed5fca8681dfbb07d60dec796fbb0db5cdb758cc3992"
    ),
    "dataset_manager/dataset.py": (
        "6b01e5334343841d3b36b7165d7841de07321df7201fc150bf94e782e867fb3f"
    ),
    "config/runtime_settings.py": (
        "d7c71964cc98f21e3a68c90b8e519132ee9d9431aa10f2114988245b570337b7"
    ),
    "core/types.py": (
        "f6394d374ddf102ca02d11fc8789f826f8897a0c3d69ce1782bff2f056105dee"
    ),
    "core/record.py": (
        "1a6950d2dc5e0f5b40a7851349542bd3881f06d75bbff3265779f8c4f643e6b4"
    ),
    "async_utils/services/metrics_aggregator/aggregator.py": (
        "7dfe4f1c12cf418538af74285b2f5a16609279f95ad70358d1699cfe1b05da56"
    ),
    "async_utils/services/metrics_aggregator/metrics_table.py": (
        "15b458fb70a15ef3c6a35226b646301f347574fca04927f8a8405a24b1e5acbf"
    ),
    "async_utils/services/metrics_aggregator/registry.py": (
        "b03e93340ea5d61a3beb0a428a7d9aa3b810f37130d004a2839adaf5093d17a2"
    ),
    "async_utils/services/metrics_aggregator/snapshot.py": (
        "28963c2623da29e04b3f6a014b2b7418e725841c3c608a28d7537188d553de6a"
    ),
    "async_utils/services/metrics_aggregator/token_metrics.py": (
        "aec8d00e6875fa3a5bffe3567831c833a14dc9426f428d6b173f7a550c2f5fdd"
    ),
    "async_utils/services/metrics_aggregator/tokenization.py": (
        "de2bdbc5ed34ed08310de49b98ac067a9a20347ee08c6e453a871309339ac006"
    ),
    "async_utils/services/metrics_aggregator/publisher.py": (
        "7d304bbacd74b14818cec1e62b4f5ed6ff95eedf23c929e0ccd55dffe55db6fa"
    ),
    "async_utils/transport/zmq/pubsub.py": (
        "7d93e6de1d384a20cfe077192be498bc6facda285f718cbdceffbc206c4d0f25"
    ),
    "async_utils/transport/protocol.py": (
        "08a53f8ba4ade938ae4f32ed39b80f31068ab39d3c73f0c2f2627fbaacd8716f"
    ),
    "async_utils/services/event_logger/file_writer.py": (
        "7e68c6ab1a822d56c8e862d8d2a7527dadc17e49542f91dd1bae64b030175997"
    ),
    "metrics/report.py": (
        "ea0fff9dd1e6b5832e6b4cacb8645183f8867bc72581b9f18c1389333dad28e8"
    ),
    "commands/benchmark/full_run_osl.py": (
        "3b30b071dfb23a4fdcef0da8c86f564ff71c8679badae28a64221954a0f99ee6"
    ),
}
#: The modules that read ``time``, each rebound to `SimTime`: the session
#: (12 reads: each record's stamp, the phase start, the issue cap), the
#: agentic strategy (2: its synthetic failures' records), the core types
#: (``QueryResult.completed_at``) and the metrics registry (a snapshot's stamp).
SIM_TIME = (
    "inference_endpoint.load_generator.session",
    "inference_endpoint.load_generator.agentic_inference_strategy",
    "inference_endpoint.core.types",
    "inference_endpoint.async_utils.services.metrics_aggregator.registry",
)
#: ``full_run_osl.py``, loaded from its file: its package's ``__init__``
#: imports the CLI's run, and with it the HTTP client, which the plugin
#: replaces; the file itself imports none of it.
FULL_RUN_OSL = "commands/benchmark/full_run_osl.py"


def site() -> str:
    return os.environ.get(SITE_ENV) or SITE


def site_path() -> None:
    """Put `site` on ``sys.path`` ahead of the image's packages. Refuses a
    site holding no client, and a process that imported a package the site
    holds from elsewhere first (msgspec, which the Compass carriers import):
    such a process takes the site from ``PYTHONPATH``, as client.sh gives it."""
    path = Path(site())
    if not (path / PACKAGE).is_dir():
        raise RuntimeError(
            f"no MLPerf Endpoints client in {path} ({SITE_ENV}): install {WHEEL} "
            "and scripts/compass/cpu_gate_mlperf_deps.txt there, see "
            "scripts/compass/README.md"
        )
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    for entry in path.iterdir():
        name = entry.name.removesuffix(".py")
        module = sys.modules.get(name)
        if (
            module is not None
            and "." not in name
            and getattr(module, "__file__", None)
            and not Path(module.__file__).resolve().is_relative_to(path.resolve())
        ):
            raise RuntimeError(
                f"{name} came from {module.__file__}, not {path}: put {path} "
                "first on PYTHONPATH"
            )


def root() -> Path:
    spec = importlib.util.find_spec(PACKAGE)
    if spec is None or spec.origin is None:
        raise RuntimeError(f"the MLPerf Endpoints client ({PACKAGE}) is not installed")
    return Path(spec.origin).parent


def digests(base: Path | None = None) -> dict[str, str | None]:
    base = root() if base is None else base
    return {
        name: (
            hashlib.sha256((base / name).read_bytes()).hexdigest()
            if (base / name).is_file()
            else None
        )
        for name in PINNED
    }


def check(base: Path | None = None) -> None:
    """Raise naming every pinned module whose source differs from `PINNED`."""
    found = digests(base)
    if changed := [name for name, sha in PINNED.items() if found[name] != sha]:
        raise RuntimeError(
            f"the installed {PACKAGE} is not {REFERENCE}; these modules differ: "
            + ", ".join(changed)
        )


def sim_ns(seconds: float) -> int:
    """Simulated seconds as the client's ns stamps, on the Compass clock's axis."""
    return round(seconds * 1e9) + EPOCH_NS


class SimTime:
    """``time`` for the modules `SIM_TIME` names: the one call they make.

    `clock` is the plugin's `clock.ClockLoop`, bound before the session
    starts; its `reading` is the clock, or a stream event's arrival while the
    session takes that event."""

    clock = None

    @classmethod
    def monotonic_ns(cls) -> int:
        if cls.clock is None:
            raise RuntimeError(
                "the MLPerf client read the time before the plugin bound its clock"
            )
        return sim_ns(cls.clock.reading())


class _RebindHook:
    """A meta-path finder that wraps each pending module's loader, so ``time``
    is rebound once the module has executed; it removes itself once none is
    pending."""

    def __init__(self, pending: set[str]) -> None:
        self.pending = pending

    def find_spec(self, name, path=None, target=None):
        if name not in self.pending:
            return None
        self.pending.discard(name)
        if not self.pending:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        execute = spec.loader.exec_module

        def exec_module(module):
            execute(module)
            module.time = SimTime

        spec.loader.exec_module = exec_module
        return spec


def install() -> None:
    """Check the client against the pin and rebind ``time`` in `SIM_TIME`'s
    modules; one already imported is rebound now."""
    check()
    pending = set()
    for name in SIM_TIME:
        if name in sys.modules:
            sys.modules[name].time = SimTime
        else:
            pending.add(name)
    if pending and not any(isinstance(f, _RebindHook) for f in sys.meta_path):
        sys.meta_path.insert(0, _RebindHook(pending))
    for name in SIM_TIME:
        if importlib.import_module(name).time is not SimTime:
            raise RuntimeError(f"{name} reads the real time")


def full_run_osl():
    """Upstream's ``full_run_osl`` module, loaded from its file (`FULL_RUN_OSL`)."""
    name = f"{PACKAGE}.commands.benchmark.full_run_osl"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, root() / FULL_RUN_OSL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]
