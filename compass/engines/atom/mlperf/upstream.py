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

`check` refuses a client that is not the pinned wheel's, whatever module of
it a run reaches: every file the installed ``RECORD`` lists in the package
must hold the sha256 it lists, every other file of the package must be under
``__pycache__``, and those rows, which pip copies from the wheel's own
``RECORD``, must digest to `RECORD_SHA256`. To bump the pin: build the new
commit's wheel (``pip wheel --no-deps
"inference-endpoint @ git+https://github.com/mlcommons/endpoints@<commit>"``),
install it into a site with the deps file, run ``python -m
compass.engines.atom.mlperf pin`` there for the new digest, read the diff of
every file of the package between the two commits (``git diff <old> <new> --
src/inference_endpoint``) against what `clock`, `traffic` and `records`
assume, set `COMMIT`, `DIST_INFO` and `RECORD_SHA256`, and re-run the golden
tests (``tests/compass/test_mlperf_endpoints.py``).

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

import base64
import csv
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
#: The wheel ``pip wheel --no-deps`` builds at `COMMIT`, and the
#: ``.dist-info`` it installs beside the package, whose ``RECORD`` lists each
#: file of the wheel with its sha256.
WHEEL = "inference_endpoint-0.1.0-py3-none-any.whl"
DIST_INFO = "inference_endpoint-0.1.0.dist-info"
#: The pin: the sha256 of that ``RECORD``'s rows for the package (`rows`).
RECORD_SHA256 = "6f6525f9119da0545af59b66f5b7d83e0687ff66c87582ecd3e1999eaba9038d"
#: The directory holding the pinned client and the deps file's packages.
SITE_ENV = "COMPASS_MLPERF_SITE"
SITE = "/opt/mlperf-endpoints"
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


def rows(base: Path) -> list[list[str]]:
    """The rows of the ``RECORD`` beside the package `base` that list a file
    of it, sorted: the wheel's own, without the ``__pycache__`` rows pip adds
    as it compiles."""
    with open(base.parent / DIST_INFO / "RECORD", newline="") as f:
        return sorted(
            row
            for row in csv.reader(f)
            if row
            and row[0].startswith(f"{PACKAGE}/")
            and "__pycache__" not in row[0].split("/")
        )


def _sha256(data: bytes) -> tuple[str, str]:
    """`data`'s sha256 as a ``RECORD`` row may state it: urlsafe base64, as
    the wheel format has it, or hex, as uv_build 0.7.6 writes it."""
    sha = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(sha).rstrip(b"=").decode()
    return f"sha256={b64}", f"sha256={sha.hex()}"


def record_sha256(base: Path | None = None) -> str:
    """The sha256 of the installed client's `rows`, once every file they list
    holds its row's sha256 and every other file of the package is under
    ``__pycache__``; raises naming each file that does not."""
    base = root() if base is None else base
    listed = rows(base)
    changed = [
        name
        for name, digest, _ in listed
        if not (base.parent / name).is_file()
        or digest not in _sha256((base.parent / name).read_bytes())
    ]
    names = {name for name, _, _ in listed}
    unlisted = sorted(
        name
        for path in base.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.relative_to(base).parts
        and (name := path.relative_to(base.parent).as_posix()) not in names
    )
    if changed or unlisted:
        raise RuntimeError(
            f"the installed {PACKAGE} is not {REFERENCE}'s wheel; "
            + "; ".join(
                f"{what}: {', '.join(found)}"
                for what, found in (
                    (f"these files differ from its {DIST_INFO}/RECORD", changed),
                    ("its RECORD does not list these files", unlisted),
                )
                if found
            )
        )
    return hashlib.sha256(
        "".join(",".join(row) + "\n" for row in listed).encode()
    ).hexdigest()


def check(base: Path | None = None) -> None:
    """Raise unless the installed client is the pinned wheel's: every file of
    the package as its ``RECORD`` lists it, and those rows `RECORD_SHA256`."""
    if (found := record_sha256(base)) != RECORD_SHA256:
        raise RuntimeError(
            f"the installed {PACKAGE} is not {REFERENCE}'s wheel: its "
            f"{DIST_INFO}/RECORD lists other files (sha256 {found}, pinned "
            f"{RECORD_SHA256})"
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
