# SPDX-License-Identifier: MIT
"""The `compass` console script: it parses a command's words and dispatches.

Each command in `COMMANDS` runs its module's `main` with the arguments after
its words; a module not yet built refuses as not built. Each command in
`REFUSED` refuses with its reason.
A refusal a command raises exits with its message rather than a traceback
(`refusing`).
"""

import importlib
import sys

from compass.cost.refusal import refusing

#: Each command, to its module and what it does.
COMMANDS = {
    "record": (
        "compass.engines.atom.drive.record",
        "a real ATOM run's step record [GPU]",
    ),
    "trace steps": (
        "compass.tools.drive.trace_steps",
        "the steps a simulated ATOM run schedules, published as a shape_population",
    ),
    "trace ops": (
        "compass.engines.atom.capture",
        "steps traced with no device, an op_graph per shape",
    ),
    "trace prewarm": (
        "compass.engines.atom.run.prewarm",
        "earlier runs' step shapes the store lacks, traced ahead of a run",
    ),
    "measure steps": (
        "compass.engines.atom.bench.measure",
        "batches replayed or planned, measured on the bench [GPU]",
    ),
    "measure ops": (
        "compass.engines.atom.bench.ops",
        "each op_graph leaf timed alone on one device, cold [GPU]",
    ),
    "measure memory": (
        "compass.engines.atom.drive.measure_memory",
        "an ATOM engine start's memory readings [GPU]",
    ),
    "measure device": (
        "compass.tools.drive.measure_device",
        "one node's probe record: its cards' attainable rates and floors [GPU]",
    ),
    "fit steps": ("compass.engines.atom.fit", "a step-level backend's fit"),
    "fit ops": (
        "compass.pricing.op.fit.ops",
        "a price_list from measure ops's measurements",
    ),
    "fit host": ("compass.pricing.step.fit.host", "the host laws, fitted on real runs"),
    "fit ingress": (
        "compass.pricing.step.fit.ingress",
        "an encoding ingress's hop, fitted on its stamps",
    ),
    "fit device": (
        "compass.cost.spec.fit_device",
        "a platform's readings, from probe records or another device's",
    ),
    "carry memory": (
        "compass.engines.atom.run.memory",
        "a measure memory entry's readings, written into a law file",
    ),
    "run": ("compass.engines.atom.drive.run", "a simulated ATOM serve"),
    "project": (
        "compass.tools.validate.project",
        "real runs' steps priced analytically on another device, published as a projection",
    ),
    "advice": (
        "compass.tools.advice.__main__",
        "a space file's candidates and their points, written into OUT",
    ),
}
#: Each command that refuses, to why and where its work is.
REFUSED = {
    "trace": "there is no bare trace: use compass trace steps or compass trace ops",
    "plan": (
        "deprecated: compass measure steps --grid plans the step grid's points, "
        "and compass run --coverage checks a run's coverage before it starts"
    ),
    "validate": (
        "deprecated: grading is python -m compass.tools.validate, the analytical "
        "bound check python -m compass.engines.atom.validate.bound, and a projection "
        "compass project"
    ),
    "measure collectives": "deprecated: collectives are priced by compass measure ops",
    "discover": "deprecated: renamed compass trace steps",
}
USAGE = "usage: compass <command> [<args>]; compass <command> --help for its own\n\n"
USAGE += "\n".join(f"  {c:16} {doc}" for c, (_, doc) in COMMANDS.items())


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] in (["-h"], ["--help"]):
        print(USAGE)
        return
    words = (" ".join(argv[:2]), " ".join(argv[:1]))
    name = next((w for w in words if w in COMMANDS or w in REFUSED), None)
    if name is None:
        raise SystemExit(f"compass: no command {words[0]!r}\n{USAGE}")
    if name in REFUSED:
        raise SystemExit(f"compass {name}: {REFUSED[name]}")
    module = COMMANDS[name][0]
    try:
        command = importlib.import_module(module)
    except ModuleNotFoundError as missing:
        if module != missing.name and not module.startswith(f"{missing.name}."):
            raise
        raise SystemExit(f"compass {name}: not built yet") from missing
    refusing(f"compass {name}", command.main, argv[len(name.split()) :])
