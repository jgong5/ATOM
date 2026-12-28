# SPDX-License-Identifier: MIT
"""The backend seam itself: two methods, and what it is not allowed to reach.

`price` takes a projection of the batch -- numbers the caller prepared --
rather than the scheduled batch object, and the value of that choice is only
real if the package stays free of engine imports. So it is asserted by reading
the sources rather than trusted: a package that imports the engine is testable
only where the engine imports, which on this project means a machine with a
driver or a process with a declared arch (`drive.on_arch.declare`), which is
where a cheap test stops being run.

The scan reads every module the package held before it moved into the
layered `compass/` package, each at its new place, except those now under
`compass.engines`, which are engine code; `compass.cost.fallback`, where the
step fallback moved to from one of them; the step feature providers' interface and the launch features
read off a view alone; and the registry, the `Deployment` its
builders read, the device time factor's wrapper it composes, and the step
grid and stage-part loaders those builders import.
It reads nothing else, which is the limit
worth stating: the property is a property of a *package*, not something a type
inherits by being passed across the seam. Whoever defines the projection type
somewhere else owns the same assertion over the package that defines it.

Reading under a root that does not resolve yields nothing, and a parametrisation of
nothing is a pass. So the non-empty case is asserted on its own: without it a
renamed or moved package collects zero cases and this file reports green, which
is the one outcome a test whose job is to pin something must not have.
"""

import ast
import inspect
import pathlib

import pytest

from compass.pricing import (
    BatchView,
    CostBackend,
    CostTerm,
    Granularity,
    Method,
    Provenance,
    RequestShape,
    StepCost,
)

PACKAGE = pathlib.Path(__file__).resolve().parents[2]
#: The backend package's modules.
BACKENDS = [
    "compass.cost.base",
    "compass.cost.cost",
    "compass.cost.deployment",
    "compass.cost.device_time_factor",
    "compass.cost.fallback",
    "compass.cost.features",
    "compass.cost.flydsl_signature",
    "compass.cost.geometry",
    "compass.cost.hull",
    "compass.cost.json_file",
    "compass.cost.provenance",
    "compass.cost.records",
    "compass.cost.registry",
    "compass.cost.resolver",
    "compass.cost.shape",
    "compass.cost.work",
    "compass.pricing",
    "compass.pricing.op.op_graph",
    "compass.pricing.op.op_work",
    "compass.pricing.roofline.step_roofline",
    "compass.pricing.step.accuracy",
    "compass.pricing.step.attention_walk",
    "compass.pricing.step.copy_contention",
    "compass.pricing.step.launch",
    "compass.pricing.step.stage_parts",
    "compass.pricing.step.step_grid",
    "compass.pricing.step.step_grid_fit",
    "compass.pricing.step.step_grid_load",
    "compass.pricing.step.step_grid_plan",
    "compass.pricing.step.step_grid_residual",
    "compass.pricing.step.step_labels",
    "compass.pricing.step.step_linear",
    "compass.pricing.step.step_linear_fit",
    "compass.pricing.step.step_linear_plan",
    "compass.pricing.step.step_stub",
]
#: Imported by those modules and not read here: the artifact store and the
#: node's GPUs and processes, under `compass.cost`, which the compass-layers and
#: compass-no-atom contracts keep off the engine with no ignore line.
UNREAD = ("compass.cost.artifacts", "compass.cost.node")


class TwoTermBackend(CostBackend):
    """The smallest thing that satisfies the interface, used to exercise it."""

    @property
    def granularity(self):
        return Granularity.STEP

    def price(self, batch_view):
        declared = Provenance(
            Method.DECLARED, "stated coefficients", note="stated in this test; none"
        )
        return StepCost(
            [
                CostTerm("launch", 0.001, declared),
                CostTerm("tokens", 2e-6 * batch_view["tokens"], declared),
            ]
        )

    def describe(self):
        return "two-term stub, declared coefficients"


def test_a_backend_prices_a_step_or_its_ops():
    assert [g.value for g in Granularity] == ["step", "op"]


def test_a_backend_must_supply_all_three_members():
    class Partial(CostBackend):
        def price(self, batch_view):
            return None

    with pytest.raises(TypeError):
        Partial()


def test_a_backend_returns_a_total_with_its_parts():
    step = TwoTermBackend().price({"tokens": 512})
    assert [name for name, _, _ in step.rows()] == ["launch", "tokens"]
    assert step.seconds == pytest.approx(0.001 + 512 * 2e-6)
    assert not step.fell_back


def test_a_backend_says_what_it_is_answering_from():
    backend = TwoTermBackend()
    assert backend.describe()
    assert backend.granularity is Granularity.STEP


def _imported_modules(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name
        elif isinstance(node, ast.ImportFrom):
            yield node, "." * node.level + (node.module or "")


def _backend_modules():
    paths = (PACKAGE.joinpath(*name.split(".")) for name in BACKENDS)
    files = (p / "__init__.py" if p.is_dir() else p.with_suffix(".py") for p in paths)
    return sorted(f for f in files if f.is_file())


def _a_backend(module, node):
    """Whether the import of `module` at `node` reads only backend modules."""
    if module in UNREAD:
        return True
    if module in BACKENDS or isinstance(node, ast.Import):
        return module in BACKENDS
    return all(f"{module}.{alias.name}" in (*BACKENDS, *UNREAD) for alias in node.names)


def test_the_package_was_found():
    assert _backend_modules(), f"no modules under {PACKAGE}"


def test_the_guard_finds_nothing_when_the_root_moves(monkeypatch, tmp_path):
    """The control for the guard above, which otherwise only proves it is alive.

    A guard that has never been seen failing is a liveness check: it passes
    today because the package is where it always was. Pointed at a root that
    does not resolve it must come back empty -- and the sibling module one level
    out is there so a derivation that widened past its own root would be caught
    here instead of quietly keeping the parametrisation non-empty.
    """
    (tmp_path / "sibling.py").write_text("")
    monkeypatch.setitem(globals(), "PACKAGE", tmp_path / "moved")
    assert not _backend_modules()


@pytest.mark.parametrize(
    "path",
    _backend_modules(),
    ids=lambda p: str(p.relative_to(PACKAGE)),
)
def test_the_package_imports_nothing_from_the_engine(path):
    """Only its own modules, so it runs anywhere Python does."""
    for node, module in _imported_modules(path):
        if module.startswith(".") or module.split(".")[0] in ("atom", "compass"):
            assert _a_backend(
                module, node
            ), f"{path.name}:{node.lineno} imports {module}"


@pytest.mark.parametrize(
    "crossing",
    [BatchView, RequestShape],
)
def test_the_type_that_crosses_the_seam_is_where_the_scan_can_reach_it(crossing):
    """Every type this package hands out or takes in is defined in a file the
    scan above reads.

    The engine-free property is a property of files: the scan reads this
    package and reads nothing outside it. So a type that leaves the package
    takes its imports out of the scan's reach, and the types listed here are
    the ones whose leaving would matter -- everything this package hands out
    or takes in, not only the batch projection.

    What this catches that the scan does not is one case: a move to a package
    that is not `atom.*` at all. The scan filters on
    `module.split(".")[0] == "atom"` and skips a third-party module entirely,
    so a listed type moved to a vendor package fails here and nowhere else. A
    move that stays under `atom.*` fails the scan too, and there this is a
    second voice on the same fact rather than a new guarantee.

    What it does not catch, and what no import scan can: a config type defined
    beside the engine that reaches `KvGeometry.from_hf_config` as an argument.
    Its `hf_config` parameter is unannotated and reads attribute names off
    whatever it is handed, so that route needs no import in this package and
    leaves nothing here to read. The route is open, and closing it needs an
    instrument that reads what is passed rather than what is imported.
    """
    defined_in = pathlib.Path(inspect.getfile(crossing)).resolve()
    assert defined_in in _backend_modules()


def test_every_module_the_walk_returns_is_a_case():
    """The cases are compared to the walk, not only the walk to its tree.

    A slice or filter where the walk is handed to the parametrisation drops
    cases while the walk itself still returns every module.
    """
    (mark,) = test_the_package_imports_nothing_from_the_engine.pytestmark
    assert mark.args[1] == _backend_modules()
