# SPDX-License-Identifier: MIT
"""An `op_graph` states the files its trace ran and read, and answers while
each reads as it did.

A graph whose capture had imported a module of a root and read a data file
of it answers a run's lookup and `measure ops` while both read as they did:
an edit to a file of the root it never imported nor read keeps it; an edit to
the module or to the data file misses, and the run traces the shape again and
publishes its graph beside the old one. A reader that traces nothing names
each file that reads otherwise. A file of FlyDSL's cache, which a trace
fills as it compiles, is none of them: a container without it reads the
graph. A real capture states the files it ran and read under ATOM's and
aiter's roots and, of Compass's own, those of its two capture packages alone:
an edit to one misses, as does a graph that states none.

A graph of a declared device also answers while each property its capture
declared reads as it did: an edit to the datasheet's compute units misses,
one to its bandwidth does not, and neither misses a graph traced on a card,
which answers only where no graph of the declared device does. Two cards of one
arch publish a graph each: `measure ops` on either reads its own, and a run,
which is on neither, refuses.

No device: but for the real capture and the edits to Compass, the one root is a
package this test writes, and a run's lazy traces take a stand-in tracer, in a
thread of this process, which imports its module and reads its data file.
"""

import functools
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_capture_ir import CONFIG, MAIN, TREE
from test_op_graph_traced_under import config  # noqa: F401  a fixture

from compass.cost.artifacts import (
    ArtifactRefusal,
    ArtifactStore,
    Kind,
    Reading,
    Rule,
    Topology,
)
from compass.cost.spec import layers
from compass.engines.atom import run as compass_run
from compass.engines.atom.bench import ops
from compass.engines.atom.capture import driverless, forward
from compass.engines.atom.capture.forward import decode, structure
from compass.engines.atom.run import traced_source
from compass.pricing.op import capture
from compass.pricing.op.capture.graph import Traced
from compass.pricing.op.ir import Graph, Op

ARCH = "gfx942"
RANK = next(iter(Topology().ranks()))
#: The roots a trace states files of, but aiter's, which no test here loads, and
#: those of Compass's own.
ROOTS = {name: at for name, at in capture.ROOTS.items() if name != "aiter"}
CAPTURES = ("compass/engines/atom/capture", "compass/pricing/op/capture")
#: Each file of the root, as the test writes it and as an edit leaves it.
FILES = {
    "ran.py": ("LEAF = 1\n", "LEAF = 2\n"),
    "idle.py": ("LEAF = 1\n", "LEAF = 2\n"),
    "table.json": ('{"rows": 1}', '{"rows": 2}'),
}


def forget():
    """A new process's readings: each file and root is read again."""
    for cached in (capture._roots, capture._place, capture.file_reading):
        cached.cache_clear()
    capture._here.cache_clear()
    driverless._declared.cache_clear()


@pytest.fixture
def root(tmp_path, monkeypatch):
    """The package `watched`, `capture.ROOTS`' one root: `ran.py`, which the
    stand-in tracer imports, `idle.py`, which nothing imports, and
    `table.json`, which it reads."""
    package = tmp_path / "src" / "watched"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    for name, (text, _) in FILES.items():
        (package / name).write_text(text)
    monkeypatch.syspath_prepend(str(package.parent))
    monkeypatch.setattr(capture, "ROOTS", {"watched": "watched"})
    forget()
    yield package
    for name in ("watched.ran", "watched"):
        sys.modules.pop(name, None)
    forget()


@pytest.fixture
def datasheet(tmp_path, monkeypatch, root):
    """`ARCH`'s datasheet, in a copy of the datasheets this test may edit:
    ``datasheet(path, value)`` states `value` at the dotted `path` of its
    device, read so by a new process."""
    shutil.copytree(layers.ROOT / "devices", tmp_path / "spec" / "devices")
    monkeypatch.setattr(layers, "ROOT", tmp_path / "spec")
    forget()

    def state(path, value):
        sheet = tmp_path / "spec" / "devices" / "mi308x.json"
        document = json.loads(sheet.read_text())
        *within, name = path.split(".")
        held = functools.reduce(dict.__getitem__, within, document["device"])
        assert held.get(name) != value
        held[name] = value
        document["provenance"]["origins"][f"device.{path}"] = {"origin": "assumed"}
        sheet.write_text(json.dumps(document))
        forget()

    return state


def a_card(units, index=0):
    """Card `index` of `ARCH` as `driverless.card` reads one of `units` CUs."""
    props = vars(driverless._props(ARCH)) | {"multi_processor_count": units}
    return {"index": index, "arch": ARCH, "revision": 0, "props": props}


def tracer(config, leaf, package, card=None):  # noqa: F811
    """A stand-in for `forward.Tracer` that runs as a capture of `config` on
    `ARCH`: it imports `watched.ran`, reads `table.json` and writes a file
    beside it, then gives each decode shape as one graph of the one leaf named
    `leaf`, stating its files and device, `ARCH`'s datasheet's or a `card`, as
    the tracer does."""
    at = structure(config, "decode", True, ARCH)
    model = compass_run._file_digest(config.model, "config.json")
    reads = forward.watch_reads()

    def trace(shapes, unsplit=()):
        importlib.import_module("watched.ran")
        (package / "table.json").read_text()
        (package / "written.txt").write_text("written, not read")
        graph = Graph(Traced(at, str(shapes[0])), Op(leaf, "opaque_leaf", (), ()))
        declared = {"arch": ARCH, "files": capture.files_of(reads, traced_source())}
        held = driverless.properties(ARCH)
        declared |= {"card": card} if card else {"device": held}
        return [(graph, model, declared)]

    return SimpleNamespace(trace=trace)


def published(store, config, package, leaf="aiter.held", card=None):  # noqa: F811
    """The key `trace ops` publishes the stand-in's decode B=2 graph at, and
    the files it states."""
    stand_in = tracer(config, leaf, package, card)
    [(graph, model, declared)] = stand_in.trace([decode(2)])
    key = capture.publish(
        store, graph, model, declared, 1, [], "trace ops", traced_source()
    )
    return key, declared["files"]


def edit(package, name):
    """`name` as an edit leaves it, read so by a new process."""
    (package / name).write_text(FILES[name][1])
    forget()


def lookup(monkeypatch, store, config, package):  # noqa: F811
    """A run's lookup over `store`, given ATOM's arguments, each lazy trace the
    stand-in's of one leaf `aiter.here`; and its counts."""
    stand_in = tracer(config, "aiter.here", package)
    monkeypatch.setattr(compass_run, "_tracer", lambda *args: (None, stand_in))
    monkeypatch.setattr(compass_run, "_trace_process", lambda: ThreadPoolExecutor(1))
    lazy = {"lazy_traces": 0, "lazy_trace_wall_seconds": 0}
    args = ["--model", config.model]
    return compass_run._op_graphs(str(store.root), config, ARCH, args, lazy), lazy


def test_a_graph_states_each_file_of_its_roots_it_ran_or_read_and_no_other(
    tmp_path, config, root  # noqa: F811
):
    key, files = published(ArtifactStore(tmp_path / "store"), config, root)

    assert files == {
        "watched": {
            name: capture.file_reading("watched", name, traced_source())
            for name in ("__init__.py", "ran.py", "table.json")
        }
    }
    reading = capture.files_reading(files | {"device": driverless.properties(ARCH)})
    assert key.values["source_root"] == f"{reading.kind}-{reading.value}"


@pytest.mark.parametrize(
    "edited, answers", [("idle.py", True), ("ran.py", False), ("table.json", False)]
)
def test_a_run_reads_a_graph_while_each_file_it_ran_or_read_reads_as_it_did(
    monkeypatch, tmp_path, config, root, edited, answers  # noqa: F811
):
    store = ArtifactStore(tmp_path / "store")
    held, _ = published(store, config, root)
    edit(root, edited)
    run, lazy = lookup(monkeypatch, store, config, root)

    assert run("decode", 2, 2)["op"] == ("aiter.held" if answers else "aiter.here")
    assert lazy["lazy_traces"] == (not answers)
    here = capture.lookup(
        store, held.values["structure"], "decode B=2", traced_source()
    )
    assert (here == held) == answers
    if not answers:  # traced again and published beside it
        assert store.read(held).key == held and store.read(here).key == here
        differ = [k for k in here.values if here.values[k] != held.values[k]]
        assert differ == ["source_root"]


@pytest.mark.parametrize("edited", ["ran.py", "table.json"])
def test_a_reader_that_traces_nothing_names_each_file_that_reads_otherwise(
    tmp_path, config, root, edited  # noqa: F811
):
    store = ArtifactStore(tmp_path / "store")
    published(store, config, root)
    edit(root, edited)
    named = f"differs in files watched/{edited}"

    with pytest.raises(ArtifactRefusal) as bench:
        ops.graph(store, config, decode(2), ARCH)
    assert named in str(bench.value)
    lookup = compass_run._op_graphs(str(store.root), config, ARCH)
    assert named in lookup("decode", 2, 2)


@pytest.mark.parametrize(
    "stated, value, named",
    [
        ("compute_units", 40, "multi_processor_count"),
        ("product_name", "AMD Instinct MI300X", "name"),
        ("revision", 3, "revision"),
        ("memory.bandwidth_bytes_per_s", 1.0e12, None),
    ],
)
def test_a_graph_answers_while_each_property_its_capture_declared_reads_as_it_did(
    monkeypatch, tmp_path, config, root, datasheet, stated, value, named  # noqa: F811
):
    """A reader that traces nothing names the property; one that traces
    publishes its graph beside the old one, and reads it as a run loads it."""
    store = ArtifactStore(tmp_path / "store")
    held, _ = published(store, config, root)
    datasheet(stated, value)

    read = compass_run._op_graphs(str(store.root), config, ARCH)("decode", 2, 2)
    if named:
        assert read.endswith(f"differs in device properties device/{named}")
    run, lazy = lookup(monkeypatch, store, config, root)
    assert run("decode", 2, 2)["op"] == ("aiter.here" if named else "aiter.held")
    assert lazy["lazy_traces"] == bool(named)
    at = held.values["structure"]
    here = capture.lookup(store, at, "decode B=2", traced_source())
    assert (here != held) == bool(named) and store.read(held).key == held


def test_a_graph_traced_on_a_card_answers_whatever_the_datasheet_states(
    tmp_path, config, root, datasheet  # noqa: F811
):
    store = ArtifactStore(tmp_path / "store")
    held, _ = published(store, config, root, card=a_card(80))
    datasheet("compute_units", 40)

    at = held.values["structure"]
    assert capture.lookup(store, at, "decode B=2", traced_source()) == held


@pytest.fixture(params=[False, True], ids=["forwards", "backwards"])
def listing(request, monkeypatch):
    """The store's entries, listed in one order and in the other."""
    real, listed = os.listdir, functools.partial(sorted, reverse=request.param)
    monkeypatch.setattr(os, "listdir", lambda at: listed(real(at)))


def test_a_graph_of_the_declared_device_answers_before_a_cards(
    tmp_path, config, root, listing  # noqa: F811
):
    """Two cards' among them, whichever of the three the store lists first."""
    store = ArtifactStore(tmp_path / "store")
    for units in (80, 304):
        published(store, config, root, f"aiter.cu{units}", a_card(units))
    held, _ = published(store, config, root)

    at = held.values["structure"]
    assert capture.lookup(store, at, "decode B=2", traced_source()) == held


def test_each_card_s_bench_reads_its_own_graph_and_a_run_refuses_the_two(
    monkeypatch, tmp_path, config, root, listing  # noqa: F811
):
    store = ArtifactStore(tmp_path / "store")
    keys = {
        units: published(store, config, root, f"aiter.cu{units}", a_card(units))[0]
        for units in (80, 304)
    }
    # A card that reads the same at another index is one card to the key.
    with pytest.raises(ArtifactRefusal, match="immutable"):
        published(store, config, root, "aiter.cu80", a_card(80, index=3))

    monkeypatch.setattr(forward, "device_arch", lambda: ARCH)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "3,4")

    def bench(units):
        monkeypatch.setattr(driverless, "card", {3: a_card(units, 3)}.get)
        ops._card.cache_clear()
        forget()
        return ops.graph(store, config, decode(2))["region"]["op"]

    assert [bench(units) for units in keys] == ["aiter.cu80", "aiter.cu304"]
    with pytest.raises(
        ArtifactRefusal, match="device/card/multi_processor_count"
    ) as other:
        bench(64)
    assert other.value.rule is Rule.RESOLUTION  # which `--plan` traces past

    for read in (
        lambda: compass_run._op_graphs(str(store.root), config, ARCH)("decode", 2, 2),
        lambda: ops.graph(store, config, decode(2), ARCH),
    ):
        with pytest.raises(ArtifactRefusal, match="multi_processor_count") as run:
            read()
        assert all(key.token() in str(run.value) for key in keys.values())
        assert run.value.rule is Rule.INVALIDATED  # which no trace answers


def with_roots(monkeypatch, *names):
    """A new process whose `capture.ROOTS` are `names` beside `watched`."""
    held = {"watched": "watched"} | {name: ROOTS[name] for name in names}
    monkeypatch.setattr(capture, "ROOTS", held)
    forget()


@pytest.mark.parametrize(
    "edited, answers",
    [
        ("engines/atom/capture/driverless.py", False),
        ("pricing/op/capture/graph.py", False),
        ("pricing/op/op_graph.py", True),
        ("engines/atom/run/__init__.py", True),
    ],
)
def test_an_edit_to_the_capture_and_to_no_other_compass_file_traces_again(
    monkeypatch, tmp_path, config, root, edited, answers  # noqa: F811
):
    with_roots(monkeypatch, *ROOTS)
    store = ArtifactStore(tmp_path / "store")
    held, _ = published(store, config, root)
    real = capture.file_reading

    def reading_here(name, path, source):
        if capture._roots()[name] / path == TREE / "compass" / edited:
            return "0" * 64
        return real(name, path, source)

    monkeypatch.setattr(capture, "file_reading", functools.cache(reading_here))
    forget()
    run, lazy = lookup(monkeypatch, store, config, root)

    assert run("decode", 2, 2)["op"] == ("aiter.held" if answers else "aiter.here")
    assert lazy["lazy_traces"] == (not answers)
    at = held.values["structure"]
    here = capture.lookup(store, at, "decode B=2", traced_source())
    assert (here == held) == answers
    assert store.read(held).key == held and store.read(here).key == here


@pytest.mark.parametrize("unstated", [CAPTURES, ("atom",)])
def test_a_graph_that_states_no_file_of_a_root_is_traced_again(
    monkeypatch, tmp_path, config, root, unstated  # noqa: F811
):
    """As one traced before a trace stated the capture packages. A reader that
    traces nothing names each such root."""
    with_roots(monkeypatch, *(name for name in ROOTS if name not in unstated))
    store = ArtifactStore(tmp_path / "store")
    published(store, config, root)
    with_roots(monkeypatch, *ROOTS)

    refused = compass_run._op_graphs(str(store.root), config, ARCH)("decode", 2, 2)
    assert refused.endswith(f"differs in files {', '.join(unstated)}")
    run, lazy = lookup(monkeypatch, store, config, root)
    assert run("decode", 2, 2)["op"] == "aiter.here" and lazy["lazy_traces"] == 1


def test_a_graph_whose_trace_built_flydsl_cache_files_answers_without_them(
    monkeypatch, tmp_path, config, root  # noqa: F811
):
    """FlyDSL's cache, which aiter points into its own tree, holds an entry
    the trace compiled and read: the graph states the files it ran and read
    but that one, and a lookup in a container of the same tree that lacks the
    cache finds it."""
    cache = root / "jit" / "flydsl_cache"
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(cache))
    built = cache / "aot" / "a3b79e68" / "bmm_a8w8_mxscale_gfx950" / "4888.json"
    built.parent.mkdir(parents=True)
    built.write_text("{}")
    forward.watch_reads()
    built.read_text()
    store = ArtifactStore(tmp_path / "store")
    key, files = published(store, config, root)
    shutil.rmtree(cache)
    forget()

    at = key.values["structure"]
    assert capture.lookup(store, at, "decode B=2", traced_source()) == key
    assert sorted(files["watched"]) == ["__init__.py", "ran.py", "table.json"]


def test_a_graph_keyed_by_its_files_answers_under_its_torch_alone(
    monkeypatch, tmp_path, config, root  # noqa: F811
):
    store = ArtifactStore(tmp_path / "store")
    under = capture.traced_under(traced_source())
    with monkeypatch.context() as m:
        other = {**under, "torch": Reading.stated("2.0.0+other")}
        m.setattr(capture, "traced_under", lambda source: other)
        published(store, config, root, "aiter.other")
    at = structure(config, "decode", True, ARCH)

    assert capture.lookup(store, at, "decode B=2", traced_source()) is None
    key, _ = published(store, config, root)
    assert capture.lookup(store, at, "decode B=2", traced_source()) == key
    assert ops.graph(store, config, decode(2), ARCH)["region"]["op"] == "aiter.held"


def test_a_capture_states_the_files_it_ran_and_read_and_answers_while_they_do(
    tmp_path, monkeypatch
):
    """The 27B traced at two widths in a process of its own, as
    `test_capture_ir` traces it: its second graph, traced after the first was
    published, states ATOM's model runner, a data file of aiter's it read and
    every module of Compass's capture packages, and no other Compass file nor
    ATOM's server, and each property of its declared device, and answers here
    until one of its files reads otherwise."""
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    argv = ["trace", "ops", "--model", str(tmp_path / "model")]
    argv += ["--width", "2", "--width", "4"]
    done = subprocess.run(
        [sys.executable, "-c", MAIN, *argv, "--store", str(tmp_path / "store")],
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
        cwd=TREE,
        env={**os.environ, "PYTHONPATH": str(TREE)},
    )
    tokens = re.findall(r"^published .* as (\w+)$", done.stdout, re.MULTILINE)
    assert len(tokens) == 2, f"rc {done.returncode}\n{done.stderr[-4000:]}"
    store = ArtifactStore(tmp_path / "store")
    entry = store.read(store.key_from_token(Kind.OP_GRAPH, tokens[1]))
    files = json.loads(entry.read_member("files", RANK, "json"))
    data = [path for path in files["aiter"] if not path.endswith(".py")]
    at, shape = entry.key.values["structure"], entry.key.values["shape"]

    device = json.loads(entry.read_member("declared", RANK, "json"))["device"]
    assert device == driverless.properties(device["gcnArchName"])
    reading = capture.files_reading(files | {"device": device})
    assert entry.key.values["source_root"] == f"{reading.kind}-{reading.value}"
    assert "model_engine/model_runner.py" in files["atom"] and data
    assert not [p for p in files["atom"] if p.startswith(("compass/", "entrypoints/"))]
    ran = {root: sorted(files[root]) for root in files.keys() - {"atom", "aiter"}}
    assert ran == {
        root: sorted(path.name for path in (TREE / root).glob("*.py"))
        for root in CAPTURES
    }
    assert capture.lookup(store, at, shape, traced_source()) == entry.key
    real = capture.file_reading
    for edited, answers in (
        (("atom", "entrypoints/openai_server.py"), True),
        (("atom", "model_engine/model_runner.py"), False),
        (("aiter", data[0]), False),
    ):

        def reading_here(root, path, source, edited=edited):
            return "0" * 64 if (root, path) == edited else real(root, path, source)

        monkeypatch.setattr(capture, "file_reading", functools.cache(reading_here))
        capture._here.cache_clear()
        assert (
            capture.lookup(store, at, shape, traced_source()) == entry.key
        ) == answers, edited
