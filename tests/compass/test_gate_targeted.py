# SPDX-License-Identifier: MIT
"""`gate_targeted.sh` runs the test files a change adds or edits, as
`gate_cpu.sh` runs them, and the cargo tests an atom/mesh change is due, and
says so on one verdict line.

Each case runs the real script over a throwaway tree, built as
`test_gate_cpu_verdict_through_pipe.py` builds its own, with a test file that
passes, one that fails, one the exclusion list names, one under tests/plugin,
and one whose test skips for want of a driver-run input. Its torch is a stub
that finds no driver, or the GPU target a case names. Nothing needs a driver.
"""

import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from test_gate_cpu_mesh import (
    BUILD,
    CARGO,
    GATE,
    GROUP,
    STOPS,
    TARGETS,
    TIMED,
    assert_stopped,
    stoppable,
)
from test_gate_gpu_driver_run import ROUTER
from test_gate_gpu_verdict_through_pipe import _torch

REPO = Path(__file__).resolve().parents[2]
BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(
    BASH is None or shutil.which("git") is None, reason="needs bash and git"
)

FILES = {
    "tests/test_ok.py": "def test_ok():\n    pass\n",
    "tests/sub/test_bad.py": "def test_bad():\n    assert False\n",
    "tests/test_kernel.py": "def test_kernel():\n    pass\n",
    "tests/plugin/test_plugin.py": "def test_plugin():\n    pass\n",
    "tests/test_slice.py": "import pytest\n\n\ndef test_run():\n"
    "    pytest.skip('needs a driver and ATOM_COMPASS_SLICE_MODEL')\n",
}
#: A torch that finds no driver, as in the CPU container.
NO_DRIVER = (
    "class cuda:\n    def get_device_properties(i):\n"
    "        raise RuntimeError('No HIP GPUs are available')\n"
)


def _tree(root):
    """A minimal checkout the gate accepts; nothing stamped."""
    shutil.copytree(
        REPO / "scripts" / "compass",
        root / "scripts" / "compass",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (root / "scripts" / "compass" / "cpu_gate_exclude.txt").write_text(
        "tests/test_kernel.py\n"
    )
    (root / "scripts" / "compass" / "cpu_gate_alone.txt").write_text("")
    (root / "atom").mkdir()
    (root / "atom" / "__init__.py").write_text("")
    (root / "torch").mkdir()
    (root / "torch" / "__init__.py").write_text(NO_DRIVER)
    for name, text in FILES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


def _run(root, *args, session=False, **env):
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("COMPASS_", "ATOM_COMPASS_"))
        and k not in ("ATOMESH", "PYTEST_ADDOPTS")
    }
    clean["PATH"] = os.path.dirname(sys.executable) + os.pathsep + clean["PATH"]
    # A checkout above the temp dir must not make the bare tree look like git.
    clean["GIT_CEILING_DIRECTORIES"] = str(root.parent)
    out = subprocess.run(
        [BASH, "scripts/compass/gate_targeted.sh", *args],
        cwd=root,
        env={**clean, **env},
        start_new_session=session,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    keyed = [ln for ln in out.stdout.splitlines() if "GATE_TARGETED_RC=" in ln]
    assert len(keyed) == 1 and out.stdout.splitlines()[-1] == keyed[0], out.stdout
    return out


def _gpu(root, arch="gfx950"):
    """Make `root`'s torch read `arch` for the first card, as in a GPU container."""
    (root / "torch" / "__init__.py").write_text(_torch(arch))


def _changed(root, *names):
    (root / "changed.txt").write_text("".join(n + "\n" for n in names))
    return str(root / "changed.txt")


@pytest.fixture
def tree(tmp_path):
    return _tree(tmp_path / "ATOM")


def test_no_changed_test_file_passes_without_pytest(tree):
    lst = _changed(tree, "atom/x.py", "tests/conftest.py", "tests/test_gone.py")
    out = _run(tree, COMPASS_CHANGED_FILES=lst)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "select: none (COMPASS_CHANGED_FILES)" in out.stdout
    assert "pytest:" not in out.stdout


@pytest.mark.parametrize(
    "name, rc, verdict",
    [("tests/test_ok.py", 0, "1 passed"), ("tests/sub/test_bad.py", 1, "1 failed")],
)
def test_only_the_changed_test_file_runs(tree, name, rc, verdict):
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, "atom/x.py", name))
    assert out.returncode == rc, out.stdout + out.stderr
    assert "select: 1 file(s) (COMPASS_CHANGED_FILES), 1 run here" in out.stdout
    assert verdict in out.stdout and "deselected" in out.stdout, out.stdout


@pytest.mark.parametrize(
    "name",
    ["tests/test_kernel.py", "tests/plugin/test_plugin.py", "tests/test_slice.py"],
)
def test_a_file_the_cpu_container_cannot_run_exits_98_naming_it(tree, name):
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, name, "tests/test_ok.py"))
    assert out.returncode == 98, out.stdout + out.stderr
    assert "1 passed" in out.stdout, "the runnable file still ran"
    verdict = out.stdout.splitlines()[-1]
    assert verdict.endswith(f"not run here: {name}; see 'not run here' above"), verdict


def test_a_file_cpu_gate_alone_lists_runs_in_a_process_that_collects_it_alone(tree):
    """`test_lone.py` fails in a process that has collected `test_plant.py`,
    which plants a module; listed in cpu_gate_alone.txt, it passes."""
    (tree / "tests" / "test_plant.py").write_text(
        "import sys\nsys.modules['planted'] = sys\n"
    )
    (tree / "tests" / "test_lone.py").write_text(
        "import sys\n\n\ndef test_lone():\n    assert 'planted' not in sys.modules\n"
    )
    (tree / "scripts" / "compass" / "cpu_gate_alone.txt").write_text(
        "tests/test_lone.py\n"
    )
    lst = _changed(tree, "tests/test_lone.py", "tests/test_ok.py")
    out = _run(tree, COMPASS_CHANGED_FILES=lst)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.count("1 passed") == 2, out.stdout


def test_the_gpu_container_runs_the_excluded_file_and_fails_a_driver_run_skip(tree):
    _gpu(tree)
    lst = _changed(tree, "tests/test_kernel.py")
    out = _run(tree, COMPASS_CHANGED_FILES=lst, ATOM_COMPASS_SLICE_MODEL="/m")
    assert out.returncode == 0 and "1 passed" in out.stdout, out.stdout + out.stderr
    lst = _changed(tree, "tests/test_slice.py")
    out = _run(tree, COMPASS_CHANGED_FILES=lst, ATOM_COMPASS_SLICE_MODEL="/m")
    assert out.returncode == 92, out.stdout + out.stderr
    assert "skipped in the GPU container: tests/test_slice.py" in (
        out.stdout.splitlines()[-1]
    )


def test_the_gpu_container_passes_a_skip_naming_only_a_driver(tree):
    _gpu(tree)
    (tree / "tests" / "test_arch.py").write_text(SKIP.format("no driver"))
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, "tests/test_arch.py"))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "1 skipped" in out.stdout, out.stdout


def test_a_slice_model_without_a_driver_is_the_cpu_container(tree):
    lst = _changed(tree, "tests/test_kernel.py", "tests/test_ok.py")
    out = _run(tree, COMPASS_CHANGED_FILES=lst, ATOM_COMPASS_SLICE_MODEL="/m")
    print(out.stdout.splitlines()[-1])
    assert out.returncode == 98, out.stdout + out.stderr
    assert "gpu:" not in out.stdout and "1 passed" in out.stdout
    assert "tests/test_kernel.py: cpu_gate_exclude.txt leaves it out" in out.stderr


def _git(root, *args):
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git + list(args), check=True, capture_output=True)


@pytest.mark.parametrize("source", ["git", "stamp", "file", "none"])
def test_the_changed_list_comes_from_gate_cpus_sources(tree, source):
    if source == "git":
        _git(tree, "init", "-q")
        _git(tree, "add", "-A")
        _git(tree, "commit", "-qm", "base")
        _git(tree, "branch", "feature/atomcompass_new")
        (tree / "tests" / "test_new.py").write_text("def test_new():\n    pass\n")
        _git(tree, "add", "-A")
        _git(tree, "commit", "-qm", "head")
    elif source != "none":
        (tree / ".compass-changed").write_text("tests/test_ok.py\n")
    env = {}
    if source == "file":
        # The supplied list wins over the stamp beside it.
        env["COMPASS_CHANGED_FILES"] = _changed(tree, "tests/sub/test_bad.py")
    out = _run(tree, **env)
    if source == "none":
        assert out.returncode == 98, out.stdout + out.stderr
        assert "never stamped" in out.stdout.splitlines()[-1]
        return
    want = {
        "git": "(diff vs feature/atomcompass_new ",
        "stamp": "(.compass-changed stamp)",
        "file": "(COMPASS_CHANGED_FILES)",
    }[source]
    assert f"select: 1 file(s) {want}" in out.stdout, out.stdout
    assert out.returncode == (1 if source == "file" else 0), out.stdout + out.stderr


def test_a_setup_error_fails_the_gate_by_name(tree):
    (tree / "tests" / "test_setup.py").write_text(
        "import pytest\n\n\n@pytest.fixture\ndef step():\n    raise RuntimeError\n\n\n"
        "def test_step(step):\n    pass\n"
    )
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, "tests/test_setup.py"))
    assert out.returncode == 1, out.stdout + out.stderr
    assert "\nERROR tests/test_setup.py::test_step" in out.stdout, out.stdout
    verdict = out.stdout.splitlines()[-1]
    assert verdict.endswith("the FAILED and ERROR lines above name the tests"), verdict


def test_a_caller_r_flag_is_refused(tree):
    out = _run(tree, "-rE", COMPASS_CHANGED_FILES=_changed(tree, "tests/test_ok.py"))
    assert out.returncode == 95, out.stdout + out.stderr


def test_another_checkouts_copy_is_refused(tree, tmp_path):
    other = _tree(tmp_path / "other")
    lst = _changed(tree, "tests/test_ok.py")
    out = subprocess.run(
        [BASH, str(other / "scripts" / "compass" / "gate_targeted.sh")],
        cwd=tree,
        env={**os.environ, "COMPASS_CHANGED_FILES": lst},
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert out.returncode == 99, out.stdout + out.stderr
    assert out.stdout.splitlines()[-1].startswith("GATE_TARGETED_RC=99 NOT PASSED")


def test_the_gpu_container_follows_gpu_gate_skip_for_the_first_cards_target(tree):
    _gpu(tree, "gfx942")
    (tree / "scripts" / "compass" / "gpu_gate_skip.txt").write_text(
        "gfx950 tests/test_kernel.py\ngfx942 tests/test_ok.py\ngfx942 driver-run\n"
    )
    lst = _changed(tree, "tests/test_ok.py", "tests/test_kernel.py")
    env = {"ATOM_COMPASS_SLICE_MODEL": "/m"}
    out = _run(tree, COMPASS_CHANGED_FILES=lst, **env)
    assert out.returncode == 98, out.stdout + out.stderr
    assert "tests/test_ok.py: gpu_gate_skip.txt leaves it out on gfx942" in out.stderr
    assert out.stdout.splitlines()[-1].endswith(
        "not run here: tests/test_ok.py; see 'not run here' above"
    )
    # Its nodes hold no driver-run inputs, so a driver-run skip is accepted.
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, "tests/test_slice.py"), **env)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "driver-run: skips accepted on gfx942" in out.stdout


# Where the target's nodes hold no driver-run inputs, a selected file with a
# capability-marked case is not run, as gate_gpu.sh's scope all leaves it out
# there: the case would skip, and a marked case that skips fails. Where they
# hold them, it runs.
@pytest.mark.parametrize("held", [False, True], ids=["no-inputs", "inputs"])
def test_the_gpu_container_leaves_out_a_marked_file_where_no_input_is_held(tree, held):
    _gpu(tree, "gfx1250")
    skips = "" if held else "gfx1250 driver-run\n"
    (tree / "scripts" / "compass" / "gpu_gate_skip.txt").write_text(skips)
    marked, plain = "tests/compass/test_marked.py", "tests/compass/test_plain.py"
    (tree / "tests" / "compass").mkdir()
    (tree / marked).write_text(
        "import pytest\n\n\n@pytest.mark.capability('tp1', 0)\ndef test_m():\n"
        "    pytest.skip('needs ATOM_COMPASS_SLICE_MODEL')\n"
    )
    (tree / plain).write_text(SKIP.format("ATOM_COMPASS_SLICE_MODEL"))
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, marked, plain))
    print(out.stdout.splitlines()[-1])
    if held:
        assert out.returncode == 92, out.stdout + out.stderr
        assert "2 skipped" in out.stdout
        assert f"skipped in the GPU container: {marked} {plain};" in out.stdout
        return
    assert out.returncode == 98, out.stdout + out.stderr
    assert "1 skipped" in out.stdout
    assert "driver-run: skips accepted on gfx1250" in out.stdout
    assert (
        f"{marked}: gfx1250's nodes hold no driver-run inputs, "
        "so the CPU container runs this scenario file"
    ) in out.stderr
    assert out.stdout.splitlines()[-1].endswith(
        f"not run here: {marked}; see 'not run here' above"
    )


SMOKE = "tests/compass/test_cctraces_sim_smoke.py"


def test_the_gpu_container_runs_the_smoke_alone_with_its_own_model(tree):
    _gpu(tree)
    (tree / "tests" / "compass").mkdir()
    (tree / SMOKE).write_text(
        "import os\n\n\ndef test_smoke():\n"
        "    assert os.environ['ATOM_COMPASS_SLICE_MODEL'] == '/cc'\n"
    )
    (tree / "tests" / "test_ok.py").write_text(
        "import os\n\n\ndef test_ok():\n"
        "    assert os.environ['ATOM_COMPASS_SLICE_MODEL'] == '/m'\n"
    )
    out = _run(
        tree,
        COMPASS_CHANGED_FILES=_changed(tree, SMOKE, "tests/test_ok.py"),
        ATOM_COMPASS_SLICE_MODEL="/m",
        ATOM_COMPASS_CCTRACES_MODEL="/cc",
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.count("1 passed") == 2, out.stdout


def test_the_gpu_container_leaves_out_the_multi_gpu_tests_as_gate_gpu_does(tree):
    """A multi_gpu(n) test fails where fewer than n GPUs are visible, so
    gate_gpu.sh runs a tests/gpu file without it, and so does this gate."""
    _gpu(tree)
    (tree / "tests" / "gpu").mkdir()
    (tree / "tests" / "gpu" / "test_cards.py").write_text(
        "import pytest\n\n\n@pytest.mark.multi_gpu(2)\ndef test_two():\n"
        "    pytest.fail('needs 2 GPUs in one process')\n\n\n"
        "def test_one():\n    pass\n"
    )
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, "tests/gpu/test_cards.py"))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "1 passed" in out.stdout and "1 failed" not in out.stdout, out.stdout


def test_a_selected_file_holding_no_test_passes_saying_so(tree):
    (tree / "tests" / "test_empty.py").write_text("")
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, "tests/test_empty.py"))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "no test collected from tests/test_empty.py" in out.stdout


# A module-level skip runs at collection, so a file the change did not select
# still prints its skip line.
@pytest.mark.parametrize(
    "selected, gpu",
    [("tests/test_empty.py", False), ("tests/test_ok.py", True)],
)
def test_only_a_selected_files_driver_run_skip_counts(tree, selected, gpu):
    env = {"ATOM_COMPASS_SLICE_MODEL": "/m"} if gpu else {}
    if gpu:
        _gpu(tree)
    (tree / "tests" / "test_empty.py").write_text("")
    (tree / "tests" / "test_module_skip.py").write_text(
        "import pytest\n\npytest.skip('needs ATOM_COMPASS_SLICE_MODEL', "
        "allow_module_level=True)\n"
    )
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, selected), **env)
    assert "SKIPPED [1] tests/test_module_skip.py" in out.stdout, out.stdout
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.splitlines()[-1] == "GATE_TARGETED_RC=0 PASSED"


# A helper's skip line names the helper, which files the change did not select
# call at module level too. What decides is whether a test of the file ran.
@pytest.mark.parametrize(
    "name, rc, args",
    [
        ("fixture", 98, []),
        ("fixture", 98, ["--junitxml=own.xml"]),
        ("module", 98, []),
        ("two_lines", 98, []),
        ("one_ran", 0, []),
        ("xfail", 0, []),
        ("package", 0, []),
        ("ok", 0, []),
    ],
)
def test_a_file_whose_every_test_skipped_for_a_gpu_is_not_run_here(
    tree, name, rc, args
):
    helper = "import pytest\n\n\ndef need(what):\n    pytest.skip(what, allow_module_level=True)\n"
    (tree / "tests" / "helper.py").write_text(helper)
    head = "import pytest\nfrom helper import need\n\n\n"
    asks = "@pytest.fixture\ndef stack():\n    need('needs a {}')\n\n\n"
    test = "def test_stack(stack):\n    pass\n"
    xfail = "@pytest.mark.xfail\ndef test_x():\n    assert False\n"
    for stem, text in {
        "fixture": head + asks.format("GPU: aiter probes one") + test,
        "module": head + "need('needs a GPU: aiter probes one')\n",
        "two_lines": SKIP.format("jq,\\nand a GPU"),
        "one_ran": head + asks.format("GPU") + test + FILES["tests/test_ok.py"],
        "xfail": head + asks.format("GPU") + test + xfail,
        "package": head + asks.format("package") + test,
    }.items():
        (tree / "tests" / f"test_{stem}.py").write_text(text)
    path = f"tests/test_{name}.py"
    out = _run(tree, *args, COMPASS_CHANGED_FILES=_changed(tree, path))
    assert out.returncode == rc, out.stdout + out.stderr
    assert (f"not run here: {path};" in out.stdout) == (rc == 98), out.stdout


@pytest.mark.parametrize("skip", ["test", "module"])
def test_a_checkout_under_a_directory_named_gpu_gives_no_gpu_skip(tmp_path, skip):
    tree = _tree(tmp_path / "GPU" / "ATOM")
    module = "import pytest\n\npytest.skip('needs jq', allow_module_level=True)\n"
    text = SKIP.format("jq") if skip == "test" else module
    (tree / "tests" / "test_jq.py").write_text(text)
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, "tests/test_jq.py"))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "1 skipped" in out.stdout, out.stdout


def test_each_skipped_file_is_named_from_its_own_processs_report(tree):
    """`test_a.py` and `test_b.py` skip in two processes; `test_a2.py`, whose
    name starts as `test_a.py`'s does, runs in a third."""
    files = ["tests/test_a.py", "tests/test_a2.py", "tests/test_b.py"]
    for name in files:
        (tree / name).write_text(SKIP.format("a GPU"))
    (tree / files[1]).write_text(FILES["tests/test_ok.py"])
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, *files))
    assert out.returncode == 98 and "== process 3 of 3" in out.stdout, out.stdout
    assert f"not run here: {files[0]} {files[2]};" in out.stdout, out.stdout


EXIT = "import os\n\n\ndef test_exit():\n    os._exit(0)\n"


@pytest.mark.parametrize(
    "args, addopts",
    [
        ([], ""),
        (["--junitxml=own.xml"], ""),
        (["--junitxml=~/own.xml"], ""),
        ([], "--junitxml=own.xml"),
    ],
    ids=["none", "argument", "tilde", "addopts"],
)
def test_an_old_report_is_not_read_for_a_process_that_wrote_none(tree, args, addopts):
    (tree / "tests" / "test_exit.py").write_text(EXIT)
    (tree / "own.xml").write_text("<testsuites />")
    lst = _changed(tree, "tests/test_exit.py")
    env = {"HOME": str(tree), "PYTEST_ADDOPTS": addopts}
    out = _run(tree, *args, COMPASS_CHANGED_FILES=lst, **env)
    assert out.returncode == 94, out.stdout + out.stderr
    assert (tree / "own.xml").read_text() == "<testsuites />"


def test_another_processs_report_is_not_read_for_one_that_wrote_none(tree):
    """The file run alone writes its report just before the other process."""
    (tree / "tests" / "test_exit.py").write_text(EXIT)
    alone = tree / "scripts" / "compass" / "cpu_gate_alone.txt"
    alone.write_text("tests/test_ok.py\n")
    lst = _changed(tree, "tests/test_ok.py", "tests/test_exit.py")
    out = _run(tree, "--junitxml=own.xml", COMPASS_CHANGED_FILES=lst)
    assert "1 passed" in out.stdout and (tree / "own.xml.alone1").exists(), out.stdout
    assert out.returncode == 94, out.stdout + out.stderr


def test_a_callers_report_that_cannot_be_written_fails_the_gate(tree):
    lst = _changed(tree, "tests/test_ok.py")
    out = _run(tree, "--junitxml=changed.txt/own.xml", COMPASS_CHANGED_FILES=lst)
    assert out.returncode == 1, out.stdout + out.stderr


@pytest.mark.parametrize("gpu", [False, True])
def test_a_selected_files_cargo_skip_refuses_with_96(tree, gpu):
    env = {"ATOM_COMPASS_SLICE_MODEL": "/m"} if gpu else {}
    if gpu:
        _gpu(tree)
    (tree / "tests" / "test_mesh.py").write_text(
        "import pytest\n\n\ndef test_router():\n"
        '    pytest.skip("cargo cannot resolve atomesh\'s dependencies here")\n'
    )
    lst = _changed(tree, "tests/test_mesh.py", "tests/test_ok.py")
    out = _run(tree, COMPASS_CHANGED_FILES=lst, **env)
    assert out.returncode == 96, out.stdout + out.stderr
    assert out.stdout.splitlines()[-1].startswith(
        "GATE_TARGETED_RC=96 NOT PASSED -- tests/test_mesh.py skipped, cargo"
    )


MESH = (
    "import pytest\n\n\n{}def build():\n"
    '    pytest.skip("cargo cannot resolve atomesh\'s dependencies here")\n\n\n'
)


# A selected test can reach the skip through a file the change did not select.
# A fixture's skip names the test that asked for it; a helper's names the line
# that raised it, inside the helper. Either way it counts.
@pytest.mark.parametrize(
    "fixture, named",
    [("@pytest.fixture\n", "tests/test_pd.py"), ("", "tests/test_mesh.py")],
)
def test_a_cargo_skip_through_another_file_refuses_with_96(tree, fixture, named):
    (tree / "tests" / "test_mesh.py").write_text(MESH.format(fixture))
    (tree / "tests" / "test_pd.py").write_text(
        "from test_mesh import build\n\n\n"
        + (
            "def test_pd(build):\n    pass\n"
            if fixture
            else "def test_pd():\n    build()\n"
        )
    )
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, "tests/test_pd.py"))
    assert out.returncode == 96, out.stdout + out.stderr
    assert out.stdout.splitlines()[-1].startswith(
        f"GATE_TARGETED_RC=96 NOT PASSED -- {named} skipped, cargo"
    )


INPUT = f"ATOM_COMPASS_SLICE_MODEL org/tiny {'0' * 40} config.json"
SKIP = "import pytest\n\n\ndef test_skip():\n    pytest.skip('needs {}')\n"


def _inputs(tree):
    """Stand-ins in `tree` for the inputs' check, router_binary and its atomesh
    build, and the directory of the input its gate_inputs.txt lists, built."""
    files = {
        "scripts/compass/gate_inputs.txt": INPUT + "\n",
        "compass/__init__.py": "",
        "compass/tools/drive/__init__.py": "",
        "compass/engines/atom/drive/shard_headers.py": "def missing(model):\n    return []\n",
        "compass/engines/atom/run.py": ROUTER,
        "atom/mesh/target/release/atomesh": "#!/bin/sh\n",
        "tests/test_inputs.py": "import os\nimport shutil\n\n\ndef test_inputs():\n"
        "    assert os.environ['ATOM_COMPASS_SLICE_MODEL'].endswith('/org/tiny')\n"
        "    assert shutil.which('atomesh') == os.environ['ATOMESH']\n",
        "tests/test_image.py": SKIP.format("ATOM_COMPASS_IMAGE_MODEL"),
        "tests/test_mesh.py": SKIP.format("atomesh on PATH"),
        "tests/test_driver.py": SKIP.format("ATOM_COMPASS_SLICE_MODEL"),
        "tests/driver/test_path.py": SKIP.format("ATOM_COMPASS_SLICE_MODEL"),
        "tests/test_vram.py": SKIP.format("a driver"),
    }
    for name, text in files.items():
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(text)
    (tree / "atom/mesh/target/release/atomesh").chmod(0o755)
    model = tree.parent / "inputs" / "org" / "tiny"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (model / ".compass-input").write_text(INPUT + "\n")
    return str(tree.parent / "inputs")


# In the CPU container, a skip naming only inputs the run set fails it, whatever
# its file is called; one naming a driver or an input the run did not set leaves
# its file not run here.
@pytest.mark.parametrize(
    "name, rc, verdict",
    [
        ("tests/test_inputs.py", 0, "PASSED"),
        ("tests/test_driver.py", 92, "tests/test_driver.py skipped with the inputs"),
        ("tests/driver/test_path.py", 92, "test_path.py skipped with the inputs"),
        ("tests/test_mesh.py", 92, "tests/test_mesh.py skipped with the inputs"),
        ("tests/test_image.py", 98, "not run here: tests/test_image.py"),
        ("tests/test_slice.py", 98, "not run here: tests/test_slice.py"),
        ("tests/test_vram.py", 98, "not run here: tests/test_vram.py"),
    ],
)
def test_the_cpu_container_exports_the_inputs_and_fails_a_skip_for_them(
    tree, name, rc, verdict
):
    inputs = _inputs(tree)
    lst = _changed(tree, name)
    out = _run(tree, COMPASS_CHANGED_FILES=lst, COMPASS_GATE_INPUTS=inputs)
    print(out.stdout.splitlines()[-1])
    assert out.returncode == rc, out.stdout + out.stderr
    assert verdict in out.stdout.splitlines()[-1]
    assert f"input:  ATOM_COMPASS_SLICE_MODEL={inputs}/org/tiny\n" in out.stdout
    assert f"input:  ATOMESH={tree}/atom/mesh/target/release/atomesh\n" in out.stdout


# A tree with the scenario tests requires the inputs in the CPU container,
# naming each one missing; the GPU container takes them only where they are set.
@pytest.mark.parametrize(
    "gpu, atomesh, rc, verdict",
    [
        (False, None, 92, "-- COMPASS_GATE_INPUTS is unset;"),
        (
            False,
            "/x/atomesh-old",
            92,
            (
                "-- ATOMESH, ValueError: router binary /x/atomesh-old "
                "names no commit; COMPASS_GATE_INPUTS is unset;"
            ),
        ),
        (True, None, 0, "GATE_TARGETED_RC=0 PASSED"),
    ],
    ids=["cpu", "cpu-atomesh", "gpu"],
)
def test_a_scenario_tree_needs_the_inputs_in_the_cpu_container(
    tree, gpu, atomesh, rc, verdict
):
    _inputs(tree)
    (tree / "tests" / "compass").mkdir()
    (tree / "tests" / "compass" / "test_scenario.py").write_text(
        "# reads ATOM_COMPASS_SLICE_MODEL\n"
    )
    if gpu:
        _gpu(tree)
    env = {"ATOMESH": atomesh} if atomesh else {}
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, "tests/test_ok.py"), **env)
    print(out.stdout.splitlines()[-1])
    assert out.returncode == rc, out.stdout + out.stderr
    assert verdict in out.stdout.splitlines()[-1]
    assert ("1 passed" in out.stdout) == gpu


#: A test that records the process that ran it and that process's basetemp.
RECORD = (
    "import os\nimport pathlib\n\n\ndef test_{name}(tmp_path):\n"
    "    marker = pathlib.Path({ran!r}) / ('{name}.' + str(os.getpid()))\n"
    "    marker.write_text(str(tmp_path.parent))\n"
)
RECORDED = ["tests/test_a.py", "tests/test_b.py", "tests/sub/test_c.py"]


def _recording(tree):
    """Three selected files whose tests record their process; returns the
    changed list naming them and the directory the records land in."""
    ran = tree / "ran"
    ran.mkdir()
    for name in RECORDED:
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            RECORD.format(name=path.stem.removeprefix("test_"), ran=str(ran))
        )
    lst = _changed(tree, *RECORDED)
    return lst, ran


def _processes(ran):
    pids = {}
    for marker in ran.iterdir():
        name, pid = marker.name.split(".")
        pids.setdefault(name, []).append(pid)
    return pids


@pytest.mark.parametrize("jobs", ["1", "2", "8", None])
def test_a_selection_runs_once_in_as_many_processes_as_jobs_or_files(tree, jobs):
    lst, ran = _recording(tree)
    env = {"COMPASS_GATE_JOBS": jobs} if jobs else {}
    out = _run(tree, COMPASS_CHANGED_FILES=lst, **env)
    assert out.returncode == 0, out.stdout + out.stderr
    pids = _processes(ran)
    assert sorted(pids) == ["a", "b", "c"], pids
    assert all(len(p) == 1 for p in pids.values()), pids
    want = min(int(jobs or 20), len(RECORDED))
    assert len({p[0] for p in pids.values()}) == want, pids


def test_a_file_the_changed_list_names_twice_runs_once(tree):
    lst, ran = _recording(tree)
    _changed(tree, *RECORDED, RECORDED[0])
    out = _run(tree, COMPASS_CHANGED_FILES=lst)
    assert out.returncode == 0, out.stdout + out.stderr
    pids = _processes(ran)
    assert sorted(pids) == ["a", "b", "c"], pids
    assert all(len(p) == 1 for p in pids.values()), pids


def test_the_gpu_container_runs_the_selection_in_one_process(tree):
    _gpu(tree)
    lst, ran = _recording(tree)
    out = _run(tree, COMPASS_CHANGED_FILES=lst, ATOM_COMPASS_SLICE_MODEL="/m")
    assert out.returncode == 0, out.stdout + out.stderr
    pids = _processes(ran)
    assert len({p[0] for p in pids.values()}) == 1, pids


COMPILED = "tests/compile_only/test_c.py"
CASES = (
    "import os\nimport pathlib\n\nimport pytest\n\n\n"
    "@pytest.mark.parametrize('n', {params})\ndef test_case(n, tmp_path):\n"
    "    pathlib.Path(f'temp.{{os.getpid()}}').write_text(str(tmp_path.parent))\n"
    "    assert os.environ['CU_NUM'] == '256'\n    assert n != {bad}\n"
)


def _compiled(tree, text):
    """Write `text` as a compile-only file; returns the changed list naming it
    and one other file."""
    (tree / COMPILED).parent.mkdir()
    (tree / COMPILED).write_text(text)
    return _changed(tree, COMPILED, "tests/test_ok.py")


@pytest.mark.parametrize(
    "jobs, cases, processes", [(None, 20, 8), ("3", 7, 3), ("1", 5, 1), (None, 3, 8)]
)
def test_compile_only_cases_run_once_over_their_processes(tree, jobs, cases, processes):
    lst = _compiled(tree, CASES.format(params=range(cases), bad=-1))
    env = {"COMPASS_GATE_JOBS": jobs} if jobs else {}
    out = _run(tree, "--junitxml=own.xml", COMPASS_CHANGED_FILES=lst, **env)
    assert out.returncode == 0, out.stdout + out.stderr
    ran = {
        path.name: [c.get("name") for c in ET.parse(path).iter("testcase")]
        for path in tree.glob("own.xml*")
    }
    assert ran.pop("own.xml") == ["test_ok"]
    names = [f"test_case[{n}]" for n in range(cases)]
    assert ran == {
        f"own.xml.compile{k + 1}": names[k::processes] for k in range(processes)
    }
    temps = [path.read_text() for path in tree.glob("temp.*")]
    assert len(temps) == len(set(temps)) == min(cases, processes), temps


def test_compile_only_cases_from_a_set_run_once_each(tree):
    """Without one hash seed, each process collects them in another order."""
    lst = _compiled(tree, CASES.format(params=set("abcdefghijkl"), bad=-1))
    out = _run(tree, "--junitxml=own.xml", COMPASS_CHANGED_FILES=lst)
    assert out.returncode == 0, out.stdout + out.stderr
    reports = tree.glob("own.xml.compile*")
    ran = [c.get("name") for r in reports for c in ET.parse(r).iter("testcase")]
    assert sorted(ran) == [f"test_case[{c}]" for c in "abcdefghijkl"]


def test_compile_only_processes_that_collect_in_another_order_fail_the_gate(tree):
    params = "__import__('random').sample(range(12), 12)"
    lst = _compiled(tree, CASES.format(params=params, bad=-1))
    out = _run(tree, COMPASS_CHANGED_FILES=lst)
    assert out.returncode == 94, out.stdout + out.stderr
    assert "did not collect the same cases in one order" in out.stdout.splitlines()[-1]


@pytest.mark.parametrize("bad", [0, 2])
def test_a_failure_in_any_compile_only_process_fails_the_gate(tree, bad):
    lst = _compiled(tree, CASES.format(params=range(3), bad=bad))
    out = _run(tree, COMPASS_CHANGED_FILES=lst)
    assert out.returncode == 1, out.stdout + out.stderr
    heading = "== tests/compile_only, process "
    first, *others = out.stdout.split(heading)
    assert len(others) == 7, out.stdout
    assert f"FAILED {COMPILED}::test_case[{bad}]" in [first, *others][bad], out.stdout


# Each set holds a file the run keeps its code and name for and a passing one,
# so default jobs deals them to two processes.
@pytest.mark.parametrize(
    "files, rc, named",
    [
        (["tests/sub/test_bad.py"], 1, "FAILED tests/sub/test_bad.py::test_bad"),
        (["tests/test_slice.py"], 98, "not run here: tests/test_slice.py"),
        (["tests/test_empty.py"], 0, "no test collected from tests/test_empty.py"),
        (["tests/test_mesh.py"], 96, "tests/test_mesh.py skipped, cargo"),
    ],
)
def test_default_jobs_give_the_one_process_runs_verdict(tree, files, rc, named):
    (tree / "tests" / "test_empty.py").write_text("")
    (tree / "tests" / "test_mesh.py").write_text(
        "import pytest\n\n\ndef test_router():\n"
        '    pytest.skip("cargo cannot resolve atomesh\'s dependencies here")\n'
    )
    lst = _changed(tree, *files, "tests/test_ok.py")
    one = _run(tree, COMPASS_CHANGED_FILES=lst, COMPASS_GATE_JOBS="1")
    many = _run(tree, COMPASS_CHANGED_FILES=lst)
    assert "== process 2 of 2" in many.stdout, many.stdout
    assert "== process" not in one.stdout, one.stdout
    for out in (one, many):
        assert out.returncode == rc, out.stdout + out.stderr
    assert named in many.stdout, many.stdout
    assert one.stdout.splitlines()[-1] == many.stdout.splitlines()[-1]


def test_each_process_writes_its_own_junit_and_basetemp(tree, tmp_path):
    lst, ran = _recording(tree)
    junit = tmp_path / "junit.xml"
    out = _run(
        tree,
        f"--junitxml={junit}",
        f"--basetemp={tmp_path / 'bt'}",
        COMPASS_CHANGED_FILES=lst,
        COMPASS_GATE_JOBS="2",
    )
    assert out.returncode == 0, out.stdout + out.stderr
    files = sorted(tmp_path.glob("junit.xml*"))
    assert [f.name for f in files] == ["junit.xml", "junit.xml.shard2"]
    cases = [c.get("name") for f in files for c in ET.parse(f).iter("testcase")]
    assert sorted(cases) == ["test_a", "test_b", "test_c"], cases
    temps = {m.name.split(".")[1]: m.read_text() for m in ran.iterdir()}
    assert len(temps) == 2 and len(set(temps.values())) == 2, temps


@pytest.mark.parametrize(
    "alone, want",
    [
        (["tests/test_a.py"], {"": "bc", ".alone1": "a"}),
        (
            ["tests/sub/test_c.py", "tests/test_a.py"],
            {"": "b", ".alone1": "c", ".alone2": "a"},
        ),
        ([SMOKE], {"": "bc", ".alone1": "a"}),
    ],
    ids=["listed", "two-listed", "smoke"],
)
def test_each_file_run_alone_writes_its_own_junit_and_basetemp(
    tree, tmp_path, alone, want
):
    """`want` holds the tests in each report, by the suffix of its path."""
    lst, ran = _recording(tree)
    if alone == [SMOKE]:
        _gpu(tree)
        (tree / SMOKE).parent.mkdir()
        (tree / RECORDED[0]).rename(tree / SMOKE)
        _changed(tree, SMOKE, *RECORDED[1:])
    else:
        listed = tree / "scripts" / "compass" / "cpu_gate_alone.txt"
        listed.write_text("\n".join(alone) + "\n")
    out = _run(
        tree,
        f"--junitxml={tmp_path / 'own.xml'}",
        f"--basetemp={tmp_path / 'bt'}",
        COMPASS_CHANGED_FILES=lst,
        COMPASS_GATE_JOBS="1",
    )
    assert out.returncode == 0, out.stdout + out.stderr
    got = {
        f.name.removeprefix("own.xml"): "".join(
            sorted(c.get("name")[-1] for c in ET.parse(f).iter("testcase"))
        )
        for f in tmp_path.glob("own.xml*")
    }
    assert got == want
    assert len({m.read_text() for m in ran.iterdir()}) == len(want)


@pytest.mark.parametrize("args", [["--basetemp=bt/"], ["--basetemp", "bt//"]])
def test_a_basetemp_with_a_trailing_slash_holds_no_other_process_s(tree, args):
    lst, _ = _recording(tree)
    (tree / "scripts/compass/cpu_gate_alone.txt").write_text(RECORDED[0] + "\n")
    out = _run(tree, *args, COMPASS_CHANGED_FILES=lst, COMPASS_GATE_JOBS="1")
    assert out.returncode == 0, out.stdout + out.stderr
    assert (tree / "bt.alone1").is_dir() and (tree / "bt").is_dir()


@pytest.mark.parametrize(
    "args, addopts, where",
    [
        (["--junitxml=~/own.xml"], "", "."),
        (["--junit-xml", "$HOME/own.xml"], "", "."),
        (["--junitxml", "own.xml"], "", "."),
        ([], "--junitxml=own.xml", "."),
        ([], "-q --junit-xml '~/own.xml'", "."),
        (["--junitxml=own.xml"], "--junitxml=unused.xml", "."),
        (["--junitxml=$DIR/own.xml"], "", "$HOME"),
    ],
    ids=["tilde", "variable", "space", "addopts", "addopts-tilde", "both", "nested"],
)
def test_a_callers_report_is_written_where_pytest_would_write_it(
    tree, args, addopts, where
):
    """`$DIR` holds the text `$HOME`, which pytest does not expand again."""
    lst, _ = _recording(tree)
    env = {"HOME": str(tree), "DIR": "$HOME", "PYTEST_ADDOPTS": addopts}
    env["COMPASS_GATE_JOBS"] = "2"
    out = _run(tree, *args, COMPASS_CHANGED_FILES=lst, **env)
    assert out.returncode == 0, out.stdout + out.stderr
    files = sorted(tree.rglob("*.xml*"))
    own = tree / where / "own.xml"
    assert files == [own, own.with_suffix(".xml.shard2")], files
    cases = [c.get("name") for f in files for c in ET.parse(f).iter("testcase")]
    assert sorted(cases) == ["test_a", "test_b", "test_c"], cases


@pytest.mark.parametrize("jobs", ["0", "four"])
def test_a_job_count_that_is_not_a_count_is_refused(tree, jobs):
    lst, ran = _recording(tree)
    out = _run(tree, COMPASS_CHANGED_FILES=lst, COMPASS_GATE_JOBS=jobs)
    assert out.returncode == 95, out.stdout + out.stderr
    assert f"COMPASS_GATE_JOBS={jobs} is not a count" in out.stdout.splitlines()[-1]
    assert not list(ran.iterdir())


def test_each_process_has_a_temp_root_of_its_own_outside_pytests_numbering(tree):
    lst, ran = _recording(tree)
    out = _run(tree, COMPASS_CHANGED_FILES=lst)
    assert out.returncode == 0, out.stdout + out.stderr
    temps = [m.read_text() for m in ran.iterdir()]
    assert len(temps) == len(set(temps)) == 3, temps
    assert not any("pytest-of-" in t for t in temps), temps


def test_two_processes_never_run_cargo_in_atom_mesh_at_once(tree, tmp_path):
    mesh = tree / "atom" / "mesh"
    mesh.mkdir(parents=True)
    (mesh / "Cargo.toml").write_text("")
    for name in ("a", "b"):
        test = BUILD.format(name=name, cwd=str(mesh))
        (tree / "tests" / f"test_{name}.py").write_text(test)
    cargo = tmp_path / "bin" / "cargo"
    cargo.parent.mkdir()
    cargo.write_text(TIMED)
    cargo.chmod(0o755)
    lst = _changed(tree, "tests/test_a.py", "tests/test_b.py")
    path = f"{cargo.parent}{os.pathsep}{os.environ['PATH']}"
    out = _run(tree, COMPASS_CHANGED_FILES=lst, PATH=path)
    assert out.returncode == 0 and "== process 2 of 2" in out.stdout, out.stdout
    spans = {}
    for line in cargo.with_suffix(".log").read_text().splitlines():
        at, _, pid = line.split()[:3]
        spans.setdefault(pid, []).append(int(at))
    first, second = sorted(spans.values())
    assert first[1] <= second[0], f"two processes built in atom/mesh at once: {spans}"


MESH_DIR = "atom/mesh"
LOADS = f"{MESH_DIR}/tests/compass_loads_test.rs"
ROUTING = f"{MESH_DIR}/tests/routing_tests.rs"
EXT_PROC = f"{MESH_DIR}/tests/ext_proc_tests.rs"
PROBE = "true metadata --format-version 1"
#: The load-sensitive tests gate_cpu.sh leaves out.
SKIPS = TARGETS[TARGETS.index(" -- ") :]


def _mesh(tree, *changed, metadata=0, test=0, stand_in=CARGO, session=False):
    """Run the gate for `changed` on `tree` with an atom/mesh and a stand-in
    cargo; the run and what the stand-in was called with."""
    for name in (LOADS, ROUTING, EXT_PROC):
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text("")
    cargo = tree.parent / "bin" / "cargo"
    cargo.parent.mkdir()
    cargo.write_text(stand_in.format(metadata=metadata, test=test))
    cargo.chmod(0o755)
    out = _run(
        tree,
        session=session,
        COMPASS_CHANGED_FILES=_changed(tree, *changed),
        PATH=os.pathsep.join(
            [str(cargo.parent), os.path.dirname(sys.executable), os.environ["PATH"]]
        ),
    )
    log = cargo.with_suffix(".log")
    return out, log.read_text().splitlines() if log.exists() else []


@pytest.mark.parametrize(
    "changed, targets",
    [
        ([LOADS], "--test compass_loads_test"),
        ([ROUTING, LOADS], "--test compass_loads_test --test routing_tests"),
        ([f"{MESH_DIR}/src/lib.rs", LOADS], "--tests"),
        ([f"{MESH_DIR}/tests/routing/cache.rs"], "--tests"),
        (
            [f"{MESH_DIR}/tests/gone_test.rs", f"{MESH_DIR}/tests/ext_proc_gone.rs"],
            None,
        ),
        (["atom/x.py"], None),
    ],
    ids=["test", "two-tests", "source-and-test", "test-module", "deleted", "no-mesh"],
)
def test_a_mesh_change_runs_the_cargo_targets_its_paths_name(tree, changed, targets):
    out, log = _mesh(tree, *changed, "tests/test_ok.py")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "1 passed" in out.stdout, out.stdout
    assert log == ([PROBE, f"true test {targets}{SKIPS}"] if targets else []), log


def test_a_failing_cargo_test_ends_the_run_before_pytest(tree):
    out, _ = _mesh(tree, LOADS, "tests/test_ok.py", test=101)
    assert out.returncode == 101, out.stdout + out.stderr
    assert "stand-in output" in out.stdout and "pytest:" not in out.stdout, out.stdout


@pytest.mark.parametrize("gpu", [False, True], ids=["cpu", "gpu"])
def test_a_mesh_change_cargo_cannot_resolve_is_refused(tree, gpu):
    if gpu:
        _gpu(tree)
    out, log = _mesh(tree, LOADS, "tests/test_ok.py", metadata=101)
    assert out.returncode == 96, out.stdout + out.stderr
    assert "nothing was run" in out.stdout.splitlines()[-1], out.stdout
    assert log == [PROBE] and "pytest:" not in out.stdout, out.stdout


@pytest.mark.parametrize("name", [EXT_PROC, f"{MESH_DIR}/src/ext_proc/mod.rs"])
def test_an_ext_proc_change_exits_98_naming_it_after_the_rest_ran(tree, name):
    out, log = _mesh(tree, name, LOADS, "tests/test_ok.py")
    assert out.returncode == 98, out.stdout + out.stderr
    assert log[1:] == [f"true test --test compass_loads_test{SKIPS}"], log
    assert "1 passed" in out.stdout, out.stdout
    assert f"not run here: {name};" in out.stdout.splitlines()[-1], out.stdout


def test_an_ext_proc_change_alone_exits_98_with_no_cargo_run(tree):
    out, log = _mesh(tree, EXT_PROC)
    assert out.returncode == 98 and log == [], out.stdout + out.stderr


#: A test that sends a SIGTERM from the process that writes {report}, once
#: own.xml is there or {polls} polls have passed. The gate leads its session.
SENDS = """import os
import signal
import sys
import time


def test_first():
    pass


def test_sends():
    open(f"ran.{{os.getpid()}}", "x").close()
    if "--junitxml={report}" in sys.argv:
        for _ in range({polls}):
            if os.path.exists("own.xml"):
                break
            time.sleep(0.1)
        time.sleep(1)
        os.{kill}(os.getsid(0), signal.SIGTERM)
        time.sleep(1)
"""


def _stopped(tree, kill, report="own.xml", polls=0, **env):
    """Run two files at once, and after them one that must not start."""
    names = ["tests/test_a.py", "tests/test_b.py", "tests/compile_only/test_c.py"]
    (tree / "tests" / "compile_only").mkdir()
    for name in names[:2]:
        (tree / name).write_text(SENDS.format(kill=kill, report=report, polls=polls))
    (tree / names[2]).write_text("open('started', 'x').close()\n")
    env["COMPASS_CHANGED_FILES"] = _changed(tree, *names)
    out = _run(tree, "--junitxml=own.xml", session=True, **env)
    assert out.returncode == 143, out.stdout + out.stderr
    assert out.stdout.splitlines()[-1].startswith("GATE_TARGETED_RC=143 NOT PASSED")
    assert not (tree / "started").exists(), out.stdout


# The second case's signal finds the gate waiting for process 2, process 1 done.
@pytest.mark.parametrize("report, polls", [("own.xml", 0), ("own.xml.shard2", 600)])
def test_a_sigterm_to_the_gate_alone_leaves_the_callers_reports(tree, report, polls):
    _stopped(tree, "kill", report, polls)
    for name in ("own.xml", "own.xml.shard2"):
        assert len(list(ET.parse(tree / name).iter("testcase"))) == 2, name
    ran = [p.name[len("ran.") :] for p in tree.glob("ran.*")]
    assert len(ran) == 2 and not [p for p in ran if Path("/proc", p).exists()], ran


def test_a_sigterm_to_the_gates_process_group_prints_the_verdict(tree):
    # Process 2's output, printed last, then ends in a line cut short.
    _stopped(tree, "killpg", "own.xml.shard2")


def test_a_stopped_gate_ends_a_process_whose_test_took_the_sigterm(tree):
    names = ["tests/test_a.py", "tests/test_b.py"]  # processes 1 and 2
    stoppable(tree, *names)
    changed = _changed(tree, *names)
    out = _run(tree, session=True, COMPASS_CHANGED_FILES=changed)
    assert_stopped(tree, out, "GATE_TARGETED_RC")


#: Of two processes that each run this, the first to see both up, or to wait 60 s for
#: it, sends the gate's group a SIGTERM. Neither's teardown returns, and an alarm does
#: not interrupt it.
HANGS = """import os, signal, time
from pathlib import Path

import pytest

@pytest.fixture
def hangs():
    signal.signal(signal.SIGALRM, lambda *_: None)
    yield
    Path(f"hung.{os.getpid()}").touch()
    time.sleep(100)

def test_hangs(hangs):
    Path(f"up.{os.getpid()}").touch()
    for _ in range(600):
        if len(list(Path().glob("up.*"))) == 2:
            break
        time.sleep(0.1)
    os.killpg(os.getpgrp(), signal.SIGTERM)
"""
#: A test that terminates each child as soon as it has forked it: before some of them run.
FORKS = """import multiprocessing, signal, time

def test_forks():
    for _ in range(100):
        child = multiprocessing.get_context("fork").Process(target=time.sleep, args=(60,))
        child.start()
        child.terminate()
        child.join()
        assert child.exitcode == -signal.SIGTERM
"""
#: A test whose first fork sends the gate's group a SIGTERM from a callback, where
#: Python drops the exit. It then forks without a pause for 3 s.
DROPS = """import os, signal, time
from pathlib import Path

import pytest

@pytest.fixture
def torn():
    yield
    Path(f"torn.{os.getpid()}").touch()
    time.sleep(2)  # past the gate's next SIGTERM
    Path("torn_down").touch()

def test_drops(torn):
    unsent = [signal.SIGTERM]
    os.register_at_fork(before=lambda: unsent and os.killpg(0, unsent.pop()))
    # A child lives to show a teardown it wrongly starts.
    os.register_at_fork(after_in_child=lambda: signal.signal(signal.SIGTERM, signal.SIG_IGN))
    end = time.time() + 3
    while time.time() < end:
        if os.fork() == 0:
            os._exit(0)
        os.wait()
    Path("ran_on").touch()
"""


def _hooked(tree, text, *names):
    """Write `text` to each of `names`, under the suite's own SIGTERM hook."""
    stoppable(tree, names[0], names[-1])
    for name in names:
        (tree / name).write_text(text)
    return _changed(tree, *names)


def test_a_stopped_gate_ends_a_teardown_that_hangs(tree):
    lst = _hooked(tree, HANGS, "tests/test_a.py", "tests/test_b.py")
    out = _run(tree, session=True, COMPASS_CHANGED_FILES=lst)
    hung = list(tree.glob("hung.*"))
    assert len(hung) == 2, out.stdout
    assert time.time() - min(p.stat().st_mtime for p in hung) < 50, out.stdout
    assert out.returncode == 143, out.stdout + out.stderr
    assert not [p for p in hung if Path("/proc", p.suffix[1:]).exists()], hung


def test_a_forked_child_its_test_terminates_dies_by_the_sigterm(tree):
    lst = _hooked(tree, FORKS, "tests/test_a.py")
    out = _run(tree, COMPASS_CHANGED_FILES=lst)
    assert out.returncode == 0, out.stdout + out.stderr


def test_a_stopped_gate_interrupts_a_test_that_is_forking(tree):
    lst = _hooked(tree, DROPS, "tests/test_a.py")
    out = _run(tree, session=True, COMPASS_CHANGED_FILES=lst)
    assert out.returncode == 143, out.stdout + out.stderr
    assert not (tree / "ran_on").exists(), out.stdout
    assert len(list(tree.glob("torn.*"))) == 1, out.stdout  # not in the child
    assert (tree / "torn_down").exists(), out.stdout


def test_a_sigterm_while_the_gate_lists_the_test_files_prints_the_verdict(tree):
    # A list longer than a pipe holds: `sort` ends only once the gate has read it.
    find = tree / "find"
    find.write_text(
        "#!/bin/sh\nsleep 1\nkill $(ps -o sid= $$)\nprintf '%0100000d\\n' 0\n"
    )
    find.chmod(0o755)
    path = [str(tree), os.path.dirname(sys.executable), os.environ["PATH"]]
    _stopped(tree, "kill", PATH=os.pathsep.join(path))


@pytest.mark.parametrize(
    "when, to",
    [("test", GROUP), ("test", GATE), ("metadata", GATE)],
    ids=["group", "gate", "gate-before-cargo-test"],
)
def test_a_sigterm_while_cargo_runs_prints_the_verdict_and_starts_no_test(
    tree, when, to
):
    (tree / "tests" / "test_ok.py").write_text("open('started', 'x').close()\n")
    stand_in = STOPS.format(when=when, n=1, to=to)
    out, pids = _mesh(tree, LOADS, "tests/test_ok.py", stand_in=stand_in, session=True)
    assert out.returncode == 143, out.stdout + out.stderr
    assert out.stdout.splitlines()[-1].startswith("GATE_TARGETED_RC=143 NOT PASSED")
    assert not (tree / "started").exists(), out.stdout
    assert len(pids) == 1, pids


#: Of the processes that each run this, the one with case 0 sends the gate's group a
#: SIGTERM once 8 are up, or after 60 s. No case ends on its own in time.
WAITS = """import os, signal, time
from pathlib import Path

import pytest

@pytest.mark.parametrize("n", range(16))
def test_waits(n):
    Path(f"up.{n}.{os.getpid()}").touch()
    for _ in range(600):
        if len(list(Path().glob("up.*"))) == 8:
            break
        time.sleep(0.1)
    if n == 0:
        os.killpg(os.getpgrp(), signal.SIGTERM)
    time.sleep(200)
"""


def test_a_sigterm_during_the_compile_only_processes_leaves_none(tree):
    (tree / COMPILED).parent.mkdir()
    lst = _hooked(tree, WAITS, COMPILED)
    out = _run(tree, session=True, COMPASS_CHANGED_FILES=lst)
    assert out.returncode == 143, out.stdout + out.stderr
    up = list(tree.glob("up.*"))
    assert len(up) == 8, up
    assert not [p for p in up if Path("/proc", p.suffix[1:]).exists()], up
