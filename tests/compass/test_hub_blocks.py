# SPDX-License-Identifier: MIT
"""The Compass hub pages' data rows: `scripts/compass/hub/split.py` takes them
out of a page into JSON files, `build.py` writes the files back, and
`diff_rows.py` lists what an update changed, on two small pages shaped like
LLM-Booster's `index.html` and `internal.html`.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HUB = Path(__file__).resolve().parents[2] / "scripts" / "compass" / "hub"

INDEX = """<!doctype html><html><body><script>
const DATA = {"asof": "2026-12-25", "kpi": ["dpa4", "depa2"], "note": "a <\\/b> c"};
const CURVES = {"models":[{"id":"dsv41","name":"DeepSeek-V4.1-Flash"}],"configs":[{"id":"a","points":[{"c":8,"real":1.5e-05}]}]};
const EN = {"真跑": "Real run"};
const TABS = [{id: 'perf', name: '推理性能'}];
const W = 900, H = [1, 2];
function f() { return W; }
</script></body></html>
"""

# DATA mixes `, ` and `,` between items, as a hand edit leaves it: no
# serialisation reproduces it.
INTERNAL = """<!doctype html><html><body><script>
const DATA = {"models": [{"id": "dsv41", "x": 1.0}],"asof": "2026-12-24"};
const ST = {ok: '10% 以内'};
const CURVES = {"models":[],"configs":[{"id":"a","points":[{"c":8,"real":2.5}]}]};
</script></body></html>
"""

ROW_FILES = {
    "index.DATA.json",
    "index.CURVES.json",
    "index.EN.json",
    "internal.DATA.json",
    "internal.CURVES.json",
}


def run(script, *args):
    return subprocess.run(
        [sys.executable, str(HUB / script), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


def row(page_text, name):
    tag = f"const {name} = "
    return json.JSONDecoder().raw_decode(page_text, page_text.index(tag) + len(tag))[0]


@pytest.fixture
def hub(tmp_path):
    pages, data = tmp_path / "pages", tmp_path / "data"
    pages.mkdir()
    (pages / "index.html").write_text(INDEX, "utf-8")
    (pages / "internal.html").write_text(INTERNAL, "utf-8")
    assert run("split.py", pages, data).returncode == 0
    return pages, data


def test_split_then_build_gives_back_every_byte_but_the_one_row_no_form_reproduces(hub):
    pages, data = hub
    assert {f.name for f in data.iterdir()} == ROW_FILES
    assert (
        json.loads((data / "index.DATA.json").read_text("utf-8"))["note"] == "a </b> c"
    )

    r = run("build.py", data, pages)
    assert r.returncode == 0, r.stderr
    assert (pages / "index.html").read_text("utf-8") == INDEX
    internal = (pages / "internal.html").read_text("utf-8")
    before, after = INTERNAL.split("\n"), internal.split("\n")
    assert [i for i, (a, b) in enumerate(zip(before, after)) if a != b] == [1]
    assert len(before) == len(after)
    assert row(internal, "DATA") == row(INTERNAL, "DATA")

    # The written row is reproducible: a second split and build is a fixed point.
    assert run("split.py", pages, data).returncode == 0
    assert run("build.py", data, pages).returncode == 0
    assert (pages / "internal.html").read_text("utf-8") == internal

    # An update is an edit of the file, and build writes it into its row.
    d = json.loads((data / "index.DATA.json").read_text("utf-8"))
    d["asof"] = "2026-12-26"
    (data / "index.DATA.json").write_text(json.dumps(d, ensure_ascii=False), "utf-8")
    assert run("build.py", data, pages).returncode == 0
    index = (pages / "index.html").read_text("utf-8")
    assert index == INDEX.replace('"asof": "2026-12-25"', '"asof": "2026-12-26"')


@pytest.mark.parametrize(
    "orphan, named",
    [
        ("file", "index.NOPE.json: no data row of that name in its page"),
        ("block", "internal.html CURVES: no file"),
    ],
)
def test_build_refuses_a_file_with_no_row_and_a_row_with_no_file_by_name(
    hub, orphan, named
):
    pages, data = hub
    if orphan == "file":
        (data / "index.NOPE.json").write_text("{}\n", "utf-8")
    else:
        (data / "internal.CURVES.json").unlink()

    r = run("build.py", data, pages)
    assert r.returncode != 0
    assert named in r.stderr
    assert (pages / "index.html").read_text("utf-8") == INDEX
    assert (pages / "internal.html").read_text("utf-8") == INTERNAL


def test_build_writes_neither_page_when_a_file_of_the_second_is_not_json(hub):
    pages, data = hub
    d = json.loads((data / "index.DATA.json").read_text("utf-8"))
    d["asof"] = "2026-12-26"
    (data / "index.DATA.json").write_text(json.dumps(d, ensure_ascii=False), "utf-8")
    (data / "internal.DATA.json").write_text('{"asof": "2026-12-26",}\n', "utf-8")

    r = run("build.py", data, pages)
    assert r.returncode != 0
    assert "JSONDecodeError" in r.stderr
    assert (pages / "index.html").read_text("utf-8") == INDEX
    assert (pages / "internal.html").read_text("utf-8") == INTERNAL


def test_diff_rows_fails_a_changed_path_outside_its_list(hub, tmp_path):
    _, old = hub
    new = tmp_path / "new"
    shutil.copytree(old, new)
    d = json.loads((new / "index.DATA.json").read_text("utf-8"))
    d["asof"] = "2026-12-26"
    (new / "index.DATA.json").write_text(json.dumps(d), "utf-8")
    c = json.loads((new / "internal.CURVES.json").read_text("utf-8"))
    c["configs"][0]["points"][0]["real"] = 2.6
    (new / "internal.CURVES.json").write_text(json.dumps(c), "utf-8")

    r = run(
        "diff_rows.py",
        old,
        new,
        "--allow",
        "index.DATA.asof",
        "internal.CURVES.configs[0]",
    )
    assert r.returncode == 0, r.stdout
    assert "changed      internal.CURVES.configs[0].points[0].real" in r.stdout

    r = run("diff_rows.py", old, new, "--allow", "index.DATA.asof")
    assert r.returncode == 1
    assert "NOT ALLOWED  internal.CURVES.configs[0].points[0].real" in r.stdout

    # A path is under an allowed one only past a `.` or `[`, not by its prefix.
    r = run("diff_rows.py", old, new, "--allow", "index.DATA.as", "internal.CURVES")
    assert r.returncode == 1
    assert "NOT ALLOWED  index.DATA.asof" in r.stdout
