# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The `compass` skill's lessons and its place as the one entry: agents add to
`LESSONS.md` task by task, so each entry's form is held here, and the skills it
routes to say to load it first."""

import re
from collections import Counter
from pathlib import Path

import pytest

SKILLS = Path(__file__).resolve().parents[2] / ".claude" / "skills"
ENTRY = SKILLS / "compass"
LESSONS = (ENTRY / "LESSONS.md").read_text(encoding="utf-8")
FIELDS = ["Routes", "When", "Do", "Why"]
#: The skills `compass` routes to.
ROUTED = ["compass-advice", "compass-calibration", "compass-whatif"]
#: Every page of those skills and the entry, each language's.
PAGES = [
    page
    for name in ["compass", *ROUTED]
    for page in sorted((SKILLS / name).glob("*.md"))
]


def _entries():
    """Each lesson's heading and body."""
    parts = re.split(r"(?m)^### (.*)\n", LESSONS)[1:]
    return list(zip(parts[::2], parts[1::2]))


def test_the_lessons_are_numbered_in_order():
    numbers = [re.match(r"L(\d+)\. \S", title) for title, _ in _entries()]
    assert numbers, "no lesson is read"
    assert [int(n[1]) for n in numbers] == list(range(1, len(numbers) + 1))


@pytest.mark.parametrize("title, body", _entries(), ids=lambda v: v.split(".")[0])
def test_a_lesson_states_its_fields_its_evidence_and_routes_the_skill_has(title, body):
    assert re.findall(r"(?m)^- \*\*(\w+):\*\* \S", body) == FIELDS
    assert re.search(r"Evidence:\s+\[", body), "nothing a reader can check"
    skill = (ENTRY / "SKILL.md").read_text(encoding="utf-8")
    known = set(re.findall(r"(?m)^### (\d+)\. ", skill))
    routes = re.search(r"\*\*Routes:\*\* (.*)", body)[1].split(", ")
    assert set(routes) <= known


def _description(name):
    """`name`'s description: one double-quoted YAML scalar, since a plain one ends
    at a " #" and may hold no ": "."""
    text = (SKILLS / name / "SKILL.md").read_text(encoding="utf-8")
    return re.search(r'(?m)^description: "([^"\\]+)"$', text)[1]


@pytest.mark.parametrize("name", ["compass", *ROUTED])
def test_a_description_is_one_scalar_yaml_reads_whole(name):
    assert _description(name)


@pytest.mark.parametrize("name", ROUTED)
def test_a_skill_the_entry_routes_to_says_to_load_the_entry_first(name):
    assert "load `compass` first" in _description(name)
    text = (SKILLS / name / "SKILL.md").read_text(encoding="utf-8")
    assert "(../compass/SKILL.md)" in text


def test_every_link_of_the_lessons_and_the_entry_resolves():
    for page in ("LESSONS.md", "SKILL.md"):
        text = (ENTRY / page).read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)#]+)", text):
            if not target.startswith("http"):
                assert (ENTRY / target).exists(), (page, target)


def _prose(page):
    """`page`'s text without its fenced blocks, whose # lines are no headings."""
    return re.sub(r"(?ms)^```.*?^```", "", page.read_text(encoding="utf-8"))


def _anchors(page):
    """The anchors GitHub gives `page`'s headings, and those it states itself."""
    text, seen = _prose(page), Counter()
    found = set(re.findall(r'<a id="([^"]+)"', text))
    for title in re.findall(r"(?m)^#{1,6} +(.*?)\s*$", text):
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title)
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        found.add(f"{slug}-{seen[slug]}" if seen[slug] else slug)
        seen[slug] += 1
    return found


@pytest.mark.parametrize("page", PAGES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_section_a_skill_page_links_to_exists(page):
    for target, anchor in re.findall(r"\]\(([^)#\s]*)#([^)\s]+)\)", _prose(page)):
        linked = page.parent / target if target else page
        if not target.startswith("http") and linked.suffix == ".md":
            assert anchor in _anchors(linked), (target, anchor)
