# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The `compass` skill's lessons and its place as the one entry: agents add to
`LESSONS.md` task by task, so each entry's form is held here, and the skills it
routes to say to load it first."""

import re
from pathlib import Path

import pytest

SKILLS = Path(__file__).resolve().parents[2] / ".claude" / "skills"
ENTRY = SKILLS / "compass"
LESSONS = (ENTRY / "LESSONS.md").read_text(encoding="utf-8")
FIELDS = ["Routes", "When", "Do", "Why"]
#: The skills `compass` routes to.
ROUTED = ["compass-advice", "compass-calibration", "compass-whatif"]


def _entries():
    """Each lesson's heading and body."""
    parts = re.split(r"(?m)^### (.*)\n", LESSONS)[1:]
    return list(zip(parts[::2], parts[1::2]))


def test_the_lessons_are_numbered_in_order():
    numbers = [re.match(r"L(\d+)\. \S", title) for title, _ in _entries()]
    assert [int(n[1]) for n in numbers] == list(range(1, len(numbers) + 1))


@pytest.mark.parametrize("title, body", _entries(), ids=lambda v: v.split(".")[0])
def test_a_lesson_states_its_four_fields_and_only_routes_the_skill_has(title, body):
    assert re.findall(r"(?m)^- \*\*(\w+):\*\* \S", body) == FIELDS
    skill = (ENTRY / "SKILL.md").read_text(encoding="utf-8")
    known = set(re.findall(r"(?m)^### (\d+)\. ", skill))
    routes = re.search(r"\*\*Routes:\*\* (.*)", body)[1].split(", ")
    assert set(routes) <= known


@pytest.mark.parametrize("name", ROUTED)
def test_a_skill_the_entry_routes_to_says_to_load_the_entry_first(name):
    text = (SKILLS / name / "SKILL.md").read_text(encoding="utf-8")
    description = re.search(r"(?m)^description: (.*)$", text)[1]
    assert "load `compass` first" in description
    assert "(../compass/SKILL.md)" in text


def test_every_link_of_the_lessons_and_the_entry_resolves():
    for page in ("LESSONS.md", "SKILL.md"):
        text = (ENTRY / page).read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)#]+)", text):
            if not target.startswith("http"):
                assert (ENTRY / target).exists(), (page, target)
