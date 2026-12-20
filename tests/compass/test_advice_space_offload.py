# SPDX-License-Identifier: MIT
"""A space naming an ``lmcache_offload`` entry, from its blocks to each start:
the entry each candidate holds in `compass advice`'s ``candidates.json``
(`space.expand`), its refusals by name, and each point's `compass run` or
`deploy.sh run` taking that file (`check.serving`)."""

import json

import pytest
from test_advice_space import advise, small

from compass.engines.atom.advice import check
from compass.tools.advice import space

#: The run file's ``lmcache_offload`` entry, by its absolute path.
ENTRY = "/entries/k3.lmcache_offload.json"
#: Each instance's laws, which a point's command takes.
VERDICTS = {
    "law": {s: {"run": [f"{s}.json", f"{s}-host.json"]} for s in ("prefill", "decode")}
}


def a_space(**on) -> dict:
    """`small`'s space, each shape single-node and 2P1D, with and without
    ATOM's in-process LMCache tier; the offloading value's block updated with
    `on`."""
    offloading = {"env": {"ATOM_KV_OFFLOAD": "lmcache"}, "lmcache_offload": ENTRY}
    shapes = {"one": {}, "xpyd": {"deployment": "2p1d"}}
    return small(dimensions={"shape": shapes, "kv": {"off": {}, "on": offloading | on}})


def test_each_start_of_a_candidate_naming_the_entry_takes_that_file(tmp_path):
    written = advise(tmp_path, a_space())

    named = {c["name"]: c.get("lmcache_offload") for c in written["candidates"]}
    assert named == {
        "one-off": None,
        "one-on": ENTRY,
        "xpyd-off": None,
        "xpyd-on": ENTRY,
    }
    candidates = {c["name"]: c for c in written["candidates"]}
    for point in written["points"]:
        candidate = candidates[point["candidate"]]
        command, _ = check.serving(
            written["machine"], candidate, point, VERDICTS, "/s", tmp_path / "at"
        )
        command = list(map(str, command))
        # A single server's own arguments follow "--", a deployment's sides "--prefill".
        single = candidate["deployment"] == "single"
        flags = command[: command.index("--" if single else "--prefill")]
        given = [flags[i + 1] for i, w in enumerate(flags) if w == "--lmcache-offload"]
        assert given == ([ENTRY] if point["candidate"].endswith("-on") else [])


@pytest.mark.parametrize(
    "common, on, named",
    [
        (
            {},
            {"lmcache_offload": "k3.json"},
            "on.lmcache_offload takes its entry file's absolute path",
        ),
        (
            {},
            {"lmcache_offload": 1},
            "on.lmcache_offload takes its entry file's absolute path",
        ),
        (
            {"lmcache_offload": "/a.json"},
            {},
            f"/a.json in common, but lmcache_offload {ENTRY} in dimensions.kv.on",
        ),
        (
            {},
            {"prefill": {"lmcache_offload": ENTRY}},
            "on.prefill: unknown field 'lmcache_offload'",
        ),
    ],
    ids=["relative", "not-a-path", "set-apart", "on-a-side"],
)
def test_an_entry_of_the_wrong_kind_or_set_apart_is_refused_by_name(
    tmp_path, common, on, named
):
    given = a_space(**on)
    given["common"] |= common
    path = tmp_path / "space.json"
    path.write_text(json.dumps(given))

    with pytest.raises(ValueError) as refused:
        space.expand(path)

    assert named in str(refused.value)
