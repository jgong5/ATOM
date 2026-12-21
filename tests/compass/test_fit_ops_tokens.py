# SPDX-License-Identifier: MIT
"""A fit names its measured points by store token, and finds them all from one
listing of their kind's folder: `fit ops` its op measurements, `fit steps` its
replayed step measurements. A token that names no entry, or two, refuses as
`ArtifactStore.key_from_token` refuses it.

The op points come from `test_fit_ops.py`'s `measure ops` directories, the
replays from `test_backend_step_grid_fit.py`'s grid fit.
"""

import json
import pathlib
import shutil

import pytest
from test_artifact_store import clean_checkout, publish_price  # noqa: F401  autouse
from test_backend_step_grid_fit import (
    clients,
    fitted,
    mixed,
    nodes,
    replayed,
    run,  # noqa: F401  fixture
)
from test_backend_step_grid_fit import measured as measured_step
from test_backend_step_grid_fit import record as grid_record
from test_fit_ops import _fit, _point, measured  # noqa: F401  fixture
from test_fit_steps import planted_roots  # noqa: F401  autouse

from atom.compass.artifacts import ArtifactRefusal, ArtifactStore, Kind
from compass.cost.artifacts.publishing import op_points


def listings(monkeypatch, folder) -> list:
    """Each listing of `folder` from now on."""
    seen, iterdir = [], pathlib.Path.iterdir

    def listed(self):
        if self == folder:
            seen.append(self)
        return iterdir(self)

    monkeypatch.setattr(pathlib.Path, "iterdir", listed)
    return seen


def test_fit_ops_lists_the_measurement_folder_once_for_all_its_points(
    measured, tmp_path, monkeypatch  # noqa: F811
):
    rounds = [[_point(b, 10.0 + b) for b in (2, 4, 8)]]
    rounds += [[_point(b, 10.0 + b) for b in (16, 32)]]
    d, _ = measured("plan", rounds, plan=True)
    store = tmp_path / "store"
    seen = listings(monkeypatch, store / Kind.OP_MEASUREMENT.value)

    got = _fit(tmp_path / "fit", store, d)

    assert len(seen) == 1
    (family,) = got["params"]["families"].values()
    assert sorted(p[0][0] for p in family["points"]) == [2, 4, 8, 16, 32]


@pytest.mark.parametrize("entries", [0, 2])
def test_a_point_whose_token_names_no_one_entry_refuses_naming_the_entries(
    measured, tmp_path, entries  # noqa: F811
):
    d, _ = measured("m", [_point(2, 10.0), _point(8, 16.0)])
    store = ArtifactStore(str(tmp_path / "store"))
    token = json.loads((d / "ops.jsonl").read_text().splitlines()[1])["token"]
    place = store.directory_for(store.key_from_token(Kind.OP_MEASUREMENT, token))
    copy = place.with_name(f"copied-{token}")
    if entries:
        shutil.copytree(place, copy)
    else:
        shutil.rmtree(place)

    with pytest.raises(ArtifactRefusal) as refused:
        op_points(store, [d])
    named = f"{entries} op_measurement entries in {store.root} end in {token!r}"
    assert str(refused.value).startswith(f"[resolution] {named}")
    assert (copy.name in str(refused.value)) == bool(entries)


def test_a_token_s_last_characters_name_the_entry_they_end_and_refuse(tmp_path):
    """A token's tail is no token: the entry it ends is found, and refuses
    restating its own."""
    store = ArtifactStore(tmp_path)
    key = publish_price(store, 1)
    tail = key.token()[-6:]

    with pytest.raises(ArtifactRefusal) as refused:
        store.key_from_token(Kind.PRICE_LIST, tail)
    assert f"ends in {tail!r} and restates {key}" in str(refused.value)


def test_fit_steps_lists_the_measurement_folder_once_for_all_its_replays(
    tmp_path, run, monkeypatch  # noqa: F811
):
    g = grid_record(tmp_path, run, nodes() + mixed(seed=2), name="grid")
    for line in nodes():
        measured_step(tmp_path, run, line)
    replays = replayed(tmp_path, run, mixed())
    seen = listings(monkeypatch, tmp_path / "store" / Kind.STEP_MEASUREMENT.value)

    fitted(tmp_path, *replays, *clients(g), grid="grid")

    assert len(seen) == 1
