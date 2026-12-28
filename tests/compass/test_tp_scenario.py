# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The scenario checks over a simulated run of one engine several ranks wide,
its ranks one engine LP as `test_tp_slice` says.

The cases start the server and skip as `test_vertical_slice`'s do, the
prefill-decode one as `test_pd_slice`'s does, and the PCP one under the step
roofline also needs `ATOM_COMPASS_DSPARK_MODEL`, for DeepSeek-V4-Flash's
tokenizer.
"""

import json
import os
from pathlib import Path

import pytest
import test_dp_slice
from capabilities import ROOFLINE, ROOFLINE_MACHINE, capability
from test_backend_step_roofline_pcp import V4_FLASH
from test_backend_step_roofline_v4 import CONFIG
from test_dp_slice import (  # noqa: F401
    MAX_TOKENS,
    device_classes_put_back,
    run_dp_slice,
)
from test_pd_slice import NEEDS_A_PD_RUN, run_pd
from test_vertical_slice import MAX_TOKENS as ONE_REQUEST
from test_vertical_slice import NEEDS_A_RUN

from compass.engines.atom.detect.scenario import check_run


@pytest.fixture(scope="module")
def tp2(tmp_path_factory):
    root = tmp_path_factory.mktemp("tp2")
    return [run_dp_slice(root / s, s, ["-tp", "2"], dp=1) for s in ("1", "2")]


@NEEDS_A_RUN
@capability("tp_above_1")
def test_a_tp2_engine_meets_every_scenario_check(tp2):
    print(f"\n{tp2[0]['table']}")
    failed = check_run(
        [r["out"] for r in tp2],
        MAX_TOKENS,
        [line for _, line in tp2[0]["events"]],
        {"engine": tp2[0]["out"] / "parity"},
    )
    assert not failed, "\n".join(failed)


#: Each context-parallel width, and the form it runs.
CONTEXT_PARALLEL = {"pcp": ["-pcp", "2"], "dcp": ["-tp", "2", "-dcp", "2"]}


@NEEDS_A_RUN
@pytest.mark.parametrize(
    "width",
    [pytest.param(w, marks=capability(form)) for form, w in CONTEXT_PARALLEL.items()],
)
def test_a_context_parallel_engine_meets_the_run_properties(tmp_path, width):
    runs = [run_dp_slice(tmp_path / s, s, width, dp=1) for s in ("1", "2")]
    failed = check_run([r["out"] for r in runs])
    assert not failed, "\n".join(failed)


@pytest.fixture(scope="module")
def tp2_roofline(tmp_path_factory):
    root = tmp_path_factory.mktemp("tp2_roofline")
    return [
        run_dp_slice(
            root / s, s, ["-tp", "2"], dp=1, machine=ROOFLINE_MACHINE, backend=ROOFLINE
        )
        for s in ("1", "2")
    ]


@NEEDS_A_RUN
@capability("tp_above_1", 1)
def test_a_tp2_engine_meets_every_scenario_check_under_the_step_roofline(
    tp2_roofline,
):
    """The level-0 case's checks but one: the engine's hand-computed
    timeline, `check_run`'s records, which it computes only for a constant
    step stub, from that stub's prefill and decode costs."""
    run = tp2_roofline[0]
    print(f"\n{run['summary']['schedule']['seconds_by_method']}\n{run['table']}")
    failed = check_run(
        [r["out"] for r in tp2_roofline],
        MAX_TOKENS,
        [line for _, line in run["events"]],
    )
    assert not failed, "\n".join(failed)


#: The DSpark run's model directory (`test_spec_scenario`), which holds
#: DeepSeek-V4-Flash's tokenizer.
V4_TOKENIZER = os.environ.get("ATOM_COMPASS_DSPARK_MODEL")


def v4_flash(directory: Path) -> str:
    """A DeepSeek-V4-Flash model directory made in `directory`: its config
    beside its tokenizer; no weight."""
    directory.mkdir()
    config = json.loads(CONFIG.read_text()) | V4_FLASH
    (directory / "config.json").write_text(json.dumps(config))
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (directory / name).symlink_to(Path(V4_TOKENIZER, name))
    return str(directory)


@NEEDS_A_RUN
@pytest.mark.parametrize(
    "width",
    [
        pytest.param(w, marks=capability(form, 1), id=form)
        for form, w in CONTEXT_PARALLEL.items()
    ],
)
def test_a_context_parallel_engine_under_the_step_roofline_meets_the_run_properties(
    tmp_path, monkeypatch, width
):
    """The level-0 case's checks, none of them on step timing. At PCP the
    engine serves DeepSeek-V4-Flash with an fp8 cache, as ATOM's PCP guide
    launches it: the step roofline prices that model's split prefill, and
    refuses the slice model's by name."""
    if width == CONTEXT_PARALLEL["pcp"]:
        if not V4_TOKENIZER:
            pytest.skip(
                "a PCP run needs ATOM_COMPASS_DSPARK_MODEL, for DeepSeek-V4-Flash's "
                "tokenizer"
            )
        monkeypatch.setattr(test_dp_slice, "MODEL", v4_flash(tmp_path / "model"))
        width = [*width, "--kv_cache_dtype", "fp8"]
    runs = [
        run_dp_slice(
            tmp_path / s, s, width, dp=1, machine=ROOFLINE_MACHINE, backend=ROOFLINE
        )
        for s in ("1", "2")
    ]
    print(f"\n{runs[0]['summary']['schedule']['seconds_by_method']}")
    failed = check_run([r["out"] for r in runs])
    assert not failed, "\n".join(failed)


@NEEDS_A_PD_RUN
@capability("tp_above_1")
@capability("pd_1p1d")
def test_a_tp2_prefill_and_decode_meet_every_scenario_check(tmp_path, monkeypatch):
    monkeypatch.setenv("SERVER_ARGS", "-tp 2 --enforce-eager --max-model-len 2048")
    runs = [run_pd(tmp_path / s, s) for s in ("1", "2")]
    parity = runs[0]["out"] / "parity"
    failed = check_run(
        [r["out"] for r in runs],
        [ONE_REQUEST],
        [line for _, line in runs[0]["events"]],
        {"engine-P": parity / "prefill", "engine-D": parity / "decode"},
    )
    assert not failed, "\n".join(failed)
