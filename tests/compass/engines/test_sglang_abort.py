# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's simulated server ends a running completion at the end of the step
its abort arrives in and gives its KV memory to the one waiting for it."""

import pytest
from test_vllm_abort import abort_a_running_one


def test_an_abort_ends_a_running_completion_and_frees_its_memory(tmp_path):
    pytest.importorskip("sglang")
    abort = "/abort_request", {"rid": "first"}
    flags = ["--max-total-tokens", "2048"]
    end, prefill = abort_a_running_one("sglang", tmp_path, "rid", abort, flags)
    assert end == ("abort", pytest.approx(0.30699151593807217, abs=1e-6))
    assert prefill == pytest.approx(0.31138054512509206, abs=1e-6)
