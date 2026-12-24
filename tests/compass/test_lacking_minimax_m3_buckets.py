# SPDX-License-Identifier: MIT
"""A MiniMax-M3 run's prefill token-graph buckets, held to aiter's builder.

`recorded_buckets` reads whether aiter's attention builder records prefill
token graphs for a deployment by restating the builder's `supports_token_graph`
(`lacking._deployment_records`), a property of the built runner that a check
reads before anything is built. Here that property itself answers each
MiniMax-M3 deployment, read in a child declaring a gfx950 device (its module
imports aiter), and the restatement must agree: the buckets at DP 1, none at
DP 2, nor under SP or PCP.

No device: the children declare one.
"""

import inspect
import multiprocessing
import tempfile
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import pytest

from atom.utils import envs
from compass.engines.atom.drive import lacking

ARCH = "gfx950"
LIMIT = 16384


def minimax_m3(dp=1, sp=1, pcp=1):
    """A MiniMax-M3 deployment with its sparse attention, as `recorded_buckets`
    and the builder read it."""
    hf = SimpleNamespace(
        model_type="minimax_m3",
        architectures=["MiniMaxM3ForCausalLM"],
        sparse_attention_config={"index_topk": 2048},
    )
    return SimpleNamespace(
        hf_config=hf,
        enforce_eager=False,
        enable_rapidserve=False,
        enable_dp_attention=dp > 1,
        parallel_config=SimpleNamespace(data_parallel_size=dp),
        max_num_batched_tokens=LIMIT,
        sequence_parallel_size=sp,
        prefill_context_parallel_size=pcp,
    )


def builder_answers(configs) -> tuple[str, list[bool]]:
    """In the child: the builder ATOM picks for MiniMax-M3 on `ARCH`, and its
    own `supports_token_graph` for each config, on a runner holding it whose
    sparse attention the builder's `__init__` found."""
    from atom.utils import get_hf_text_config
    from atom.utils.selector import attn_family, get_attn_backend
    from compass.engines.atom.capture import driverless

    with tempfile.TemporaryDirectory(prefix="compass-test-") as tmpdir:
        driverless.install(tmpdir, ARCH)
        family = attn_family(get_hf_text_config(configs[0].hf_config))
        builder = get_attn_backend(family).get_builder_cls()
        prop = inspect.getattr_static(builder, "supports_token_graph")
        answers = [
            prop.fget(
                SimpleNamespace(
                    _has_sparse_attention=True,
                    model_runner=SimpleNamespace(config=config),
                )
            )
            for config in configs
        ]
        return f"{builder.__module__}.{builder.__qualname__}", answers


DEPLOYMENTS = {
    "dp1": minimax_m3(),
    "dp2": minimax_m3(dp=2),
    "sp2": minimax_m3(sp=2),
    "pcp2": minimax_m3(pcp=2),
}


@pytest.fixture(scope="module")
def answered():
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=spawn) as child:
        builder, answers = child.submit(
            builder_answers, list(DEPLOYMENTS.values())
        ).result(lacking.PROBE_SECONDS)
    return builder, dict(zip(DEPLOYMENTS, answers))


@pytest.mark.parametrize("deployment", list(DEPLOYMENTS))
def test_a_minimax_m3_run_records_the_buckets_aiter_s_builder_records(
    answered, deployment
):
    builder, answers = answered
    assert builder == lacking.AITER_BUILDER

    recorded = lacking.recorded_buckets(DEPLOYMENTS[deployment], ARCH)

    assert bool(recorded) is answers[deployment]
    assert answers[deployment] is (deployment == "dp1")
    if recorded:
        assert recorded == tuple(
            sorted({n for n in envs.ATOM_TOKEN_GRAPH_SIZES if 0 < n <= LIMIT})
        )
