# SPDX-License-Identifier: MIT
"""``client.sh --agentx`` gives aiperf ``--tokenizer-trust-remote-code`` for a
model whose tokenizer runs its repository's code, as Kimi's does: aiperf loads
such a tokenizer only under that flag, and without it a Kimi AgentX client
fails before it sends a request. ``--recipe`` passes it for every model, base
mode for none.

Against the stand-ins ``test_client_sh.py`` puts on ``PATH``; nothing needs a
driver, a server or aiperf.
"""

import json

import pytest
from test_client_sh import GOOD, SIM, _client, _setup

FLAG = "--tokenizer-trust-remote-code"
#: Kimi-K3's and K3.1's tokenizer_config.json, as far as the rule reads it.
KIMI = {
    "auto_map": {"AutoTokenizer": ["tokenization_kimi.TikTokenTokenizer", None]},
    "tokenizer_class": "TikTokenTokenizer",
}
#: MiniMax-M3.1's and DeepSeek-V4.1's: a tokenizer of transformers' own.
OWN = {"tokenizer_class": "PreTrainedTokenizerFast"}


def _argv(tmp_path, mode, config, extra=None) -> tuple[list, list]:
    """The aiperf argv and hashed arguments of ``client.sh`` in `mode` against
    a simulated server, MODEL a directory holding `config` as its
    tokenizer_config.json (none where `config` is None)."""
    out, env = _setup(tmp_path, SIM)
    model = tmp_path / "model"
    model.mkdir()
    if config is not None:
        (model / "tokenizer_config.json").write_text(json.dumps(config))
    env["MODEL"] = str(model)
    if extra is not None:
        env["AIPERF_EXTRA_ARGS"] = extra
    done = _client(out, *mode, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    argv = json.loads((tmp_path / "seen.json").read_text())[0]
    hashed = json.loads((out / "artifacts/workload.json").read_text())["aiperf_args"]
    return argv, hashed


AGENTX = ["--agentx", "--concurrency", "3"]
RECIPE = ["--recipe", "--concurrency", "3"]


@pytest.mark.parametrize(
    "mode, config, count",
    [
        (AGENTX, KIMI, 1),
        (AGENTX, OWN, 0),
        (AGENTX, None, 0),
        (RECIPE, KIMI, 1),
        (RECIPE, OWN, 1),
        (GOOD, KIMI, 0),
    ],
    ids=[
        "agentx-kimi",
        "agentx-own",
        "agentx-none",
        "recipe-kimi",
        "recipe-own",
        "base-kimi",
    ],
)
def test_agentx_trusts_a_tokenizer_that_runs_its_repository_s_code(
    tmp_path, mode, config, count
):
    argv, hashed = _argv(tmp_path, mode, config)

    assert argv.count(FLAG) == count
    # What aiperf is told is hashed into the workload, so a real and a
    # simulated run of the same model hash alike.
    assert hashed.count(FLAG) == count


def test_a_flag_aiperf_extra_args_gives_is_not_given_twice(tmp_path):
    argv, _ = _argv(tmp_path, AGENTX, KIMI, extra=FLAG)

    # aiperf refuses an option given twice; the caller's stands.
    assert argv.count(FLAG) == 1


def test_the_flag_where_aiperf_extra_args_gave_it_leaves_the_workload_as_it_was(
    tmp_path,
):
    (tmp_path / "rule").mkdir()
    (tmp_path / "caller").mkdir()
    _, by_rule = _argv(tmp_path / "rule", AGENTX, KIMI)
    _, by_caller = _argv(tmp_path / "caller", AGENTX, KIMI, extra=FLAG)

    # A Kimi client run that passed the flag itself, before this rule, hashed
    # the same arguments in the same order.
    assert by_rule == by_caller
