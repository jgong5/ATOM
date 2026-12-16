# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MLPerf Endpoints v1.0 agentic inference, the client's own code against a simulated ATOM.

    client.sh OUT --mlperf-endpoints DATASET --concurrency C [--trajectories N] ...
    python -m compass.engines.atom.mlperf run OUT DATASET --concurrency C ...

The client is mlcommons/endpoints at ``4b385eb`` (2026-10-26), whose agentic
benchmark the MI455 line scores Kimi-K3 PD and DeepSeek-V4.1-Flash PD with
(wuhuikx/LLM-Booster#953 item 2, the S4, S5 and S8 scenarios). Its own code
runs in the simulation, pinned and checked (`upstream`): the dataset, the
conversation order, the agentic strategy, the session's issue and stop rules,
and the metrics aggregator and report. Compass supplies what the client's
process would take from the machine (`client`): the event loop and its clock
(`clock`), asyncio on the traffic LP's simulated time with ``time`` rebound in
the client's modules that read it; the sample issuer (`traffic`), which hands
each request to the traffic LP in place of the client's HTTP worker pool; and
the event publisher (`records`), which writes the client's records and runs
its aggregator on them. Compass's own choices are what a simulated server
cannot make (`dataset.OslPolicy`, each turn's output length) and the 455
line's methods (`METHODS`).

What the client does, in short:

- the dataset is flat JSON lines, one row per message; a ``user`` or ``tool``
  row is a client turn, sent as the conversation's system prompt, every
  recorded row before it (the recorded assistant replies, not the server's)
  and the row itself; a row's ``delay_seconds`` is waited before it is sent,
  under ``inject_tool_delay``;
- C users (``target_concurrency``) each hold one conversation, one turn in
  flight or waiting its delay; a user whose conversation ends takes the next
  of ``num_trajectories_to_issue`` (a multiple of 613), drawn as a seeded
  permutation of the dataset (``dataloader_random_seed``, 42), every pass a new
  one; a repeat is salted apart by ``[salt: blake2b(repeat)]`` before the
  system prompt and ``[salt: blake2b(conversation)]`` after it;
- performance tracking starts as the phase starts and stops when the first
  user finds no trajectory left; a turn issued before that is in the window
  whenever it ends, and the window's duration runs to the last such turn's
  end; ``stop_issuing_on_first_user_complete`` false (official) keeps the
  other users replaying after it, true stops issuing there;
- ``system_tps`` is the window's output tokens over its duration,
  ``e2e_avg_interactivity`` the same tokens over the sum of each window turn's
  issue-to-end time (none when a window turn failed), ``tps_per_user``
  1000 over the p90 TPOT in ms, a turn's TPOT its time after the first chunk
  over its tokens after it; percentiles are numpy's ``lower``.
"""

#: The official dataset, as MLCommons publishes it.
OFFICIAL_SHA256 = "1beb24c882122df96571cf11b390acbea388944038bc55c78b891475459014ae"
OFFICIAL_TRAJECTORIES = 613
OFFICIAL_URL = (
    "https://endpoints.mlcommons-storage.org/mlperf_agentic_inference_dataset/"
    "mlperf_agentic_inference_dataset.jsonl"
)
#: The client whose code runs (`upstream.COMMIT`).
REFERENCE = "mlcommons/endpoints@4b385eb53cac362e47d3fb14a78a566ebf181e7d"
#: Each official model's sampling and template flags, as the example configs
#: of ``examples/10_Agentic_Inference`` state them, the per-turn OSL mean of
#: the accuracy gate (README, "OSL per-turn mean") and its output cap.
PRESETS = {
    "kimi-k3": {
        "sampling": {"temperature": 1.0, "top_p": 1.0},
        "osl_mean": 472,
        "max_new_tokens": 8192,
    },
    "deepseek-v4.1-flash": {
        # top_k 0 in the config; ATOM and atomesh take -1 for none.
        "sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": -1,
            "chat_template_kwargs": {"thinking": True, "reasoning_effort": "max"},
        },
        "osl_mean": 882,
        "max_new_tokens": 8192,
    },
    "qwen3.6-35b-a3b": {
        "sampling": {
            "temperature": 1.0,
            "top_k": 20,
            "top_p": 0.95,
            "repetition_penalty": 1.0,
            "presence_penalty": 1.5,
            "chat_template_kwargs": {"preserve_thinking": True},
        },
        "osl_mean": 383,
        "max_new_tokens": 8192,
    },
}
#: The 455 line's measuring methods. Each names its points' trajectory budgets
#: one by one, as the runs used them (a formula is no source: S8's c16 ran
#: 1,226, not c x 4,904 / 1,024), its stop flag, its issue cap, whether the
#: client stops once every window turn has ended, its preset and its output
#: lengths.
#:
#: - ``s8``: DeepSeek-V4.1-Flash PD (wuhuikx/LLM-Booster#890, runbook
#:   890#issuecomment-7368552537 sec. 2, D1-D3 on 12-02; D4 on 12-07 from
#:   954#issuecomment-7687145078): the stop flag true and a 600 s issue cap,
#:   whichever binds first; c512, c1024 and c2560 c x 4,904 / 1,024 by the
#:   image's sweep script, c16 2 x 613. OSL: 935 a turn in the 12-02 windows
#:   (890#issuecomment-7379264582), 5% of turns at 8,192 (the aggregated c512
#:   archive, 890#issuecomment-7371895357).
#: - ``f``: Kimi-K3 PD method F (wuhuikx/LLM-Booster#578,
#:   578#issuecomment-7307456759 and -7310739105): the stop flag false, no cap,
#:   the client stopped once every window turn has ended; 1 x 613 at c32 to
#:   c112, 2 x 613 at c192, 6 x 613 at c1024. OSL: the accuracy gate's 472.
METHODS = {
    "s8": {
        "budgets": {16: 1226, 512: 2452, 1024: 4904, 2560: 12260},
        "stop_issuing": True,
        "max_issue_s": 600.0,
        "sigint": False,
        "preset": "deepseek-v4.1-flash",
        "osl": "recorded:935:0.05",
    },
    "f": {
        "budgets": {32: 613, 64: 613, 96: 613, 112: 613, 192: 1226, 1024: 3678},
        "stop_issuing": False,
        "max_issue_s": None,
        "sigint": True,
        "preset": "kimi-k3",
        "osl": "recorded:472",
    },
}
