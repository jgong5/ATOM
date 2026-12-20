# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A synthetic dataset in the official MLPerf agentic format, for checks and smokes.

The official one (`OFFICIAL_SHA256`, 613 trajectories) holds 500 Workato
workflow conversations that share one system prompt (127,483 characters) and
62 tools, and 113 DeepSWE coding ones that share a 62-character prompt and one
tool; every conversation starts with a user row, a coding one has no delay on
it; 20,403 client turns (4 to 305 a conversation, median 9, mean 33.3), delays
median 0.165 s, p90 8.1 s, max 29.5 s; 106 conversations end on a tool row.
`synthesize` writes the same shapes at sizes you choose: the shared system
prompts and tools, user, assistant (reasoning and tool calls, or content
before a user row) and tool rows, ``delay_seconds`` from a mixture near the
official quantiles, and some conversations ending on a tool row. Text is
English words drawn from the parity prose (`parity.traffic.WORDS`).
"""

from __future__ import annotations

import json
import random

from compass.engines.atom.parity.traffic import WORDS


def _vocabulary(rng: random.Random) -> list[str]:
    """The parity prose's distinct words: English, which a tokenizer reads
    about as it reads the dataset's text."""
    return sorted({w.strip('.,;:!?"()').lower() for w in WORDS} - {""})


def synthesize(
    path,
    conversations: int = 613,
    workflow_fraction: float = 500 / 613,
    seed: int = 0,
    system_chars: int = 20_000,
    tools: int = 16,
    workflow_turns: tuple[int, int] = (4, 14),
    coding_turns: tuple[int, int] = (8, 40),
    user_chars: int = 600,
    tool_chars: int = 1_500,
    reply_chars: int = 2_000,
    end_on_tool: float = 106 / 613,
) -> dict:
    """Write the dataset to `path`; return its counts."""
    rng = random.Random(seed)
    vocab = _vocabulary(rng)

    def text(chars: int) -> str:
        out, n = [], 0
        target = max(8, int(rng.uniform(0.5, 1.5) * chars))
        while n < target:
            w = rng.choice(vocab)
            out.append(w)
            n += len(w) + 1
        return " ".join(out)

    def delay() -> float:
        if rng.random() < 0.82:
            return round(min(30.0, rng.lognormvariate(-1.8, 1.0)), 3)
        return round(rng.uniform(1.5, 20.0), 3)

    tool_defs = [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": text(240),
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
            },
        }
        for i in range(tools)
    ]
    bash = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                },
            },
        }
    ]
    workflow_system, coding_system = (
        text(system_chars),
        "You are a software engineer. Use bash to solve the task.",
    )
    n_workflow = round(conversations * workflow_fraction)
    rows, client_turns = [], 0
    with open(path, "w") as f:
        f.write(
            json.dumps(
                {"_type": "dataset_metadata", "source": "synthetic", "seed": seed}
            )
            + "\n"
        )
        for k in range(conversations):
            workflow = k < n_workflow
            cid = f"sim-{k:05d}" if workflow else f"repo{k}-task-{k:05d}"
            lo, hi = workflow_turns if workflow else coding_turns
            n_client = rng.randint(lo, hi)
            turn, conv = 1, []
            first = {
                "conversation_id": cid,
                "turn": 1,
                "role": "user",
                "content": text(user_chars),
                "system": workflow_system if workflow else coding_system,
                "tools": tool_defs if workflow else bash,
            }
            if workflow:
                first["delay_seconds"] = delay()
            conv.append(first)
            ends_on_tool = rng.random() < end_on_tool
            for c in range(1, n_client + 1):
                turn += 1
                last_client = c == n_client
                to_user = workflow and not last_client and rng.random() < 0.3
                if last_client and not ends_on_tool:
                    conv.append(
                        {
                            "conversation_id": cid,
                            "turn": turn,
                            "role": "assistant",
                            "content": text(reply_chars // 3),
                            "reasoning_content": text(reply_chars),
                        }
                    )
                    break
                if to_user:
                    conv.append(
                        {
                            "conversation_id": cid,
                            "turn": turn,
                            "role": "assistant",
                            "content": text(reply_chars // 3),
                            "reasoning_content": text(reply_chars // 2),
                        }
                    )
                    turn += 1
                    conv.append(
                        {
                            "conversation_id": cid,
                            "turn": turn,
                            "role": "user",
                            "content": text(user_chars),
                            "delay_seconds": delay(),
                        }
                    )
                    continue
                call_id = f"call_{k}_{turn}"
                conv.append(
                    {
                        "conversation_id": cid,
                        "turn": turn,
                        "role": "assistant",
                        "reasoning_content": text(reply_chars // 2),
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": (
                                        "bash"
                                        if not workflow
                                        else f"tool_{rng.randrange(tools)}"
                                    ),
                                    "arguments": json.dumps({"query": text(80)}),
                                },
                            }
                        ],
                    }
                )
                turn += 1
                conv.append(
                    {
                        "conversation_id": cid,
                        "turn": turn,
                        "role": "tool",
                        "delay_seconds": delay(),
                        "tool_results": [
                            {"tool_call_id": call_id, "content": text(tool_chars)}
                        ],
                    }
                )
                if last_client:
                    break
            client_turns += sum(1 for r in conv if r["role"] in ("user", "tool"))
            f.writelines(json.dumps(r) + "\n" for r in conv)
            rows.append(len(conv))
    return {
        "conversations": conversations,
        "rows": sum(rows),
        "client_turns": client_turns,
    }
