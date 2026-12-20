# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass fit steps` on ATOM: a model directory's config read as ATOM's
`Config` loads it (`model_config`)."""

from compass.pricing.step.fit import steps


def model_config(model: str):
    """The config of the model directory `model` as ATOM's `Config` loads it,
    a MiniMax-M3 text config normalised as ATOM normalises it."""
    from atom.config import _normalize_minimax_m3_text_config, get_hf_config

    config = get_hf_config(model)
    _normalize_minimax_m3_text_config(config)
    return config


def main(argv: list[str]) -> None:
    steps.main(argv, model_config)
