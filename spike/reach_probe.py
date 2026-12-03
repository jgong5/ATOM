# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""#4346's routing probe: each DP rank's own MoE rows' top-k expert ids, per
step and layer, beside the parity step record (`ATOM_COMPASS_PARITY_RECORD`).

A `.pth` line loads it where SPIKE4346_PROBE is set (`reach_cell.sh` writes
the line). `FusedMoE._run_experts` copies the logical ids of the rows its rank
routed, before any placement, into a device buffer: a tensor op, which a
captured graph replays, and a pad row's ids are -1. After each recorded step
`StepRecord.add` reads the buffer (a device sync), resets it, and appends the
step's real rows to dp<r>.ids, int16 [layers, rows, top-k], with a line in
dp<r>.ids.jsonl: the step, the layers, the most rows a layer was handed, the
real rows kept and their byte offset. A pass of more than ROWS rows (a prefill
chunk) keeps no ids.
"""

import importlib.abc
import importlib.util
import json
import sys

LAYERS, ROWS, TOPK = 64, 512, 6
_buf: dict = {}
_files: dict = {}


def _note(layer, topk_ids):
    import torch

    if not _buf:
        # Not an inference tensor: the step hook resets it outside the forward.
        with torch.inference_mode(False):
            dev = topk_ids.device
            _buf["ids"] = torch.full((LAYERS, ROWS, TOPK), -1, dtype=torch.int16, device=dev)
            _buf["rows"] = torch.zeros(LAYERS, dtype=torch.int32, device=dev)
    i, n = layer.layer_id, topk_ids.shape[0]
    _buf["rows"][i].fill_(n)
    if n <= ROWS:
        _buf["ids"][i, :n].copy_(topk_ids[:, :TOPK])


def _moe(m):
    # The module's FusedMoE is a lazy wrapper (`FusedMoEDecoratorForPluginMode`)
    # whose instances are of the class it wraps: patch the class defining it.
    cls = next(c for c in m.FusedMoE.__mro__ if "_run_experts" in vars(c))
    run = cls._run_experts

    def run_(self, hidden_states, topk_weights, topk_ids, *args, **kwargs):
        _note(self, topk_ids)
        return run(self, hidden_states, topk_weights, topk_ids, *args, **kwargs)

    cls._run_experts = run_
    print("[reach_probe] patched FusedMoE._run_experts", file=sys.stderr, flush=True)


def _parity(m):
    add = m.StepRecord.add

    def add_(self, batch, runner, forward=None):
        reply = add(self, batch, runner, forward)
        if _buf and forward is not None:
            import torch

            torch.cuda.synchronize()
            rows = _buf["rows"].tolist()
            handed = max(rows)
            layers = max((i + 1 for i, r in enumerate(rows) if r), default=0)
            kept = handed if handed <= ROWS else 0
            ids = _buf["ids"][:layers, :kept].to("cpu", copy=True).numpy()
            _buf["ids"].fill_(-1)
            _buf["rows"].zero_()
            real = int((ids[0, :, 0] >= 0).sum()) if layers else 0
            if self.path not in _files:
                _files[self.path] = (
                    open(self.path.with_suffix(".ids"), "ab"),
                    open(self.path.with_suffix(".ids.jsonl"), "a"),
                )
            data, index = _files[self.path]
            line = {"step": self.step - 1, "layers": layers, "handed": handed}
            line.update(real=real, off=data.tell())
            data.write(ids[:, :real].tobytes())
            index.write(json.dumps(line) + "\n")
            data.flush()
            index.flush()
        return reply

    m.StepRecord.add = add_
    print("[reach_probe] patched StepRecord.add", file=sys.stderr, flush=True)


_TARGETS = {"atom.model_ops.moe": _moe, "atom.compass.parity": _parity}
_busy: set = set()


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _TARGETS or name in _busy:
            return None
        _busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            _busy.discard(name)
        if spec is None or spec.loader is None:
            return spec
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            _TARGETS[name](module)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Finder())
