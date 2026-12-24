# SPDX-License-Identifier: MIT
"""A key computed from a config ATOM has not built is the one its runner
computes once built. `ModelRunner.__init__` remaps the quantization config's
layer names to the model's modules before it builds, which moves the config's
hash wherever its checkpoint names a layer the model packs or renames.
`compass run --check`, `compass measure steps` and a server's frontend key the
config unbuilt; `compass measure memory` and a record key it in the worker.

The worker's remap runs here in a process that declares a device, since the
model class's module imports aiter.

A model whose config class is its checkpoint's own code keys alike once the
check's tokenizer load runs that code again, giving the class a new object.

ATOM builds a serial MTP drafter after the target, from the target's quant
config, and `DeepSeekMTP` appends an exclude to it in place where the
checkpoint ships no scale for its entry projection; each runner Compass builds
pins the key's quantization before that.

No device: aiter's arch probe answers a declared arch.
"""

import contextlib
import copy
import json
import pathlib
import sys
import tempfile
import types
from types import SimpleNamespace

import pytest
import torch
from on_arch_apart import handed_on
from test_backend_step_roofline_dsa import GLM53, MTP3
from test_key_index_cache_dtype import served
from test_memory_readings import DOCUMENT, publish_readings
from test_run_modules_minimax_m3 import M3, MXFP4
from tokenizers import Tokenizer, models

from compass.cost.spec import MachineSpec
from compass.engines.atom.bench.ops import _child
from compass.engines.atom.drive.run import _config
from compass.engines.atom.run import memory
from compass.engines.atom.run.step_grid import keyed, quantization

QWEN35 = pathlib.Path(__file__).with_name("qwen3_5_35b_a3b_fp8_config.json")
#: Kimi-K2.5-MXFP4's config.json, its excludes cut to the text model's first
#: layer and the projector: its model class holds its packed modules in a
#: property, which its text model type replaces in the remap.
KIMI_K25 = pathlib.Path(__file__).with_name("kimi_k2_5_mxfp4_config.json")
#: MiniMax-M3's published MXFP4 checkpoint as ATOM serves it, cut as
#: test_run_modules_minimax_m3 cuts it: the VL architecture, whose excludes
#: name the text model under ``language_model.`` and its projections unpacked,
#: as the checkpoint's first ones do.
M3_VL = {
    **M3,
    "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
    "quantization_config": {
        **MXFP4,
        "exclude": ["language_model.lm_head"]
        + [
            f"language_model.model.layers.0.{name}"
            for name in (
                "mlp.gate_proj",
                "mlp.up_proj",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
            )
        ],
    },
}
#: MiniMax-M3's config module as its checkpoint ships it, cut to the class its
#: config.json's ``auto_map`` names, its text model a Mixtral config.
REMOTE_M3 = """\
from transformers import MixtralConfig, PretrainedConfig


class MiniMaxM3VLConfig(PretrainedConfig):
    model_type = "minimax_m3_vl"

    def __init__(self, text_config=None, **kwargs):
        self.text_config = MixtralConfig(**(text_config or {}))
        super().__init__(**kwargs)
"""


def as_its_runner(quant, hf_config):
    """`quant` with its layer names remapped as `ModelRunner.__init__` remaps
    them before it builds the model class `hf_config` names."""
    from compass.engines.atom.capture import driverless

    with tempfile.TemporaryDirectory() as tmpdir:
        driverless.install(tmpdir, "gfx950")
        from atom.models.registry import support_model_arch_dict
        from atom.utils import resolve_obj_by_qualname

        model_class = resolve_obj_by_qualname(
            support_model_arch_dict[hf_config.architectures[0]]
        )
        quant.remap_layer_name(
            hf_config,
            packed_modules_mapping=getattr(model_class, "packed_modules_mapping", {}),
            quant_exclude_name_mapping=getattr(
                model_class, "quant_exclude_name_mapping", {}
            ),
        )
    return quant


def built(config):
    """`config` as its runner holds it once remapped, built in its own process."""
    held = copy.copy(config)
    held.quant_config = _child(as_its_runner, config.quant_config, config.hf_config)
    return held


@pytest.fixture(params=["MiniMax-M3", "Qwen3.5", "Kimi-K2.5"])
def unbuilt(request, tmp_path, monkeypatch):
    """A TP4 server's config of MiniMax-M3's MXFP4 checkpoint, Qwen3.5-35B-A3B's
    FP8 one or Kimi-K2.5's MXFP4 one, as `compass run` resolves it, unbuilt."""
    model = {"Qwen3.5": QWEN35, "Kimi-K2.5": KIMI_K25}.get(request.param)
    if model is None:
        model = tmp_path / "m3.json"
        model.write_text(json.dumps(M3_VL))
    return served(tmp_path, monkeypatch, "gfx950", model, "-tp", "4")


def test_readings_the_worker_keys_load_for_the_unbuilt_config(
    unbuilt, tmp_path, request
):
    # MiniMax-M3's build imports upstream's blockscale quantization, in a child
    # this process spawns.
    if handed_on(request, "gfx950"):
        return
    worker = built(unbuilt)
    publish_readings(tmp_path / "store", worker)
    machine = MachineSpec.from_mapping(json.loads(json.dumps(DOCUMENT)))

    memory.load(str(tmp_path / "store"), unbuilt, machine, 0)
    assert keyed(unbuilt) == keyed(worker)
    hashes = (unbuilt.quant_config.compute_hash(), worker.quant_config.compute_hash())
    assert hashes[0] != hashes[1]


def test_a_config_its_runner_remapped_keys_without_a_second_remap(
    tmp_path, monkeypatch
):
    # Qwen3.5's remap renames a remapped name again: ``in_proj_ba`` holds
    # ``.in_proj_b``, which it packs into ``in_proj_ba``.
    unbuilt = served(tmp_path, monkeypatch, "gfx950", QWEN35, "-tp", "4")
    once = built(unbuilt)
    twice = built(once)
    assert once.quant_config.compute_hash() != twice.quant_config.compute_hash()

    assert keyed(once) == keyed(unbuilt)


def keyed_across_its_tokenizer(model: str) -> tuple:
    """`keyed` of the config `compass run --check` builds for a TP4 server of
    `model`, before and after the check loads its tokenizer, and whether that
    load gave the config's class a new object in its module."""
    from atom.model_engine.llm_engine import load_tokenizer
    from compass.engines.atom.drive.run import _config

    config = _config(["--model", model, "--trust-remote-code", "-tp", "4"], "gfx950")
    before = keyed(config)
    load_tokenizer(model, True)
    held = type(config.hf_config)
    moved = getattr(sys.modules[held.__module__], held.__qualname__) is not held
    return before, keyed(config), moved


def test_a_remote_code_config_keys_alike_once_its_tokenizer_runs_its_module_again(
    tmp_path, monkeypatch
):
    model = tmp_path / "MiniMax-M3"
    model.mkdir()
    vl = {k: M3_VL[k] for k in ("architectures", "quantization_config")}
    vl |= {"model_type": "minimax_m3_vl", "text_config": M3}
    vl["auto_map"] = {"AutoConfig": "configuration_minimax_m3_vl.MiniMaxM3VLConfig"}
    (model / "config.json").write_text(json.dumps(vl))
    (model / "configuration_minimax_m3_vl.py").write_text(REMOTE_M3)
    vocab = models.WordLevel({"[UNK]": 0, "a": 1}, unk_token="[UNK]")
    Tokenizer(vocab).save(str(model / "tokenizer.json"))
    fast = {"tokenizer_class": "PreTrainedTokenizerFast"}
    (model / "tokenizer_config.json").write_text(json.dumps(fast))
    # A process of its own, as the check is: transformers places its module
    # cache as it imports, and the model's config module is written there.
    monkeypatch.setenv("HF_MODULES_CACHE", str(tmp_path / "modules"))
    # The child starts from this process's sys.path, which holds this process's
    # module cache once a check has run here: its `transformers_modules` would
    # hide the child's.
    cached = [p for p in sys.path if pathlib.Path(p, "transformers_modules").is_dir()]
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p not in cached])

    before, after, moved = _child(keyed_across_its_tokenizer, str(model))

    assert moved
    assert after == before


#: GLM-5.3-MXFP4's checkpoint config as ATOM reads it, its excludes cut to
#: their kinds: no shard holds ``eh_proj.weight_scale``.
GLM53_MXFP4 = GLM53 | {
    "quantization_config": MXFP4
    | {
        "exclude": [
            "lm_head",
            "*.mlp.gate",
            "*.self_attn.indexer.weights_proj",
            "model.layers.78.eh_proj",
        ]
    }
}


def drafted_on_its_walk(atom_args) -> tuple:
    """`keyed` of the config ATOM's arguments `atom_args` resolve, its target
    built as `--check` walks it (`run.modules._build`), then once
    `run.modules.drafter` built its drafter on it, as ATOM builds it from the
    target's config; and the excludes the drafter added to the quant config."""
    from compass.engines.atom.drive import runfile
    from compass.engines.atom.run.modules import _build, drafter

    engine, kept = runfile._engine_args(atom_args), runfile.engine_only(atom_args)
    with tempfile.TemporaryDirectory() as tmpdir:
        tp = engine.tensor_parallel_size
        config, _ = _build(engine.model, tp, kept, "gfx950", tmpdir)
        held, built = list(config.quant_config.exclude_layers), keyed(config)
        drafter(config)
    added = [e for e in config.quant_config.exclude_layers if e not in held]
    return built, keyed(config), added


def test_glm_5_3_at_tp4_dcp4_keys_its_unbuilt_quantization_once_its_drafter_built(
    tmp_path,
):
    model = tmp_path / "GLM-5.3-MXFP4"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(GLM53_MXFP4))
    args = ["--model", str(model), "-tp", "4", "--decode-context-parallel-size", "4"]
    args += MTP3

    built, drafted, added = _child(drafted_on_its_walk, args)

    assert added == ["*.eh_proj"]
    assert drafted == built
    assert drafted["quantization"] == keyed(_config(args, "gfx950"))["quantization"]


class Quant:
    """A quant config its runner remapped, as `quantization` reads it."""

    def __init__(self):
        self.exclude_layers = ["lm_head"]

    def compute_hash(self) -> str:
        return ",".join(self.exclude_layers)


class Target(torch.nn.Module):
    def __init__(self, config):
        super().__init__()


class Drafting:
    """ATOM's runner as far as its key goes: it builds the target, then its
    serial MTP drafter, which appends an exclude to the target's quant config
    in place, as `DeepSeekMTP` does."""

    def __init__(self, rank, config):
        self.config = config
        self.model = self._build_and_load_model(config, Target, None)
        config.quant_config.exclude_layers.append("*.eh_proj")

    def _build_and_load_model(self, config, model_class, device):
        return model_class(config)


def built_by(runner: str) -> tuple:
    """The quantization a config keys unbuilt, once `runner` built it over
    `Drafting` in place of ATOM's runner, and the hash its quant config holds
    then."""
    from compass.engines.atom.runner import overrides

    overrides.drafts_on_meta = lambda: None  # the stand-in drafts itself
    spec = SimpleNamespace(synthetic_acceptance_rates=[1.0])
    config = SimpleNamespace(speculative_config=spec, quant_config=Quant())
    unbuilt = quantization(config)
    atom = types.ModuleType("atom.model_engine.model_runner")
    atom.ModelRunner = atom.RapidServeModelRunner = Drafting
    atom.DeviceMemoryReadings = tuple
    sys.modules[atom.__name__] = atom
    if runner == "capture":
        from compass.engines.atom.capture import forward

        forward._build_runner(config, contextlib.nullcontext())
    else:
        from compass.engines.atom.drive import memory_runner
        from compass.engines.atom.parity import runner as recording

        memory_runner._allocated = lambda which: 0  # no device
        cls = {
            "simulated": type(
                "Simulated", (overrides.NonAllocatingRunner, Drafting), {}
            ),
            "recording": recording.RecordingModelRunner,
            "memory": memory_runner.MemoryReadingModelRunner,
        }[runner]
        Drafting.__init__(cls.__new__(cls), 0, config)
    return unbuilt, quantization(config), config.quant_config.compute_hash()


@pytest.mark.parametrize("runner", ["simulated", "recording", "memory", "capture"])
def test_each_runner_keys_the_quantization_its_target_build_left(runner):
    unbuilt, built, held = _child(built_by, runner)

    assert held == "lm_head,*.eh_proj"
    assert built == unbuilt
