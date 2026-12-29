"""What the launches the walk leaves out of a model cost, in SGLang's step roofline.

    python3 spike/price.py <machine.json>

Builds each model of `MODELS` on the meta device with SGLang's own loader and
Compass's own runner, which refuses a model that holds a layer it does not match,
then prices a prefill and six decodes with the walk's modules, and again with the
launches read by hand added. Needs the SGLang image and Compass's plugins registered; no GPU.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# The public checkpoints' config.json, less the fields that move no kernel.
LONGROPE = [1.0] * 64  # the factors' values move no kernel, their count does
MODELS = {
    "mistralai/Devstral-2-123B-Instruct-2512": {
        "architectures": ["Ministral3ForCausalLM"],
        "model_type": "ministral3",
        "dtype": "bfloat16",
        "head_dim": 128,
        "hidden_size": 12288,
        "intermediate_size": 28672,
        "max_position_embeddings": 262144,
        "num_attention_heads": 96,
        "num_hidden_layers": 88,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {
            "beta_fast": 4.0,
            "beta_slow": 1.0,
            "factor": 64.0,
            "mscale": 1.0,
            "mscale_all_dim": 0.0,
            "original_max_position_embeddings": 4096,
            "llama_4_scaling_beta": 0.0,
            "rope_theta": 1000000.0,
            "rope_type": "yarn",
            "type": "yarn",
        },
        "sliding_window": None,
        "vocab_size": 131072,
        "quantization_config": {
            "activation_scheme": "static",
            "modules_to_not_convert": ["lm_head"],
            "quant_method": "fp8",
            "weight_block_size": None,
        },
    },
    "LGAI-EXAONE/EXAONE-4.0-1.2B": {
        "architectures": ["Exaone4ForCausalLM"],
        "model_type": "exaone4",
        "dtype": "bfloat16",
        "head_dim": 64,
        "hidden_size": 2048,
        "intermediate_size": 4096,
        "layer_types": ["full_attention"] * 30,
        "max_position_embeddings": 65536,
        "num_attention_heads": 32,
        "num_hidden_layers": 30,
        "num_key_value_heads": 8,
        "rope_theta": 1000000.0,
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 16.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
        },
        "sliding_window": None,
        "sliding_window_pattern": None,
        "tie_word_embeddings": True,
        "vocab_size": 102400,
    },
    # Its text layers. Compass's runner refuses the vision tower.
    "mistralai/Ministral-3-8B-Instruct-2512-BF16, text": {
        "architectures": ["Ministral3ForCausalLM"],
        "model_type": "ministral3",
        "dtype": "bfloat16",
        "head_dim": 128,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "max_position_embeddings": 262144,
        "num_attention_heads": 32,
        "num_hidden_layers": 34,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 16.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 16384,
            "llama_4_scaling_beta": 0.1,
            "rope_theta": 1000000.0,
            "rope_type": "yarn",
            "type": "yarn",
        },
        "sliding_window": None,
        "vocab_size": 131072,
    },
    # With the YaRN its model card gives for contexts over 32768 tokens.
    "Qwen/Qwen3-8B, YaRN": {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "attention_bias": False,
        "dtype": "bfloat16",
        "head_dim": 128,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "max_position_embeddings": 131072,
        "num_attention_heads": 32,
        "num_hidden_layers": 36,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 32768,
        },
        "sliding_window": None,
        "tie_word_embeddings": False,
        "vocab_size": 151936,
    },
    "openbmb/MiniCPM4-8B": {
        "architectures": ["MiniCPMForCausalLM"],
        "model_type": "minicpm",
        "auto_map": {"AutoConfig": "configuration_minicpm.MiniCPMConfig"},
        "dtype": "bfloat16",
        "hidden_size": 4096,
        "intermediate_size": 16384,
        "max_position_embeddings": 32768,
        "num_attention_heads": 32,
        "num_hidden_layers": 32,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-06,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "rope_type": "longrope",
            "long_factor": LONGROPE,
            "short_factor": LONGROPE,
            "original_max_position_embeddings": 32768,
        },
        "scale_emb": 12,
        "scale_depth": 1.4,
        "dim_model_base": 256,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 2,
        "vocab_size": 73448,
    },
    # All its layers are attention, and it has no experts.
    "ibm-granite/granite-4.0-micro": {
        "architectures": ["GraniteMoeHybridForCausalLM"],
        "model_type": "granitemoehybrid",
        "dtype": "bfloat16",
        "attention_multiplier": 0.015625,
        "embedding_multiplier": 12,
        "hidden_size": 2560,
        "intermediate_size": 8192,
        "layer_types": ["attention"] * 40,
        "logits_scaling": 10,
        "mamba_d_head": 40,  # the config class checks these two, mamba layer or not
        "mamba_n_heads": 128,
        "max_position_embeddings": 131072,
        "normalization_function": "rmsnorm",
        "num_attention_heads": 40,
        "num_experts_per_tok": 0,
        "num_hidden_layers": 40,
        "num_key_value_heads": 8,
        "num_local_experts": 0,
        "position_embedding_type": "rope",
        "residual_multiplier": 0.22,
        "rms_norm_eps": 1e-05,
        "rope_theta": 10000000,
        "shared_intermediate_size": 8192,
        "tie_word_embeddings": True,
        "vocab_size": 100352,
    },
    # SGLang's own attention over latents, with every copy its `forward` makes.
    "openbmb/MiniCPM3-4B": {
        "architectures": ["MiniCPM3ForCausalLM"],
        "model_type": "minicpm3",
        "auto_map": {"AutoConfig": "configuration_minicpm.MiniCPM3Config"},
        "dtype": "bfloat16",
        "head_dim": 96,
        "hidden_size": 2560,
        "intermediate_size": 6400,
        "kv_lora_rank": 256,
        "max_position_embeddings": 32768,
        "num_attention_heads": 40,
        "num_hidden_layers": 62,
        "num_key_value_heads": 40,
        "q_lora_rank": 768,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 32,
        "rms_norm_eps": 1e-05,
        "rope_scaling": {
            "rope_type": "longrope",
            "long_factor": LONGROPE[:16],
            "short_factor": LONGROPE[:16],
            "original_max_position_embeddings": 32768,
        },
        "scale_emb": 12,
        "scale_depth": 1.4,
        "dim_model_base": 256,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": None,
        "tie_word_embeddings": False,
        "v_head_dim": 64,
        "vocab_size": 73448,
    },
}

DEVSTRAL, _, MINISTRAL, *_ = MODELS.values()
fp8 = {"quantization_config": DEVSTRAL["quantization_config"]}
MODELS["mistralai/Ministral-3-8B-Instruct-2512, text"] = MINISTRAL | fp8

MINICPM = """from transformers import PreTrainedConfig

class MiniCPMConfig(PreTrainedConfig):
    model_type = "minicpm"

class MiniCPM3Config(PreTrainedConfig):
    model_type = "minicpm3"
"""


def missed(name, q, k) -> list[tuple[int, ...]]:
    """The bf16 elements a token that each launch the walk leaves out of one layer
    reads and writes, `q` and `k` wide; () for a launch over one value a token."""
    if "stral" in name:  # div, floor, 1 +, log, beta *, 1 +, to; then q * scale
        return [()] * 7 + [(q, q)]
    if "MiniCPM3" in name:  # past the two joins the walk charges a floor each: Q's rope
        # part copied out and back, V's latent, K's rope part back, and the output's heads
        return [(1280, 1280)] * 2 + [(256, 256), (32, 32), (2560, 2560)]
    if "granite" in name:  # each half's output scaled, then added to the residual
        return [(q, q), (2 * q, q)] * 2  # its heads are as wide as the hidden state
    if "EXAONE" in name or "Qwen3" in name:  # `_reshape_for_qk_norm` of each
        return [(q, q), (k, k)]
    return [(q, 2 * q), (k, 2 * k), (2 * q, q), (2 * k, k)]  # to fp32 and back


def price(name, directory):
    from types import SimpleNamespace

    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.distributed import bootstrap
    from sglang.srt.runtime_context import SpawnRanks, publish
    from sglang.srt.server_args import prepare_server_args

    from compass.core import runtime
    from compass.cost.shape import BatchView, RequestShape
    from compass.cost.work import Module
    from compass.engines.sglang.runner import Runner

    args = prepare_server_args(
        ["--model-path", directory, "--skip-tokenizer-init", "--trust-remote-code"]
    )
    publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    runtime.install(SimpleNamespace(now=0.0, read_clock=lambda: 0.0))
    config = ModelConfig.from_server_args(args)
    bootstrap.init_parallel_runtime(server_args=args, device="cpu", dist_port=0)
    bootstrap.init_layer_runtime(model_config=config)
    runner = Runner(config, 0.75, 0, nccl_port=0, server_args=args)

    heads = config.num_attention_heads, config.get_num_kv_heads(1)
    q, k = (n * config.head_dim for n in heads)
    a_layer = missed(name, q, k)
    added = [
        Module(f"missed.{layer}.{i}", "launch", dims, layer=layer)
        for layer in range(config.num_hidden_layers)
        for i, dims in enumerate(a_layer)
    ]
    after = runner._backend(runner.modules + added)
    steps = {"prefill of 8192": BatchView((RequestShape(8192, 8192, False),))}
    for n, at in (1, 512), (1, 8192), (8, 8192), (32, 512), (32, 8192), (128, 2048):
        steps[f"decode of {n} at {at}"] = BatchView((RequestShape(1, at, True),) * n)
    for step, view in steps.items():
        a, b = (x.price(view).seconds * 1e3 for x in (runner.backend, after))
        cost = f"{a:.3f} -> {b:.3f} ms, {100 * (b / a - 1):+.2f}%"
        print(f"RESULT {name}: {len(a_layer)} a layer, {step}: {cost}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        price(*sys.argv[1:])
        sys.exit()
    machine = json.loads(Path(sys.argv[1]).read_text())
    run = {"engine": "sglang", "bound_s": 600.0, "step_roofline": True}
    for name, config in MODELS.items():
        with tempfile.TemporaryDirectory() as d:
            # Transformers has no class for these two configs; the checkpoints bring theirs.
            Path(d, "configuration_minicpm.py").write_text(MINICPM)
            Path(d, "config.json").write_text(json.dumps(config))
            Path(d, "run.json").write_text(json.dumps(run | {"machine": machine}))
            env = os.environ | {"ATOM_COMPASS_RUN": f"{d}/run.json"}
            subprocess.run([sys.executable, __file__, name, d], env=env, check=True)
