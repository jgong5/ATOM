# SPDX-License-Identifier: MIT
"""Opt-in: a simulated prefill-decode run of Qwen3.8-Flash-Next prices the
transfer ATOM refuses, its blocks and then its state image
(COMPASS_SIM_STATE_PD=qwen4_exp, CELLB_SIM_DESIGN).

ATOM's `Qwen4ExpBackend.validate_config` refuses any ``kv_transfer_config``
("Qwen KV transfer/offload requires QSA side caches and PLE state"), and the
simulated build runs it, so a simulated Qwen3.8 P/D instance refuses as ATOM
does. That stays the default: with the switch off, or on any connector but the
simulated one alone, the check and its refusal are ATOM's. With it on and the
`compass` connector, ATOM's check runs on a view of the config with no
transfer config, every other refusal still its own, and the transfer moves the
state image after the blocks, as Kimi-K3's KDA slots do: one unit of each slot
region ATOM's `get_kv_transfer_tensors` publishes (``regions``), or the GDN
state slot as Kimi's is priced plus the PLE entry (``slot``).

Qwen3.8-Flash-Next's state geometry is its config's
(`qwen3_8_flash_next_config.json`, the config.json of
/share_nfs/models/Qwen/Qwen3.8-Flash-Next-FP8 byte for byte): ATOM's own
`allocate_per_req_cache` allocates a builder's per-request caches on meta and
ATOM's `get_kv_transfer_tensors` states their regions, so the image priced is
the regions' sum, not a formula of compass's. (A driverless build, as Kimi-K3's
slot test makes, stops at the PLE table's post-load scale check under fake
tensors.)
"""

import json
import pathlib
import subprocess
import sys

import pytest
import torch
from test_pd_planned_block import _connector, served  # noqa: F401

from atom.compass import run as compass_run

CONFIG = pathlib.Path(__file__).with_name("qwen3_8_flash_next_config.json")
REFUSAL = "Qwen KV transfer/offload requires QSA side caches and PLE state"
COMPASS = {"kv_connector": "compass", "kv_role": "kv_producer"}


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, None),
        ({"COMPASS_SIM_STATE_PD": "qwen4_exp"}, ("qwen4_exp", "regions")),
        (
            {"COMPASS_SIM_STATE_PD": "qwen4_exp", "COMPASS_SIM_STATE_PD_IMAGE": "slot"},
            ("qwen4_exp", "slot"),
        ),
        ({"COMPASS_SIM_STATE_PD_IMAGE": "slot"}, None),
    ],
)
def test_the_switch_reads_a_model_and_an_image(monkeypatch, env, expected):
    for name in (compass_run.STATE_PD, compass_run.STATE_PD_IMAGE):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert compass_run.state_pd() == expected
    entry = compass_run.hypothetical_transfer()
    assert (entry is None) == (expected is None)
    if entry:
        assert (entry["model"], entry["image"]) == expected
        assert "no real record" in entry["why"]


@pytest.mark.parametrize(
    "env",
    [
        {"COMPASS_SIM_STATE_PD": "kimi"},
        {"COMPASS_SIM_STATE_PD": "qwen4_exp", "COMPASS_SIM_STATE_PD_IMAGE": "pages"},
    ],
)
def test_a_misspelled_switch_refuses(monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="not one of"):
        compass_run.state_pd()


#: ATOM's check, inside and outside `qwen_pd_admitted`, on configs that differ
#: from a valid Qwen3.8 one in a single field; a line per case:
#: `<case> <inside> <after>`, each "ok" or the refusal's first words.
CHECKS = """
import json, os, sys
from types import SimpleNamespace
from atom.compass.drive.on_arch import declare
declare("gfx950")
import atom.models.qwen4_exp  # noqa: F401  the model module a Qwen build has loaded
from atom.compass.runner import overrides
from atom.model_ops.attentions.qwen4_exp_attn import Qwen4ExpBackend

hf = SimpleNamespace(ple_layer_ids=[2], indexer_compress_ratio=4)


def config(**more):
    fields = dict(
        speculative_config=SimpleNamespace(method="mtp"), enable_dp_attention=False,
        prefill_context_parallel_size=1, decode_context_parallel_size=1,
        enable_tbo=False, enable_tbo_decode=False, kv_transfer_config={},
        hf_config=hf, kv_cache_dtype="fp8", index_cache_dtype="bf16",
        kv_cache_block_size=64,
    )
    return SimpleNamespace(**(fields | more))


def check(cfg):
    try:
        Qwen4ExpBackend.validate_config(cfg)
        return "ok"
    except ValueError as refused:
        return "_".join(str(refused).split()[:3])


compass = {"kv_connector": "compass", "kv_role": "kv_producer"}
cases = {
    "none": config(),
    "compass_P": config(kv_transfer_config=compass),
    "compass_D": config(kv_transfer_config=compass | {"kv_role": "kv_consumer"}),
    "compass_tbo": config(kv_transfer_config=compass, enable_tbo=True),
    "compass_dpa": config(kv_transfer_config=compass, enable_dp_attention=True),
    "compass_eagle": config(kv_transfer_config=compass,
                            speculative_config=SimpleNamespace(method="eagle")),
    "mooncake": config(kv_transfer_config={"kv_connector": "mooncake", "kv_role": "kv_producer"}),
    "multi": config(kv_transfer_config={"kv_connector": "multi", "kv_role": "kv_producer",
        "connectors": [compass, {"kv_connector": "mooncake_store", "kv_role": "kv_both"}]}),
}
stock = Qwen4ExpBackend.__dict__["validate_config"]
for name, cfg in cases.items():
    with overrides.qwen_pd_admitted(cfg):
        inside = check(cfg)
    print(name, inside, check(cfg), Qwen4ExpBackend.__dict__["validate_config"] is stock)
"""


def _run(script, env, *args):
    done = subprocess.run(
        [sys.executable, "-c", script, *args],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
        env=env,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return done.stdout.splitlines()


def _env(**switch):
    import os

    env = {
        k: v for k, v in os.environ.items() if not k.startswith("COMPASS_SIM_STATE_PD")
    }
    return env | switch


@pytest.mark.skipif(torch.cuda.is_available(), reason="a driver answers its own arch")
def test_off_every_transfer_is_refused_as_atom_refuses_it():
    lines = _run(CHECKS, _env())
    refused = "Qwen_KV_transfer/offload"
    got = {line.split()[0]: line.split()[1:] for line in lines[-8:]}
    assert got["none"] == ["ok", "ok", "True"]
    for name in ("compass_P", "compass_D", "mooncake", "multi"):
        assert got[name] == [refused, refused, "True"], name
    # ATOM's earlier checks refuse first, as they would anyway.
    assert got["compass_tbo"] == ["Qwen_QSA/PLE_metadata"] * 2 + ["True"]
    assert got["compass_dpa"] == ["Qwen_QSA_requires"] * 2 + ["True"]


@pytest.mark.skipif(torch.cuda.is_available(), reason="a driver answers its own arch")
def test_on_the_compass_connector_alone_is_admitted_every_other_refusal_kept():
    lines = _run(CHECKS, _env(COMPASS_SIM_STATE_PD="qwen4_exp"))
    refused = "Qwen_KV_transfer/offload"
    got = {line.split()[0]: line.split()[1:] for line in lines[-8:]}
    assert got["none"] == ["ok", "ok", "True"]
    assert got["compass_P"] == got["compass_D"] == ["ok", refused, "True"]
    # Every other refusal is ATOM's, inside as after.
    assert got["compass_tbo"] == ["Qwen_QSA/PLE_metadata"] * 2 + ["True"]
    assert got["compass_dpa"] == ["Qwen_QSA_requires"] * 2 + ["True"]
    assert got["compass_eagle"] == ["Qwen3.8-Flash-Next_supports_native"] * 2 + ["True"]
    # A real connector, alone or beside the simulated one: ATOM's refusal.
    assert got["mooncake"] == got["multi"] == [refused, refused, "True"]


#: A Qwen3.8 builder on the config's own state geometry (36 GDN layers at
#: TP1, MTP 2), its per-request caches allocated by ATOM's own
#: `allocate_per_req_cache` on meta (`FactoriesOnMeta`, no bytes), and ATOM's
#: `get_kv_transfer_tensors` over them; then the image the opt-in prices, both
#: kinds, ReplaySSM off and on, and `_transferred_slot` with the switch off and
#: on, on the compass connector and on Mooncake's. Prints one JSON line.
IMAGE = """
import json, os, re, sys
from types import SimpleNamespace
import torch
from atom.compass.drive.on_arch import declare
declare("gfx950")
from atom.compass.runner import overrides
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_ops.attentions import gdn_attn, qwen4_exp_attn
from atom.model_ops.attentions.gdn_attn import GDNStateMixin
from atom.model_ops.attentions.qwen4_exp_attn import PLE_STATE_SLOT_CLASS, Qwen4ExpMetadataBuilder

raw = json.load(open(sys.argv[1]))
hf = SimpleNamespace(**(raw.get("text_config") or raw))
layers = hf.layer_types.count("linear_attention")
gdn_attn.get_tp_group = lambda: SimpleNamespace(world_size=1)
out = {"layers": layers}
for replayssm in (False, True):
    runner = SimpleNamespace(
        config=SimpleNamespace(hf_config=hf, torch_dtype=torch.bfloat16,
                               kv_transfer_config={"kv_connector": "compass", "kv_role": "kv_producer"}),
        num_spec_tokens=2, state_runtime=None,
    )
    builder = Qwen4ExpMetadataBuilder.__new__(Qwen4ExpMetadataBuilder)
    builder.model_runner, builder.num_spec, builder.replayssm = runner, 2, replayssm
    builder.replayssm_cache_len = 3
    builder.ngram_context_len, builder.eos_token_id = int(hf.ngram_size) - 1, 1
    builder.row_counts = lambda: {gdn_attn.LINEAR_STATE_ROWS: layers}
    with overrides.FactoriesOnMeta():
        caches = builder.allocate_per_req_cache({STATE_SLOT_CLASS: 4, PLE_STATE_SLOT_CLASS: 4})
    for name, tensor in caches.items():
        setattr(runner, name, tensor)
    builder.qsa_arena = SimpleNamespace(fields=[], view=lambda name: [])
    regions = builder.get_kv_transfer_tensors()
    runner.attn_metadata_builder = builder
    key = "replayssm" if replayssm else "plain"
    os.environ.pop("COMPASS_SIM_STATE_PD", None)
    off = overrides._transferred_slot(runner)
    os.environ["COMPASS_SIM_STATE_PD"] = "qwen4_exp"
    on = overrides._transferred_slot(runner)
    os.environ["COMPASS_SIM_STATE_PD_IMAGE"] = "slot"
    on_slot = overrides._transferred_slot(runner)
    del os.environ["COMPASS_SIM_STATE_PD_IMAGE"]
    runner.config.kv_transfer_config = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    mooncake = overrides._transferred_slot(runner)
    del os.environ["COMPASS_SIM_STATE_PD"]
    out[key] = {
        "slot_units": sum(r.unit_bytes for r in regions.slot_regions),
        "roles": sorted({re.sub(r"\\.\\d+$", "", r.semantic_role) for r in regions.slot_regions}),
        "regions": overrides.qwen_state_image(builder, "regions"),
        "slot": overrides.qwen_state_image(builder, "slot"),
        "state_slot": GDNStateMixin.state_spec(builder).entry_bytes
        + (torch.int32.itemsize if replayssm else 0),
        "ple_entry": builder._ple_state_spec().entry_bytes,
        "off": list(off), "on": list(on), "on_slot": list(on_slot), "mooncake": list(mooncake),
    }
print(json.dumps(out))
"""


@pytest.fixture(scope="module")
def image():
    """What ATOM's regions state and the opt-in prices, by ReplaySSM."""
    return json.loads(_run(IMAGE, _env(), str(CONFIG))[-1])


@pytest.mark.skipif(torch.cuda.is_available(), reason="a driver answers its own arch")
@pytest.mark.parametrize("replayssm", ["plain", "replayssm"])
def test_the_image_is_one_unit_of_each_slot_region_atom_publishes(image, replayssm):
    got = image[replayssm]
    # The conv window and recurrent state of each GDN layer, the PLE conv and
    # n-gram windows: what ATOM's own regions would move.
    assert got["roles"] == [
        "gdn.mamba_k_cache",
        "gdn.mamba_v_cache",
        "ple.conv",
        "ple.ngram",
    ]
    assert got["regions"] == got["slot_units"]
    # Qwen3.8-Flash-Next at TP1, MTP 2: 36 x (3,145,728 SSM + 102,400 conv)
    # + 225,280 PLE conv + 32 n-gram = 117,157,920 B.
    assert image["layers"] == 36
    assert got["regions"] == 36 * (3145728 + 102400) + 225280 + 32 == 117157920
    # `slot`: the GDN state slot as Kimi's is priced, plus the PLE entry; with
    # ReplaySSM its records and cursor make it the larger.
    assert got["slot"] == got["state_slot"] + got["ple_entry"]
    assert (got["slot"] > got["regions"]) == (replayssm == "replayssm")


@pytest.mark.skipif(torch.cuda.is_available(), reason="a driver answers its own arch")
@pytest.mark.parametrize("replayssm", ["plain", "replayssm"])
def test_the_slot_moves_after_the_blocks_only_under_the_switch_on_compass(
    image, replayssm
):
    got = image[replayssm]
    assert got["off"] == [0, False]
    assert got["on"] == [got["regions"], True]
    assert got["on_slot"] == [got["slot"], True]
    # Mooncake's connector: ATOM's refusal stands, nothing is priced here.
    assert got["mooncake"] == [0, False]


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_a_write_is_priced_as_its_blocks_then_the_state_image(
    served, tmp_path, role  # noqa: F811
):
    """The connector prices a write of a Qwen3.8 request at TP1 as its QSA
    pages (1,216,000 B a 64-token block) and then the 117,157,920 B image, a
    second write, as Kimi-K3's slots."""
    run = served()
    block, slot = 1216000, 117157920
    for engine in ("engine-P", "engine-D"):
        now = tmp_path / compass_run.NOW_FILE.format(engine)
        compass_run.publish_transfer(
            compass_run._block_file(now), block, 1, slot, slot_after_blocks=True
        )
    half = _connector(role)
    (transfer,) = half._transfer
    assert (transfer.bytes_per_block, transfer.slot_bytes) == (block, slot)
    link = run["machine"]["interconnect"]["intra_node"]
    blocks = 64  # a 4096-token prompt
    bw = link["link_bandwidth_bytes_per_s"] * link["derate"]
    assert half._written(next(iter(half._socks)), 0.0, blocks) == pytest.approx(
        2 * link["link_latency_s"] + (blocks * block + slot) / bw
    )
