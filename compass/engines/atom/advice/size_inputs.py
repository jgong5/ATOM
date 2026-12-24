# SPDX-License-Identifier: MIT
"""Each side's sizing inputs for a P/D shape pair, read from a 1P1D start of
it, its recipe and one transfer's price: the inputs `compass advice`'s sizing
estimate takes (`compass.tools.advice.size`), each an `Input`, its value and
its source.

`start` is the backtest's own start of a shape pair: `check.serving`'s command
for its 1P1D point on the step roofline alone, under the probe file its caller
wrote (`overrides.SIZE_PROBE`), run through `check.launched` until every rank
of both sides has written its size record (`overrides.write_size_record`),
then stopped.

`inputs` reads a start's directory, the check's start of a point or `start`'s,
with the point's instances, its candidate and the router's words:

- per side, an instance's KV tokens: its blocks times block size times DP
  ranks times DCP width; on the prefill side less the units each PAGE-backed
  state checkpoint takes from the paged pool every checkpoint interval
  (GLM-5.3-Flash's). A decode writes none for the context it receives, taking
  a request's state whole from its prefill, and those its output crosses are
  left out. Its slots, `max_num_seqs` times DP ranks;
  its DP width; its GPUs, as `runfile.gpus` counts its arguments;
- ``mu``, by the probe's concurrency: the prefill instance's tokens a second,
  its prompt over the summed price of its designed chunks on the slowest
  stage and DP rank, each DP rank prefilling one prompt;
- ``itl``, by concurrency: for b from 1 up to a decode rank's widest step, its
  price of b rows on the slowest DP rank over the acceptance length the side
  states (``--spec-decode-acceptance-length``), else 1;
- the recipe: the router's prefill and decode policies, ``cache_threshold``
  and ``--dp-aware`` from the words the caller passes (a point's recorded
  words for the backtest), else the candidate's (`check.router_words`), atomesh's
  defaults where they are unset; the decode side's ``--dp-load-balance``,
  refused under ``ATOM_DP_SESSION_AFFINITY`` above one DP rank;
  the tokens of the prefill instance's CPU tier, from the offload connector
  ATOM selects under its variables: its lmcache server's L1 under
  ``lmcache_mp``; under ``lmcache_offload`` the candidate's entry's chunks
  that fit in a rank's LMCache pool less its state tier, times the chunk
  size, refused for a pipelined prefill; and of the Store the prefill side
  shares, the candidate's Mooncake Store entry's ``capacity_bytes`` at the
  master's ``--eviction_high_watermark_ratio``; ``pd_admission``'s byte
  fraction and reserved tokens, as ATOM's controller reads the decode
  instance's resolved ``kv_transfer_config``, None where it admits by no
  byte budget;
- ``transfer``, one transfer's price as ``(seconds, seconds a token)``:
  `TransferModel` over the start's machine spec and KV link, each prefill
  stage's from the block, state slot and staging row it planned
  (`overrides.publish_planned_transfer`), the stages writing at once, so the
  slowest stage's.

A missing input raises `SizeRefusal`, naming the side, its arguments and the
input.

`check_ceilings` refuses a start whose instance on a side cannot hold the
longest prompt its caller's lanes send: the least ``max_pool_tokens`` its
engines' block managers state (`overrides.write_ceiling`) below that prompt,
with the line ATOM's frontend answers such a prompt with.
"""

import argparse
import json
import shlex
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

from compass.cost import node, records
from compass.cost.kv_transfer import Scope, TransferModel
from compass.cost.records import RUN_FILE
from compass.cost.refusal import SizeRefusal
from compass.engines.atom import run
from compass.engines.atom.advice import check
from compass.engines.atom.drive import runfile
from compass.engines.atom.kv import lmcache_offload, mooncake_store_server
from compass.engines.atom.kv.lmcache_server import LMCacheRefusal, parse_server_flags
from compass.engines.atom.kv.mooncake_store_server import MooncakeStoreRefusal
from compass.engines.atom.runner.overrides import (
    CEILING_RECORD,
    SIZE_PROBE,
    SIZE_RECORD,
)

#: The verdicts a point starts under on the step roofline alone, no law named.
ROOFLINE = {"law": {}, records.ROOFLINE: {}}
#: Each side's name in the point's ``instances`` and in its size records.
SIDES = {"prefill": "P", "decode": "D"}
#: atomesh's defaults for the router words read here, as
#: `atom/mesh/src/cliargs.rs::CliArgs` declares them: ``--policy``, which an
#: unset ``--prefill-policy`` or ``--decode-policy`` takes
#: (`atom/mesh/src/config/types.rs`), and ``--cache-threshold``.
POLICY, THRESHOLD = "cache_aware", 0.3
#: The suffix of an engine's clock file (`run.NOW_FILE`), beside which its
#: runner writes its size record and its planned transfer.
NOW = Path(run.NOW_FILE).suffix
#: Where atomesh's defaults are declared, as a source names them.
CLIARGS = "atomesh's default (atom/mesh/src/cliargs.rs::CliArgs)"


class Input(NamedTuple):
    """A sizing input's value and where it was read."""

    value: Any
    source: str


def start(
    machine: dict, candidate: dict, point: dict, store: str, probe, at: Path
) -> None:
    """Start `point`, `candidate`'s 1P1D, on `machine` from `store` on the step
    roofline, into `at`, under the probe file `probe`, until every rank of
    both sides has written its size record; then stop it. A ValueError is
    `check.serving`'s refusal of the point."""
    command, env = check.serving(machine, candidate, point, ROOFLINE, store, at)
    ranks = check.ranks(point)
    env |= {SIZE_PROBE: str(probe)}
    server = node.launched(command, env, at, lambda: len(_records(at)) >= ranks)
    server.end()


def inputs(
    at: Path, machine: dict, candidate: dict, point: dict, router=None
) -> dict[str, Input]:
    """The sizing inputs of `point`, `candidate`'s 1P1D on `machine`, from its
    start in `at` and the router words `router`, `candidate`'s
    (`check.router_words`) when None, by name: ``prefill.kv``,
    ``.slots``, ``.dp``, ``.gpus`` and their decode twins, ``mu``, ``itl``,
    ``prefill_policy``, ``decode_policy``, ``threshold``, ``dp_aware``,
    ``dp_load_balance``, ``tier``, ``store``, ``admission``, ``transfer``."""
    records = _records(at)
    got: dict[str, Input] = {}
    for side, short in SIDES.items():
        args = point["instances"][side]["args"]
        mine = [(p, r) for p, r in records.items() if r["side"] == short]
        if not mine:
            raise _refusal(
                side, args, "pool record", f"the start wrote none; see {at}.log"
            )
        got |= {f"{side}.{k}": v for k, v in _pool(side, args, mine).items()}
    p_args, d_args = (point["instances"][s]["args"] for s in SIDES)
    got["mu"] = _mu(p_args, _priced("prefill", p_args, records))
    got["itl"] = _itl(d_args, _priced("decode", d_args, records))
    got |= _router(check.router_words(candidate) if router is None else router)
    got["dp_load_balance"] = _balance(point["instances"]["decode"], got["decode.dp"])
    prefill = {p: r for p, r in records.items() if r["side"] == "P"}
    got["tier"] = _tier(point, candidate, prefill)
    got["store"] = _store(p_args, candidate)
    got["admission"] = _admission(point["instances"]["decode"], records, machine)
    got["transfer"] = _transfer(at, prefill)
    return got


def check_ceilings(at: Path, point: dict, prompt: int) -> None:
    """Refuse `point`, started in `at`, where a side's instance cannot hold a
    `prompt`-token prompt: the least ``max_pool_tokens`` its engines wrote is
    below it, refused with ATOM's frontend's line
    (`api_server._validate_pool_capacity`), or its engines wrote none."""
    from atom.entrypoints.openai.api_server import (
        ContextLengthError,
        _validate_pool_capacity,
    )

    written = [json.loads(p.read_text()) for p in at.glob("*" + CEILING_RECORD)]
    for side, short in SIDES.items():
        args = point["instances"][side]["args"]
        held = [r["max_pool_tokens"] for r in written if r["side"] == short]
        if not held:
            why = f"the start wrote none; see {at}.log"
            raise _refusal(side, args, "prompt ceiling", why)
        try:
            _validate_pool_capacity(prompt, min(held))
        except ContextLengthError as refused:
            raise _refusal(side, args, "prompt ceiling", str(refused)) from refused


def _records(at: Path) -> dict[Path, dict]:
    """Each size record in `at`, by its path."""
    return {
        p: json.loads(p.read_text())
        for p in sorted(at.glob("*" + SIZE_RECORD.format("*")))
    }


def _refusal(side: str, args, input_: str, why: str) -> SizeRefusal:
    return SizeRefusal(f"{side} side {shlex.join(map(str, args))}: {input_}: {why}")


def _pool(side: str, args, mine: list) -> dict[str, Input]:
    """An instance's KV tokens, slots, DP width and GPUs on `side`, from its
    ranks' records `mine`."""
    first = mine[0][1]
    blocks, size = min(r["blocks"] for _, r in mine), first["block_size"]
    kv = blocks * size * first["dp"] * first["dcp"]
    source = f"{blocks} blocks x {size} tokens x DP {first['dp']} x DCP {first['dcp']}"
    units = first["checkpoint_units"]
    interval = runfile._engine_args(args).state_checkpoint_interval_tokens
    if side == "prefill" and units and interval > 0:
        kv = kv * interval / (interval + units * size)
        source += f", less {units} blocks a state checkpoint every {interval} tokens"
    where = f"{side} size records in {mine[0][0].parent}"
    dp = first["dp"]
    return {
        "kv": Input(kv, f"{source} ({where})"),
        "slots": Input(first["max_num_seqs"] * dp, f"max_num_seqs x DP ({where})"),
        "dp": Input(dp, f"DP ({where})"),
        "gpus": Input(runfile.gpus(args), f"runfile.gpus of the {side} arguments"),
    }


def _priced(side: str, args, records: dict) -> list:
    """`side`'s priced records, each `(path, record)`, every designed step
    priced; refused when none is, or a step is refused."""
    priced = [
        (p, r) for p, r in records.items() if r["side"] == SIDES[side] and "steps" in r
    ]
    if not priced:
        why = f"the start priced no designed step: it ran with no {SIZE_PROBE}"
        raise _refusal(side, args, "step prices", why)
    for _, r in priced:
        for c, steps in r["steps"].items():
            if refused := next((s for s in steps if "refused" in s), None):
                step = f"{refused['rows']} rows of {refused['query']} at {refused['context']}"
                why = f"at concurrency {c}, the step of {step}: {refused['refused']}"
                raise _refusal(side, args, "step prices", why)
    return priced


def _mu(args, priced: list) -> Input:
    """The prefill instance's tokens a second by concurrency."""
    first = priced[0][1]
    mu = {
        c: first["dp"]
        * sum(s["query"] for s in steps)
        / max(sum(s["seconds"] for s in r["steps"][c]) for _, r in priced)
        for c, steps in first["steps"].items()
    }
    where = priced[0][0].parent
    return Input(
        mu, f"DP x prompt over its chunks' price, the slowest stage's ({where})"
    )


def _itl(args, priced: list) -> Input:
    """A decode rank's seconds an output token at each row count, by
    concurrency; refused for a pipelined decode, whose step no one rank
    prices, and for speculation stating no acceptance length."""
    if any(r["stage"] for _, r in priced):
        raise _refusal(
            "decode", args, "ITL", "a pipelined decode's step is no one rank's price"
        )
    engine = runfile._engine_args(args)
    accepted, said = 1.0, "no speculation"
    if engine.method:
        if (accepted := engine.spec_decode_acceptance_length) is None:
            why = f"--method {engine.method} states no --spec-decode-acceptance-length"
            raise _refusal("decode", args, "ITL", why)
        said = f"--spec-decode-acceptance-length {accepted}"
    first = priced[0][1]
    itl = {
        c: [
            max(r["steps"][c][i]["seconds"] for _, r in priced) / accepted
            for i in range(len(steps))
        ]
        for c, steps in first["steps"].items()
    }
    where = priced[0][0].parent
    return Input(
        itl, f"a rank's price of b rows, the slowest DP rank's, over {said} ({where})"
    )


def _router(words) -> dict[str, Input]:
    """The router's prefill and decode policies, ``cache_threshold`` and
    ``--dp-aware`` from its words `words`, atomesh's defaults where unset."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for flag in (
        "--policy",
        "--prefill-policy",
        "--decode-policy",
        "--cache-threshold",
    ):
        parser.add_argument(flag)
    parser.add_argument("--dp-aware", action="store_true")
    given = parser.parse_known_args(list(map(str, words)))[0]
    policy = (
        Input(given.policy, "router --policy")
        if given.policy
        else Input(POLICY, f"{CLIARGS} --policy")
    )
    got = {}
    for side in ("prefill", "decode"):
        value = getattr(given, f"{side}_policy")
        got[f"{side}_policy"] = (
            Input(value, f"router --{side}-policy") if value else policy
        )
    threshold = given.cache_threshold
    got["threshold"] = (
        Input(float(threshold), "router --cache-threshold")
        if threshold is not None
        else Input(THRESHOLD, f"{CLIARGS} --cache-threshold")
    )
    got["dp_aware"] = Input(given.dp_aware, "router --dp-aware")
    return got


def _balance(decode: dict, dp: Input) -> Input:
    """The decode side's ``--dp-load-balance``, ATOM's default where unset;
    refused where ``ATOM_DP_SESSION_AFFINITY``, as ATOM reads it under the
    instance's variables, keeps each session on one of its DP ranks, since
    every balance the estimate takes spreads a session's requests over them."""
    from atom.utils import envs

    with records._env(decode["env"]):
        affinity = envs.ATOM_DP_SESSION_AFFINITY
    if affinity and dp.value > 1:
        why = (
            "ATOM_DP_SESSION_AFFINITY keeps each session on one of its "
            f"{dp.value} DP ranks, where the estimate spreads its requests"
        )
        raise _refusal("decode", decode["args"], "DP load balance", why)
    balance = runfile._engine_args(decode["args"]).dp_load_balance
    return Input(balance, "the decode's --dp-load-balance, ATOM's default unset")


def _bytes_a_token(prefill: dict) -> float:
    """The bytes a prefill instance's pool spends a cached token, over its
    TP ranks and stages."""
    return sum(
        r["block_bytes"] / r["block_size"]
        for r in prefill.values()
        if r["dp_rank"] == 0
    )


def _tier(point: dict, candidate: dict, prefill: dict) -> Input:
    """The tokens the prefill instance's CPU tier holds, from the offload
    connector ATOM selects under its variables: its lmcache server's L1
    under ``lmcache_mp``; under ``lmcache_offload``, `_offload_tier`'s; none
    under no offload or the Store, which is its own input."""
    from atom.model_engine.arg_utils import kv_offload_connector_config
    from atom.utils import envs

    one = point["instances"]["prefill"]
    with records._env(one["env"]):
        selected = kv_offload_connector_config(
            envs.ATOM_KV_OFFLOAD, envs.ATOM_KV_OFFLOAD_EXTRA_CONFIG
        )
        connector = selected and selected["kv_connector"]
        if connector == lmcache_offload.ENTRY:
            path = candidate[lmcache_offload.ENTRY]
            return _offload_tier(one["args"], selected, path, prefill)
    if connector in (None, "mooncake_store"):
        return Input(0, f"{connector or 'no offload'} connector: no CPU tier")
    if connector != "lmcache_mp":
        why = f"the {connector} connector holds no tier this reads"
        raise _refusal("prefill", one["args"], "CPU tier", why)
    try:
        l1 = parse_server_flags(candidate["lmcache_server"]).l1_size_gb
    except LMCacheRefusal as refused:
        raise _refusal("prefill", one["args"], "CPU tier", str(refused)) from refused
    if l1 <= 0:
        raise _refusal(
            "prefill", one["args"], "CPU tier", f"--l1-size-gb {l1} holds nothing"
        )
    return Input(
        l1 * 2**30 / _bytes_a_token(prefill),
        f"the lmcache server's --l1-size-gb {l1} over the prefill pool's bytes a token",
    )


def _offload_tier(args, selected: dict, path: str, prefill: dict) -> Input:
    """Under the variables of a prefill instance offloading through
    `selected`, an ``lmcache_offload`` connector, the tokens a rank's CPU
    tier holds: the chunks of the entry at `path` that fit in LMCache's pool
    as ATOM's workers build its config, less the state tier ATOM carves from
    that pool where the entry prices one, each chunk the entry's largest a
    rank, times its chunk size. Refused for a pipelined prefill, whose pool
    ATOM shares over its stages by their layers."""
    from atom.kv_transfer.offload.config import build_lmcache_config
    from atom.model_engine.state_offload import state_tier_cpu_bytes

    if any(r["stage"] for r in prefill.values()):
        why = "a pipelined prefill's lmcache_offload pool is shared over its stages"
        raise _refusal("prefill", args, "CPU tier", why)
    entry = json.loads(Path(path).read_text())
    pool = build_lmcache_config(selected).max_local_cpu_size * 2**30
    state = state_tier_cpu_bytes() if lmcache_offload.STATE_FIELDS[0] in entry else 0
    width = range(entry["tensor_parallel_size"])
    chunk = max(lmcache_offload.chunk_bytes(entry, k) for k in width)
    chunks = int((pool - state) // chunk)
    said = f"LMCACHE_MAX_LOCAL_CPU_SIZE {pool / 2**30:g} GiB"
    said += f" less OFFLOAD_STATE_CPU_SIZE {state / 2**30:g} GiB" if state else ""
    if chunks < 1:
        why = f"{said} holds no {chunk}-byte chunk of {path}"
        raise _refusal("prefill", args, "CPU tier", why)
    tokens = entry["chunk_size"]
    return Input(
        chunks * tokens,
        f"{said}, over {path}'s chunk_bytes {chunk}: {chunks} chunks x {tokens}",
    )


def _store(args, candidate: dict) -> Input:
    """The tokens of the Store the prefill side shares, from the candidate's
    Mooncake Store entry: its capacity at the master's eviction high
    watermark over its writer ranks' chunk bytes a token, the fewest a pool
    rank holds where it states a pool a rank."""
    if "mooncake_store" not in candidate:
        return Input(0, "the candidate names no Mooncake Store entry")
    path = candidate["mooncake_store"]
    entry = json.loads(Path(path).read_text())
    try:
        mark = mooncake_store_server.check_entry(entry).eviction_high_watermark_ratio
    except MooncakeStoreRefusal as refused:
        raise _refusal("prefill", args, "Store", str(refused)) from refused
    capacity = entry["capacity_bytes"]
    each = [
        mooncake_store_server.of_rank(entry, "chunk_bytes", r) / entry["chunk_tokens"]
        for r in range(entry["world"])
    ]
    tokens = (
        min(c * mark / b for c, b in zip(capacity, each))
        if isinstance(capacity, list)
        else capacity * mark / sum(each)
    )
    return Input(
        tokens, f"{path}: capacity_bytes x --eviction_high_watermark_ratio {mark}"
    )


def _admission(decode: dict, records: dict, machine: dict) -> Input:
    """``pd_admission``'s ``(max_pending_kv_fraction, reserved tokens)`` as
    ATOM's controller reads it over the decode's pool, from the decode
    instance `decode`'s kv settings, which `deploy.sh` merges into its
    kv_transfer_config (`check.KV_EXTRAS`); None where it admits by no byte
    budget. Refused where it admits and `machine` names no network, whose
    transfer holds a credit. A pipelined decode `_itl` refuses first."""
    from atom.kv_transfer.disaggregation.pd_admission import PdAdmissionController

    named = check.KV_EXTRAS["decode"]
    kv = json.loads(decode["env"].get(named, "{}"))
    d = next(r for r in records.values() if r["side"] == "D")
    config = SimpleNamespace(
        kv_transfer_config=kv,
        pipeline_parallel_size=1,
        decode_context_parallel_size=d["dcp"],
        pool_entry_bytes=d["pool_entry_bytes"],
        pool_entries_per_req=d["pool_entries_per_req"],
        num_kvcache_blocks=d["blocks"],
    )
    held = PdAdmissionController.from_config(
        config, SimpleNamespace(supports_pd_admission=True), None, first_decode_tokens=0
    )
    source = f"the decode's {named} pd_admission, over its pool"
    if held is None or held.max_bytes is None:
        return Input(None, f"{source}: no byte budget")
    if not machine.get("network"):
        why = "pd_admission holds a credit through a transfer, and the machine names no network"
        raise _refusal("decode", decode["args"], "transfer price", why)
    fraction = held.max_bytes / (d["blocks"] * held.block_bytes)
    return Input((fraction, held.reserve_tokens or 0), source)


def _transfer(at: Path, prefill: dict) -> Input:
    """One transfer's ``(seconds, seconds a token)``, of a context of at least
    a block: each prefill stage's `TransferModel` over the start's machine
    spec and KV link, from what its TP rank 0 planned, the slowest stage's
    terms, as the stages write at once."""
    ran = json.loads((at / RUN_FILE).read_text())
    machine, scope = run._machine(ran), Scope(ran["kv_link"])
    terms = []
    for path, r in prefill.items():
        if r["tp_rank"] or r["dp_rank"]:
            continue
        clock = path.with_name(path.name.removesuffix(SIZE_RECORD.format(0)) + NOW)
        planned = json.loads(run._block_file(clock).read_text())
        model = TransferModel.from_spec(
            machine,
            planned["block_bytes"],
            scope,
            planned["slot_bytes"],
            planned["staging_bytes"],
            planned["slot_after_blocks"],
        )
        # A block's bytes at the link's rate; the rest of a one-block
        # transfer, its writes' latencies, slot and staging row, is fixed.
        block = model.bytes_per_block / model.bandwidth_bytes_per_s
        terms.append((model.duration_s(1) - block, block / r["block_size"]))
    fixed, a_token = (max(t) for t in zip(*terms))
    return Input(
        (fixed, a_token),
        f"TransferModel on the {scope.value} link of {at / RUN_FILE}, "
        "each prefill stage's planned block, slot and staging row",
    )
