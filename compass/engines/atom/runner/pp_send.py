# SPDX-License-Identifier: MIT
"""A pipeline stage's send to the next stage, and when it completes on whose clock.

A send is several parts, each on one carrier: ``gloo`` for the size and the
pickled metadata, ``rccl`` for each device tensor, in the order the receiver
takes them. A part up to its carrier's eager threshold completes on the
sender's clock at ``t_send + o + bytes x G``; a larger one is rendezvous and
completes on both sides at ``max(t_send, r - E x G) + T``, ``r`` the time the
receiver posts its receive, ``E`` the threshold and ``T = rendezvous_fixed_s +
bytes x G``: up to a threshold's bytes leave before the receive is posted. A
part leaves when the part before it is done on the sender. The receiver
posts each part's receive when the part before it has arrived. The ``gloo``
parts leave at ``t_send``, the sender's host send; the ``rccl`` parts at
``t_ready``, when the sender's device work ends, or when the previous send's
``rccl`` parts are done, whichever is later; their receive waits for the receiver's device end.
At TP above 1 a tensor sent as its shard is a part ``(carrier, bytes, True)``:
the receiver all-gathers it over its TP group before it posts the next
part's receive. A boundary whose two stages sit on two nodes of a scale-up
domain sends its ``rccl`` parts on the domain hop's carrier where the spec
states one (`boundary_models`, ``interconnect.intra_domain.pp.rccl``; under
`PP_IPC` its copies too): MI455X's Kimi-K3 prefill, PP8 on two trays, moves
the hop between stages 3 and 4 over the UALoE fabric (ROCm/ATOM#3948's
mailbox). Its ``gloo`` parts stay on the node's carrier.

`StageSends` is the stage loop's side. Before a downstream stage's forward it
receives that forward's input on ``pp_data``, the call and the metadata's arrival
as the batch's ``compass_pp_host`` and
the tensors' as the batch's ``compass_pp_release``, and, when the ``gloo`` parts
are rendezvous, returns their completion, and the ``rccl`` parts', on ``pp_ack`` stamped at it; at a
non-last stage's forward's launch end it waits for its previous send's ``gloo``
parts, then sends. A host that blocked on them wakes
``wake_s x (1 - exp(-b / wake_rise_s))`` after they complete, gloo's wake,
``b`` the time since the send before them completed: the pair's idle, not
the block.
The ``rccl`` parts hold the sender's stream, not its host: its
forwards after that wait start their device work no earlier. An idle
flush waits for the previous send the same way. The frames move between the
stages' TP-rank-0 workers over the PP CPU group.

Under `PP_IPC` a boundary is ATOM's HIP IPC one (`atom.distributed.pp_ipc`,
``ATOM_PP_IPC``) in place of the above. The sender's copy stream, not its
compute stream, copies the tensors into a ring of ``SLOTS`` slots on the
receiver, at the ``rccl`` carrier's ``overhead_s`` and ``per_byte_s`` a part
and its ``latency_s`` once: the first two (``hidden_states``, ``residual``)
from ``t_ready``, the previous frame's copies and the slot's release, whichever
is latest, then the rest (DSpark's aux block). The receiver's stream waits for
the first two only, posting nothing; a later stage's own send waits for its
input's rest too, as ATOM packs the aux it relays after its forward. The
metadata is a non-blocking ``gloo`` send: the receiver's host takes it as
before, and the sender waits for no ack of it. Neither stream is held by a
send. The receiver frees each slot at its forward's end, on ``pp_ack`` with
that forward's device end; a sender waits for the ack of the frame ``SLOTS``
sends back before it sends, its copy for that slot's device end.
"""

import ast
import itertools
import math
from dataclasses import dataclass, fields
from pathlib import Path

CARRIERS = ("rccl", "gloo")
PREFIX = "interconnect.intra_node.pp"
#: Under it, a pipeline head's LP file lists its metadata sends holding no request.
REQUESTLESS = "requestless_meta"
#: Set to 1 (opt-in; unset or 0: the gloo and RCCL boundary above), every stage
#: boundary is priced as ATOM's HIP IPC one (the module text): MiniMax-M3.1's P
#: (PP4 x TP1, ATOM_PP_IPC=1) on #3720's CAL ran it, and its last stage's input
#: waited for 24 KiB a token, where RCCL's tensors held the next stage's
#: device for 36-72 KiB a token and its sender's stream for the rendezvous.
PP_IPC = "COMPASS_PP_IPC"

#: The ring's slots, `atom.distributed.pp_ipc.SLOTS`; held here so a stage loop
#: imports no torch for it (tests/compass/test_m31_pp.py checks it).
SLOTS = 3
#: The leading tensor parts the receiver's forward waits for (pp_ipc._KEYS).
IPC_LEAD = 2


def switch_on(name: str) -> bool:
    """`atom.compass.switches.switch_on`, imported at the call, as this package
    imports the compass modules outside it: importing a runner module reads no
    more of `atom` than `test_runner_non_allocating` allows."""
    from compass.core.switches import switch_on as read

    return read(name)


def ipc_on() -> bool:
    """`PP_IPC` set to 1 (`atom.compass.switches.switch_on`)."""
    return switch_on(PP_IPC)


#: Set to 1 (opt-in, refused without `PP_IPC`; unset or 0, nothing changes): ATOM's IPC
#: boundary makes each ring slot's interprocess event anew at its first record
#: and every ``EVENT_USES`` records after (`atom.distributed.pp_ipc._Rotating`:
#: ``torch.cuda.Event(interprocess=True)`` and its ``ipc_handle()``, the old one
#: retired), and on #3720's CAL the host then waited for its stage's device to
#: finish every forward it had queued, its own included: a stage's launch on
#: those frames (``SLOTS`` running every ``SLOTS x EVENT_USES``) ended within
#: 0.1 ms of its own forward's device end on every CAL segment and held 21-67 %
#: of the stage's launch excess. Under this switch a stage's forward on which
#: it makes an event is flagged (`EventCadence`, `StageSends`) where ATOM makes
#: it: inside the launch (a sender's ``ready``/``aux_ready`` at its send; a
#: receiver's ``consumed`` at ``finish_aux`` on a stage that sends on, or in its
#: receive when no aux block travels), or after it (the last stage's
#: ``consumed`` at ``finish_aux``, after ``run_model``), as the batch's
#: ``compass_ipc_sync``, which `atom.compass.runner.overrides.HostDeviceRecurrence`
#: prices as a synchronize: no fitted constant.
EVENT_SYNC = "COMPASS_PP_IPC_EVENT_SYNC"


def event_sync_on() -> bool:
    """`EVENT_SYNC` set to 1; refused without `PP_IPC`, the boundary whose
    events it prices."""
    if not switch_on(EVENT_SYNC):
        return False
    if not ipc_on():
        raise ValueError(
            f"{EVENT_SYNC}=1 is refused without {PP_IPC}=1: it prices the events "
            "of ATOM's HIP IPC stage boundary, which only that switch prices"
        )
    return True


def ipc_constants() -> tuple[int, int]:
    """``(SLOTS, EVENT_USES)`` as `atom.distributed.pp_ipc` states them, read
    from its source, so a stage loop imports no torch for them."""
    path = Path(__file__).resolve().parents[4] / "atom" / "distributed" / "pp_ipc.py"
    if not path.exists():
        raise ValueError(
            f"{PP_IPC}=1 prices ATOM's HIP IPC stage boundary, and this ATOM has "
            f"no `atom.distributed.pp_ipc` ({path}) whose ring it reads"
        )
    got = {}
    for node in ast.parse(path.read_text()).body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("SLOTS", "EVENT_USES")
        ):
            got[node.targets[0].id] = ast.literal_eval(node.value)
    return got["SLOTS"], got["EVENT_USES"]


class EventCadence:
    """One side's interprocess events, slot by slot, as `pp_ipc._Rotating`
    makes them: `record(k)` is true when that record makes slot `k`'s event,
    at its first and then after every `uses` records."""

    def __init__(self, slots: int, uses: int) -> None:
        self.uses_max = uses
        self.made = [False] * slots
        self.uses = [0] * slots

    def record(self, k: int) -> bool:
        made = not self.made[k] or self.uses[k] >= self.uses_max
        if made:
            self.made[k], self.uses[k] = True, 0
        self.uses[k] += 1
        return made


#: ``COMPASS_PP_IPC_HOLD=1`` (opt-in; unset or 0, nothing changes; refused
#: without `PP_IPC`, `EVENT_SYNC` and ``COMPASS_STORE_LAUNCHED_QUEUE=1``): the event
#: destroy holds of ATOM's IPC boundary, which REPLACE `EVENT_SYNC`'s launch
#: rule (never added to it). `atom.distributed.pp_ipc` keeps two `_Retired`
#: lists a stage: its receiver's (the peer's ``ready`` / ``aux_ready`` it opened,
#: retired at its receive / ``finish_aux``, and its own ``consumed``, retired at
#: its release), whose fences it records on the forward stream, and its
#: sender's (its own ``ready`` / ``aux_ready``, retired at its send after the
#: copies, and the peer's ``consumed`` it opened, retired at the send whose ack
#: brings a new handle, before the copies), whose fences it records on its copy
#: stream; a role's event is retired every ``EVENT_USES`` records after its
#: first (`HoldCadence`). Each list's reap (at the receive's / send's entry and
#: inside each ``_Retired.add``) destroys every retired event whose fence its
#: stream has reached; ROCm clr 7.2.4's ``hipEventDestroy`` of an interprocess
#: event (``~IPCEvent`` -> ``ihipHostUnregister`` -> ``SyncAllStreams``) waits
#: for every stream of the device, the forward and the copy stream, under the
#: process-wide ``eventSetLock``, which a HIP event's creation and destruction
#: take too. So the stage's host holds until its device's streams have run all
#: they held at the reap (`reap`: the hold), and a Store copy's fence created
#: or destroyed in a hold waits for its end (`atom.compass.kv.stage_stream`).
#: The stage loop keeps the lists (`StageSends`) and hands the forward's
#: runner theirs (``compass_ipc_hold``); `HostDeviceRecurrence` prices the
#: holds (recv-entry and the ready's add before the launch, finish_aux's add
#: at its end, the send's entry after it) and hands back the lists and the
#: holds (``device_holds``). Each destroy holds the lock `DESTROY_S` past the
#: drain. On a #3720 CAL segment the holds' placement covered 98 % of the
#: observed hold time (92 % of the predicted observed), and on one with
#: stamped hipEventDestroy 99 % / 91 %. Not modelled (a residual): a fence
#: that its own add's reap finds complete (~20 % of the sender's
#: ``consumed`` on those segments, a race the copy stream's state does not
#: decide: the stream is idle at 77-100 % of those adds). Refused without
#: `PP_IPC` or `EVENT_SYNC`.
HOLD = "COMPASS_PP_IPC_HOLD"
HOLD_LAUNCHED = "COMPASS_STORE_LAUNCHED_QUEUE"
#: The seconds each interprocess-event destroy holds the lock past
#: the drain, one pooled CAL constant for every stage and both lists: the
#: slope through 0 of a reap's end past its stage's all-stream drain on the
#: events it destroyed, over the first of those segments' receiver reaps of
#: stages 1-3 (#3720; 664 reaps, 2485 destroys; per stage 1.28 / 1.39 / 1.45
#: ms, intercepts ~0). Mechanism open (~IPCEvent's 1-ms sleep-poll, or
#: SyncAllStreams' finish over idle streams).
DESTROY_S = 1.3817e-3


def hold_on() -> bool:
    """`HOLD` set to 1; refused without `PP_IPC` and `EVENT_SYNC`, the
    boundary and the events whose destroys it holds on, and without
    ``COMPASS_STORE_LAUNCHED_QUEUE=1``, whose copies the holds hold."""
    if not switch_on(HOLD):
        return False
    if not (ipc_on() and event_sync_on()):
        raise ValueError(
            f"{HOLD}=1 is refused without {PP_IPC}=1 and {EVENT_SYNC}=1: it holds "
            "on the destroys of the interprocess events of ATOM's HIP IPC stage "
            "boundary, which only those switches price"
        )
    if not switch_on(HOLD_LAUNCHED):
        raise ValueError(
            f"{HOLD}=1 is refused without {HOLD_LAUNCHED}=1: the holds hold the "
            "Store copies priced on their stage's launched queue"
        )
    return True


#: ``COMPASS_PP_IPC_HOLD_KEND=1`` (opt-in, with `HOLD` on; unset or 0, nothing
#: changes; any other value refused, and 1 without `HOLD`=1): a forward's
#: reply also states its KERNEL-launch end (``device_kend``), the end of its
#: launch before the holds of its ``finish_aux`` add and its send's entry (and
#: before `EVENT_SYNC`'s extension, which `HOLD` replaces), and
#: `atom.compass.kv.stage_stream.StageTimeline.launched` spreads the forward's
#: queued device work over ``[l0, kend]``, not over the held launch: ATOM queues
#: no model kernel on the forward stream after its send's entry (pp_ipc
#: `PPIpcSender.send`: the reap, the ack, then every call on the sender's own
#: copy stream; run_model returns after it), and a hold comes after the last
#: kernel. The launch-pool term's tail (`connector.HOST_LAUNCH_POOL`) stays in it:
#: kernels are still launched then. On the #3720 CAL segment with stamped
#: destroys the record's timeline de-inflated so moved the replayed rank-1/2
#: save backlog with the base queue law from 10.1 / 9.4 to 17.6 / 19.9 s (real
#: 22.8 / 24.3).
HOLD_KEND = "COMPASS_PP_IPC_HOLD_KEND"


def kend_on() -> bool:
    """`HOLD_KEND` set to 1; refused without `HOLD`=1."""
    if not switch_on(HOLD_KEND):
        return False
    if not hold_on():
        raise ValueError(f"{HOLD_KEND}=1 is refused without {HOLD}=1")
    return True


class HoldCadence:
    """One role's interprocess events, slot by slot, as `pp_ipc._Rotating`
    replaces them: `record(k)` is true when that record REPLACES slot `k`'s
    event, retiring the old one: after every `uses` records, never at the
    first (which makes the slot's first event, retiring none)."""

    def __init__(self, slots: int, uses: int) -> None:
        self.uses_max = uses
        self.uses = [None] * slots

    def record(self, k: int) -> bool:
        replaced = self.uses[k] is not None and self.uses[k] >= self.uses_max
        if self.uses[k] is None or replaced:
            self.uses[k] = 0
        self.uses[k] += 1
        return replaced


def reap(items: list, t: float, idle: float, holds: list, site: str) -> tuple[list, float]:
    """`pp_ipc._Retired.reap` at `t` on a list of retired events, each its
    fence's completion: every one completed by `t` is destroyed, and the host
    then holds until `idle`, when its device's streams have run all they held,
    and `DESTROY_S` more for each event destroyed (a hold ``(t, end, site)``
    joins `holds`). Returns the events left and the host's time after it."""
    left = [c for c in items if c > t]
    n = len(items) - len(left)
    if not n:
        return left, t
    end = max(t, idle) + n * DESTROY_S
    holds.append((t, end, site))
    return left, end


def sync_site(sends: bool, made_send: bool, made_release: bool, aux: bool) -> str | None:
    """Where a forward makes an interprocess event, if it makes any: ``launch``
    (its send's ``ready``; or its ``consumed`` on a stage that sends on, whose
    ``finish_aux`` runs inside ``run_model``, or in its receive when no aux
    block travels) or ``exit`` (the last stage's ``consumed`` at ``finish_aux``,
    after ``run_model``); None."""
    if made_send or (made_release and (sends or not aux)):
        return "launch"
    return "exit" if made_release else None


@dataclass(frozen=True)
class CarrierModel:
    eager_threshold_bytes: int
    latency_s: float
    overhead_s: float
    per_byte_s: float
    rendezvous_fixed_s: float

    def eager(self, nbytes: int) -> bool:
        return nbytes <= self.eager_threshold_bytes

    def rendezvous_s(self, nbytes: int) -> float:
        return self.rendezvous_fixed_s + nbytes * self.per_byte_s


def ipc_copies(model: CarrierModel, start: float, tensors) -> tuple[float, float]:
    """``(lead, end)``: the end of the copy of `tensors`' first `IPC_LEAD`
    parts and of all of them, on one copy stream from `start`, each part
    ``overhead_s + bytes x per_byte_s`` and the stream's ``latency_s`` once."""
    lead = end = start + model.latency_s
    for i, (_, n, *_) in enumerate(tensors):
        end += model.overhead_s + n * model.per_byte_s
        lead = end if i < IPC_LEAD else lead
    return lead, end


def carrier_models(spec) -> dict[str, CarrierModel]:
    """Each carrier's model from a `MachineSpec`; a missing field is refused by name."""
    return {
        c: CarrierModel(
            *(spec.value(f"{PREFIX}.{c}.{f.name}") for f in fields(CarrierModel))
        )
        for c in CARRIERS
    }


#: The carrier of a stage boundary between two nodes of a scale-up domain:
#: ``rccl``'s terms under it (opt-in, all or none). The ``gloo`` parts stay on
#: `PREFIX`'s: they cross the hosts' own network, not the fabric.
DOMAIN_PREFIX = "interconnect.intra_domain.pp"


def domain_carrier(spec) -> CarrierModel | None:
    """The ``rccl`` carrier of a boundary between two nodes of the domain, as
    `DOMAIN_PREFIX` states it; None where the spec states none of its terms,
    refused where it states some and not all. It reads no field of a spec
    that states none, by `MachineSpec.value` or otherwise recorded; a spec
    that holds no `values` mapping, a stand-in pricing `value` alone, states
    none."""
    paths = [f"{DOMAIN_PREFIX}.rccl.{f.name}" for f in fields(CarrierModel)]
    stated = getattr(spec, "values", None) or {}
    got = [stated.get(p) for p in paths]
    if all(v is None for v in got):
        return None
    if missing := [p for p, v in zip(paths, got) if v is None]:
        raise ValueError(
            f"the spec states the domain hop's pipeline carrier in part and not "
            f"`{missing[0]}`: a boundary between nodes is priced from all its terms"
        )
    return CarrierModel(*(spec.value(p) for p in paths))


def crosses(stage: int, ranks: int, per_node: int) -> bool:
    """Whether the boundary from pipeline stage `stage` to the next joins two
    nodes: stage ``k`` holds ranks ``[k ranks, (k+1) ranks)``, its TP group,
    the pipeline from a node's first device, as ATOM numbers a pipeline's
    ranks (PP outermost) and `work.spans_nodes` places a group. A PP8 x TP1
    prefill on 4-GPU trays crosses between stages 3 and 4 alone."""
    first = (stage + 1) * ranks
    return (first - 1) // per_node != first // per_node


def boundary_models(spec, stage: int, ranks: int) -> dict[str, CarrierModel]:
    """The carriers of the boundary from `stage` to `stage + 1` of a pipeline
    of `ranks` a stage: `carrier_models`'s, its ``rccl`` the domain hop's
    (`domain_carrier`) where the spec states one and the boundary joins two
    nodes (`crosses`). A spec that states none prices every boundary as
    before and reads ``device.count_per_node`` no more than before."""
    models = carrier_models(spec)
    domain = domain_carrier(spec)
    if domain is not None and crosses(
        stage, ranks, spec.value("device.count_per_node")
    ):
        models = {**models, "rccl": domain}
    return models


def pipeline_models(spec) -> dict[str, CarrierModel]:
    """Every carrier a boundary of a pipeline on `spec` may send on, by name:
    `carrier_models`'s, and the domain hop's ``rccl`` as ``rccl@domain``
    where the spec states it; what a pipeline's channel lookaheads are the
    least of (`lookaheads`)."""
    models = carrier_models(spec)
    domain = domain_carrier(spec)
    return models if domain is None else {**models, "rccl@domain": domain}


def lookaheads(models: dict[str, CarrierModel]) -> tuple[float, float]:
    """``(L_data, L_ack)``: the least carrier latency, and the least rendezvous
    fixed part, which a rendezvous outlasts after its receive is posted, less
    it. A non-positive either is refused."""
    for c, m in models.items():
        if not m.latency_s > 0:
            raise ValueError(f"the {c} carrier's latency_s is {m.latency_s!r}")
    l_data = min(m.latency_s for m in models.values())
    t_min = min(m.rendezvous_fixed_s for m in models.values())
    if not t_min > l_data:
        raise ValueError(
            f"T_min {t_min!r} is not above L_data {l_data!r}: a rendezvous would "
            "complete before its request reaches the receiver, so pp_ack has no "
            "positive lookahead"
        )
    return l_data, t_min - l_data


def gloo_wake(spec) -> tuple[float, float]:
    """``(wake_s, wake_rise_s)``, gloo's wake from a `MachineSpec`; a missing
    field is refused by name."""
    return tuple(spec.value(f"{PREFIX}.gloo.{f}") for f in ("wake_s", "wake_rise_s"))


def woken(wake, idle: float) -> float:
    """How long after its gloo parts complete a host blocked on them goes on,
    the pair having carried nothing for `idle` seconds before."""
    return wake[0] * -math.expm1(-idle / wake[1]) if idle > 0 else 0.0


def is_rendezvous(models, parts) -> bool:
    return any(not models[c].eager(n) for c, n, *_ in parts)


def recv_done(models, t_send: float, t_recv_posted: float, parts, gather=0.0):
    """``(done, end)``: the send's latest sender-side completion, and the
    receive's end, folding the parts in the receiver's order; a sharded part's
    all-gather takes `gather` seconds after it arrives."""
    r, done = t_recv_posted, -math.inf
    for c, n, *sharded in parts:
        m = models[c]
        if m.eager(n):
            sent = t_send + m.overhead_s + n * m.per_byte_s
            r = max(r, sent + m.latency_s)
            done = max(done, sent)
        else:
            pushed = m.eager_threshold_bytes * m.per_byte_s
            r = max(t_send, done, r - pushed) + m.rendezvous_s(n)
            done = max(done, r)
        if sharded:
            r += gather
    return done, r


def split(parts) -> tuple[list, list]:
    """A frame's ``gloo`` parts and its ``rccl`` parts."""
    return [p for p in parts if p[0] == "gloo"], [p for p in parts if p[0] != "gloo"]


def arrivals(models, frame, t_recv_posted: float):
    """``(sent, meta, end)`` of a ``pp_data`` frame: the ``gloo`` parts'
    sender-side completion, their arrival, and the ``rccl`` parts' after it,
    which are posted when the metadata has arrived."""
    gloo, tensors = split(frame["parts"])
    sent, meta = recv_done(models, frame["t_send"], t_recv_posted, gloo)
    return sent, meta, recv_done(models, frame["t_ready"], meta, tensors)[1]


class StageSends:
    """One stage loop's ``pp_data`` and ``pp_ack``, around its runner calls.

    `call` is the runner manager's own `call_func`; `__call__` stands in for
    it, and acts only on ``forward`` and ``flush_pp_send`` inside the run.
    `models` are the carriers of the boundary into this stage, which its
    receives price, and `out_models`, `models` when None, those of the
    boundary out of it, which its sends price (`boundary_models`): both ends
    of a boundary price it alike.
    """

    def __init__(
        self, rt, call, rank: int, pp: int, models, wake=(0.0, 1.0), out_models=None
    ) -> None:
        self.rt, self.call, self.models, self.wake = rt, call, models, wake
        self.out_models = models if out_models is None else out_models
        # The pipeline's LPs are this one's name with its stage's index swapped.
        engine = rt.me.name.rpartition("-pp")[0]

        def ch(a, b, kind):
            return f"{engine}-pp{a}->{engine}-pp{b}:{kind}#dp0"

        self.data_in = rank > 0 and ch(rank - 1, rank, "pp_data")
        self.ack_out = rank > 0 and ch(rank, rank - 1, "pp_ack")
        self.data_out = rank < pp - 1 and ch(rank, rank + 1, "pp_data")
        self.ack_in = rank < pp - 1 and ch(rank + 1, rank, "pp_ack")
        self.received = self.sent = 0
        self.pending = None  # the last send: ("ack", seq, _) or ("eager", done, held)
        self.tensors_done = -math.inf  # the previous frame received's rccl parts
        self.held = -math.inf  # the rccl parts' end of the send last waited for
        self.acked = -math.inf  # the gloo parts' end of the send last acked
        self.ipc = ipc_on()
        self.copy_free = -math.inf  # under PP_IPC: the copy stream's last copy's end
        self.slot_free = [-math.inf] * SLOTS  # each slot's release, device side
        self.acks = 0  # the acks read
        self.aux_in = -math.inf  # the rest of the input last received
        # EVENT_SYNC: this stage's sends' and releases' interprocess events.
        self.cadence = None
        if self.ipc and event_sync_on():
            slots, uses = ipc_constants()
            self.cadence = (
                EventCadence(slots, uses) if self.data_out else None,
                EventCadence(slots, uses) if self.data_in else None,
                slots,
            )
        self.aux_frame = False  # the frame last received carried an aux block
        # HOLD: this stage's two `_Retired` lists, each its retired events'
        # fence completions (`HostDeviceRecurrence` prices their reaps).
        self.hold = None
        if self.ipc and hold_on():
            slots, uses = ipc_constants()
            self.hold = {
                role: HoldCadence(slots, uses)
                for role in ("rx_ready", "rx_aux", "rx_consumed", "tx_ready", "tx_aux", "tx_consumed")
            }
            self.hold_slots = slots
            self.hold_rx: list = []
            self.hold_tx: list = []

    def __call__(self, name, *args, wait_out=False):
        if not self.rt.in_run or name not in ("forward", "flush_pp_send"):
            return self.call(name, *args, wait_out=wait_out)
        if name == "flush_pp_send":
            self.settle()
            return self.call(name, *args, wait_out=wait_out)
        if self.ipc:
            return self._ipc_forward(name, *args, wait_out=wait_out)
        if self.held is None:  # an eager send's rendezvous rccl part
            raise RuntimeError(
                f"{self.data_out}: no ack says when the last send's rccl parts end"
            )
        release = self.held
        if self.data_in:  # the tensors' arrival, no earlier than `held`
            args[0].compass_pp_host, release = self.receive(args[0])
        if release > -math.inf:
            args[0].compass_pp_release = release
        t0 = self.rt.now
        reply = self.call(name, *args, wait_out=wait_out)
        if self.data_out:
            ready_s, post_s, parts = reply.pp_send
            self.send(t0 + ready_s, parts)
            if post_s > 0:
                self.rt.advance_to(self.rt.now + post_s)
        return reply

    def _frame(self, kind: str, ch: str, seq: int) -> dict:
        """Receive (`ch`, `seq`) inline, then read its frame off the worker."""
        self.rt.receive(ch, seq)
        frame = self.call("recv_pp_frame", kind, wait_out=True)
        if frame["seq"] != seq:
            raise RuntimeError(f"{ch}: read frame {frame['seq']}, released {seq}")
        return frame

    def receive(self, batch) -> tuple:
        """``(called, meta)`` and the tensors' arrival, posted at `batch`'s prepare end.
        The tensors wait for the stage's device end, and leave once the previous
        frame's are done: one stream sends both. Each sharded tensor's
        all-gather is priced by the worker's cost backend."""
        from compass.engines.atom.runner.overrides import forward_shape

        seq, called = self.received, self.rt.now
        self.received += 1
        frame = self._frame("pp_data", self.data_in, seq)
        shape = forward_shape(batch)
        posted, device = self.call("pp_recv_posted", called, *shape, wait_out=True)
        gloo, tensors = split(frame["parts"])
        sent, meta = recv_done(self.models, frame["t_send"], posted, gloo)
        ready = max(frame["t_ready"], self.tensors_done)
        posted = max(meta, device, self.held)
        gather = 0.0
        if any(len(p) > 2 for p in tensors):
            rows = batch.total_tokens_num
            gather = self.call("pp_all_gather_s", rows, wait_out=True)
        self.tensors_done, end = recv_done(self.models, ready, posted, tensors, gather)
        if is_rendezvous(self.models, gloo):
            ack = {"seq": seq, "tensors_done": self.tensors_done, "gloo_done": sent}
            self.call("send_pp_frame", "pp_ack", ack, wait_out=True)
            self.rt.stamp_send(self.ack_out, sent)
        return (called, meta), end

    def send(self, ready: float, parts) -> None:
        """Send once the previous send's ``gloo`` parts are done: the metadata
        now, the tensors once the forward's device work, at `ready`, is done."""
        self.settle()
        seq, t_send = self.sent, self.rt.now
        self.sent += 1
        frame = {"seq": seq, "t_send": t_send, "t_ready": ready, "parts": parts}
        self.call("send_pp_frame", "pp_data", frame, wait_out=True)
        self.rt.stamp_send(
            self.data_out, t_send + self.rt.table.lookahead(self.data_out)
        )
        gloo, tensors = split(parts)
        if is_rendezvous(self.out_models, gloo):
            self.pending = ("ack", seq, None)
        else:
            done = None  # a rendezvous rccl part ends at the receiver's post
            if self.held is not None and not is_rendezvous(self.out_models, tensors):
                done = recv_done(
                    self.out_models, max(ready, self.held), ready, tensors
                )[0]
            self.pending = ("eager", arrivals(self.out_models, frame, t_send)[0], done)

    def settle(self) -> None:
        """Wait for the previous send's ``gloo`` parts: their ack if
        rendezvous, else their local end, and take its rccl parts' end as `held`."""
        pending, self.pending = self.pending, None
        if pending is None:
            return
        kind, at, self.held = pending
        if kind == "ack":
            entry, last = self.rt.now, self.acked
            ack = self._frame("pp_ack", self.ack_in, at)
            self.held, self.acked = ack["tensors_done"], ack["gloo_done"]
            if self.rt.now > entry and (late := woken(self.wake, self.acked - last)):
                self.rt.advance_to(self.rt.now + late)
        elif at > self.rt.now:
            self.rt.advance_to(at)

    # ---- under PP_IPC ----

    def _ipc_forward(self, name, *args, wait_out=False):
        """`__call__`'s forward under `PP_IPC`: the input's metadata holds the
        host and its first `IPC_LEAD` tensors' copy the device; the slot is
        freed at the forward's end, then the output is sent, its copy waiting
        for the input's rest as well as the device work."""
        if self.data_in:
            args[0].compass_pp_host, release = self._ipc_receive(args[0])
            args[0].compass_pp_release = release
        if self.cadence is not None:
            sending, receiving, slots = self.cadence
            made_send = sending is not None and sending.record(self.sent % slots)
            made_release = receiving is not None and receiving.record((self.received - 1) % slots)
            site = sync_site(sending is not None, made_send, made_release, self.aux_frame)
            if site is not None:
                args[0].compass_ipc_sync = site
        if self.hold is not None:
            args[0].compass_ipc_hold = self._hold_in()
        t0 = self.rt.now
        reply = self.call(name, *args, wait_out=wait_out)
        if self.hold is not None:
            lists = getattr(reply, "ipc_hold_lists", None)
            if lists is not None:
                rx, tx = lists
                self.hold_rx = list(rx) if rx is not None else self.hold_rx
                self.hold_tx = list(tx) if tx is not None else self.hold_tx
        if self.data_in:
            self._ipc_free(reply)
        if self.data_out:
            ready_s, post_s, parts = reply.pp_send
            self._ipc_send(max(t0 + ready_s, self.aux_in), parts)
            if post_s > 0:
                self.rt.advance_to(self.rt.now + post_s)
        return reply

    def _hold_in(self) -> dict:
        """`HOLD`: what this forward's runner prices its reaps with: the two
        lists (None for a side the stage lacks), the copy stream's tail (its
        last send's copies), and the events its receive and ``finish_aux``
        retire (``rx``: the opened ``ready``, and the ``consumed`` released in
        the receive when no aux block travels; ``aux``: the opened
        ``aux_ready`` and the ``consumed`` released at ``finish_aux``)."""
        rx = aux = 0
        if self.data_in:
            k = (self.received - 1) % self.hold_slots
            rx += self.hold["rx_ready"].record(k)
            if self.aux_frame:
                aux += self.hold["rx_aux"].record(k)
            released = self.hold["rx_consumed"].record(k)
            aux, rx = (aux + released, rx) if self.aux_frame else (aux, rx + released)
        return {
            "rx": list(self.hold_rx) if self.data_in else None,
            "tx": list(self.hold_tx) if self.data_out else None,
            "copy_free": self.copy_free if self.data_out else -math.inf,
            "retire": {"rx": rx, "aux": aux},
        }

    def _ipc_receive(self, batch) -> tuple:
        """``(called, meta)``, the metadata taken at `batch`'s prepare end as
        `receive` takes it, and the end of the copy of the input's first
        `IPC_LEAD` tensors into this stage's ring, which posts nothing."""
        from compass.engines.atom.runner.overrides import forward_shape

        seq, called = self.received, self.rt.now
        self.received += 1
        frame = self._frame("pp_data", self.data_in, seq)
        shape = forward_shape(batch)
        posted, _ = self.call("pp_recv_posted", called, *shape, wait_out=True)
        gloo, tensors = split(frame["parts"])
        if any(len(p) > 2 for p in tensors):
            raise RuntimeError(
                f"{self.data_in}: a sharded tensor crosses an IPC boundary, which "
                "ATOM runs at TP 1 only"
            )
        meta = recv_done(self.models, frame["t_send"], posted, gloo)[1]
        self.aux_frame = len(tensors) > IPC_LEAD
        lead, self.aux_in = frame["ipc"]
        return (called, meta), lead

    def _ipc_free(self, reply) -> None:
        """Free the slot the forward just run read, at its device end, on ``pp_ack``."""
        end = getattr(reply, "device_end", None)
        ack = {"seq": self.received - 1, "freed": self.rt.now if end is None else end}
        self.call("send_pp_frame", "pp_ack", ack, wait_out=True)
        self.rt.stamp_send(self.ack_out)

    def _ipc_send(self, ready: float, parts) -> None:
        """Send the metadata now, after the ack freeing this frame's slot, and
        the tensors' copies, from `ready`, the previous copies' end and the slot's
        release, whichever is latest, as the frame's ``ipc``: ``(lead, end)``."""
        seq = self.sent
        self.sent += 1
        self._read_acks(seq - SLOTS)
        tensors = split(parts)[1]
        before = self.copy_free
        start = max(ready, self.copy_free, self.slot_free[seq % SLOTS])
        lead, self.copy_free = ipc_copies(self.out_models["rccl"], start, tensors)
        if self.hold is not None:
            self._hold_send(seq, before, lead, self.copy_free, len(tensors) > IPC_LEAD)
        t_send = self.rt.now
        frame = {
            "seq": seq,
            "t_send": t_send,
            "t_ready": ready,
            "parts": parts,
            "ipc": (lead, self.copy_free),
        }
        self.call("send_pp_frame", "pp_data", frame, wait_out=True)
        self.rt.stamp_send(
            self.data_out, t_send + self.rt.table.lookahead(self.data_out)
        )

    def _hold_send(self, seq: int, before: float, lead: float, end: float, aux: bool) -> None:
        """`HOLD`: send `seq`'s retirements on the copy stream, each joining
        the sender's list at its fence's completion: the peer's ``consumed``
        before the copies, at `before` (its ack brings a new handle when the
        peer replaced it at frame ``seq - SLOTS``), ``ready`` after the first
        `IPC_LEAD` copies, at `lead`, ``aux_ready`` after the aux block's, at
        `end`."""
        k = seq % self.hold_slots
        if seq >= self.hold_slots and self.hold["tx_consumed"].record(k):
            self.hold_tx.append(before)
        if self.hold["tx_ready"].record(k):
            self.hold_tx.append(lead)
        if aux and self.hold["tx_aux"].record(k):
            self.hold_tx.append(end)

    def _read_acks(self, upto: int) -> None:
        """Read every ack released so far and each one through `upto`, waiting
        for those; an ack's slot is free from its ``freed``."""
        while True:
            seq = self.acks
            if seq > upto:
                with self.rt.lock:
                    if not self.rt.is_released(self.ack_in, seq):
                        return
            ack = self._frame("pp_ack", self.ack_in, seq)
            self.acks += 1
            self.slot_free[seq % SLOTS] = ack["freed"]


def install(engine, spec, ranks: int = 1) -> None:
    """Put `StageSends` in front of a pipeline stage's runner calls, and make
    the stage's bounded polls essential while it holds a send or KV work.
    Each boundary, into the stage and out of it, sends on `boundary_models`'s
    carriers, the stages `ranks` wide. Under `PP_QUIET` a later stage's empty
    bounded poll is quiet (`_quiet_polls`)."""
    from atom.utils import clock
    from compass.core.clock.authority import PP_QUIET

    rt = clock.installed()
    mgr = engine.runner_mgr
    rank = engine.pp_rank
    sends = StageSends(
        rt,
        mgr.call_func,
        rank,
        engine.pp_size,
        boundary_models(spec, rank - 1, ranks) if rank else carrier_models(spec),
        gloo_wake(spec),
        boundary_models(spec, rank, ranks),
    )
    mgr.call_func = sends
    rt.holds_work = lambda: sends.pending is not None or engine.has_pending_kv_work()
    transport = getattr(engine, "pp_transport", None)
    if engine.pp_rank > 0 and transport is not None:
        recv = transport.recv_metadata
        # A stage past the head of a pipeline only: on any other engine the
        # switch is a no-op (no floor, no own NER past the ceiling).
        if switch_on(PP_QUIET) and engine.pp_size > 1:
            recv = _quiet_polls(rt, recv)
        transport.recv_metadata = recv


def _quiet_polls(rt, recv_metadata):
    """Under ``COMPASS_PP_QUIET=1`` (`atom.compass.clock.authority.PP_QUIET`;
    unset, nothing changes), `recv_metadata` whose empty bounded poll is
    quiet: a later stage's idle pass (`PPEngineCoreProc._downstream_busy_loop`)
    polls the head's batch with ``timeout_ms`` above 0 only with no batch left
    to report, and its poll asks
    a daemon deadline alone only while it holds no send and no KV work
    (`install`'s `holds_work`). Such a stage sends nothing until a message is
    released to it: a batch it forwards comes on ``meta`` (and its tensors on
    ``pp_data``), a write it serves on ``kv_write_req``, a command on
    ``control``/``request``; its idle pass then polls its KV status, which is
    empty with no KV work, and flushes no send, as it holds none. So the
    poll's call states a send floor of ``+inf``: the authority takes the stage
    out of every LBTS until a message is released to it, and aborts the run on
    any send the stage logs under it (`ClockAuthority._register`). The floor
    is stated only once a grant carried the horizon, the authority's sign that
    it honours the floor, and the stage then answers more of its own NERs
    (`LPRuntime.next_event`)."""
    state = {"poll": False, "holds": True}
    holds_work = rt.holds_work

    def holds() -> bool:
        state["holds"] = held = bool(holds_work())
        return held

    def polled(*args, **kwargs):
        timeout = kwargs.get("timeout_ms", args[0] if args else None)
        state["poll"], state["holds"] = bool(timeout and timeout > 0), True
        try:
            return recv_metadata(*args, **kwargs)
        finally:
            state["poll"] = False

    def floor():
        quiet = state["poll"] and not state["holds"] and rt.horizon is not None
        return math.inf if quiet else None

    rt.holds_work = holds
    rt.floor_fn = floor
    return polled


def list_requestless(transport) -> list[int]:
    """Put a count in front of a pipeline head's metadata sends, `transport`'s,
    and return the list it fills as the head sends: the seq of each of the
    run's sends that holds no request, as each ``meta#pp<k>`` numbers it.
    ATOM's head sends such a batch for a KV connector's work alone
    (`PPEngineCoreProc._dispatch_connector_only_batch`), and a later stage
    runs no forward for it."""
    from atom.utils import clock

    rt = clock.installed()
    send, sent, listed = transport.send_metadata, itertools.count(), []

    def send_metadata(batch) -> None:
        if rt.in_run:  # a send outside the run takes no seq
            seq = next(sent)
            if not batch.req_ids:
                listed.append(seq)
        send(batch)

    transport.send_metadata = send_metadata
    return listed
