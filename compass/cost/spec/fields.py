# SPDX-License-Identifier: MIT
"""The schema as data: every field the machine spec has, and what it may hold.

The table is the schema, so a key with no row here is refused wherever it sits.

**A spec-peak number is marked, and its derate is derived from the mark.**
`closed()` adds a derate to the block of every field marked `peak`, and one per
format to `device.compute.derate` for the compute rates, so a peak cannot be
added without the haircut that makes it achievable. A derate is attainable over
datasheet; the derate of an optional peak is owed exactly when its peak is
stated (`Field.of`).

**A checked value is the spec's own.** Every kind returns a copy, so a frozen
spec's digest cannot move when the caller's document does.

**Types are checked positively.** A count is an `int` that is not a `bool`, a
quantity is a positive real, a derate is a fraction in (0, 1], and a bandwidth
curve is `[bytes, bytes per second]` points, both rising with the bytes.

Every field is required except the optional provenance fields, `fp32_flops`,
`fp4_flops` and their derates, the bandwidth curve, the kernel and profiler
floors, the pipeline send terms, a link's `link_setup_s` (zero when absent) and
`nic_bandwidth_bytes_per_s` (no NIC shared when absent) and
`slot_bandwidth_bytes_per_s` (the slot at the link's rate when absent), the
fields a capture without a driver answers for the card, the
`inter_node` link, which only a run across nodes reads, the
`host_link` pair, `device.ptl`, the cards' PTL state (`disabled` when
absent), and `interconnect.network_card` (RCCL finds no AINIC when absent). An engine start's memory readings are no field here: `compass measure
memory` publishes them per configuration, as a `memory_readings` entry.

**Every field says where it came from.** `provenance.origin` is one of
`ORIGINS`. A document of several origins says `mixed` and states
`provenance.origins`, as `layers.composed` writes it: one entry per field, holding the field's origin and, on
a probed field, the subject the probe ran on (`SUBJECT`).
"""

import enum
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from compass.cost.json_file import finite

from .rules import Rule, SpecRefusal


class Kind(enum.Enum):
    """What a field may hold."""

    TEXT = "text"
    COUNT = "count"
    BYTES = "bytes"  # a size in bytes, zero included
    CURVE = "curve"  # [bytes, bytes per second] points, monotone in bytes
    DERATE_CURVE = "derate curve"  # [bytes, derate] points, monotone in bytes
    QUANTITY = "quantity"
    DERATE = "derate"
    NAMES = "names"
    ORIGIN = "origin"
    SUBJECT = "subject"
    ORIGINS = "origins"
    MAP = "map"  # {name: version}, at least one entry
    VENDOR = "vendor"
    CAPABILITY = "capability"  # [major, minor]


VENDORS = ("amd", "nvidia")
#: The block of a pipeline stage's send terms, one block per carrier; the
#: schema's rows stand for any carrier under the name `CARRIER`.
PP = "interconnect.intra_node.pp"
CARRIER = "<carrier>"
#: The device properties a capture without a driver answers, by the names
#: torch's device properties give them.
PROPERTIES = (
    "total_memory",
    "warp_size",
    "max_threads_per_multi_processor",
    "L2_cache_size",
    "regs_per_multiprocessor",
    "shared_memory_per_block",
)
#: Where a value came from; `mixed` describes a document, never one field.
ORIGINS = ("datasheet", "probed", "assumed", "mixed")
#: What a probe ran on, any of which it may state. `record` is the digest of
#: the record of the run it read, `sha256:` over the server log.
SUBJECT = {
    "model": Kind.TEXT,
    "width": Kind.COUNT,
    "source_root": Kind.TEXT,
    "record": Kind.TEXT,
}
#: A probed number's spread over its probe's records: the p10 and the p90.
BAND = ("p10", "p90")


@dataclass(frozen=True, slots=True)
class Field:
    """One field of the schema: where it sits, what it holds, and its role.
    An `exact` field is a reading that does not vary, so it states no band."""

    path: str
    kind: Kind
    peak: bool = False
    required: bool = True
    exact: bool = False
    #: On the derate of an optional peak, that peak's path.
    of: str = ""

    @property
    def block(self) -> str:
        """The dotted path of the block this field sits in, or the empty string."""
        return self.path.rpartition(".")[0]

    @property
    def derate(self) -> str:
        """The path of the derate this spec-peak number obliges: its block's,
        or for a compute rate its format's, `device.compute.derate.bf16`."""
        if self.block == "device.compute":
            leaf = self.path.rpartition(".")[2].removesuffix("_flops")
            return f"{self.block}.derate.{leaf}"
        return f"{self.block}.derate" if self.block else "derate"


def closed(fields: tuple[Field, ...]) -> tuple[Field, ...]:
    """The declared fields plus the derate each spec-peak number obliges."""
    derates: dict[str, Field] = {}
    for field in fields:
        if field.peak:
            derates.setdefault(field.derate, field)
    return fields + tuple(
        Field(
            path,
            Kind.DERATE,
            required=peak.required,
            of="" if peak.required else peak.path,
        )
        for path, peak in derates.items()
    )


#: The machine spec, one row per field, in the order a document reads.
FIELDS = (
    Field("schema_version", Kind.COUNT),
    Field("name", Kind.TEXT),
    Field("provenance.authored_by", Kind.TEXT),
    Field("provenance.date", Kind.TEXT),
    Field("provenance.origin", Kind.ORIGIN),
    Field("provenance.subject", Kind.SUBJECT, required=False),
    Field("provenance.origins", Kind.ORIGINS, required=False),
    Field("provenance.fragments", Kind.NAMES, required=False),
    Field("provenance.notes", Kind.TEXT, required=False),
    Field("device.vendor", Kind.VENDOR),
    Field("device.name", Kind.TEXT),
    Field("device.arch", Kind.TEXT),
    Field("device.count_per_node", Kind.COUNT),
    Field("device.ptl", Kind.TEXT, required=False),
    # What a capture without a driver answers for the card, as its runtime
    # reports it: the product name, compute units, (major, minor) capability,
    # architecture revision (0 when absent) and device properties.
    Field("device.product_name", Kind.TEXT, required=False),
    Field("device.compute_units", Kind.COUNT, required=False),
    Field("device.capability", Kind.CAPABILITY, required=False),
    Field("device.revision", Kind.COUNT, required=False),
    *(
        Field(f"device.properties.{name}", Kind.COUNT, required=False)
        for name in PROPERTIES
    ),
    Field("device.memory.capacity_bytes", Kind.QUANTITY, exact=True),
    Field("device.memory.bandwidth_bytes_per_s", Kind.QUANTITY, peak=True),
    # Attainable bytes per second by bytes moved: the fastest of a read-only,
    # a write-only and a copy sweep at each size.
    Field("device.memory.bandwidth_curve", Kind.CURVE, required=False),
    Field("device.compute.fp32_flops", Kind.QUANTITY, peak=True, required=False),
    Field("device.compute.bf16_flops", Kind.QUANTITY, peak=True),
    Field("device.compute.fp8_flops", Kind.QUANTITY, peak=True),
    Field("device.compute.fp4_flops", Kind.QUANTITY, peak=True, required=False),
    # An empty kernel replayed in a graph: the device's floor on one kernel.
    Field("device.kernel_floor_s", Kind.QUANTITY, required=False),
    # What ATOM's kineto profiler records for a queued kernel shorter than it.
    Field("device.profiler_floor_s", Kind.QUANTITY, required=False),
    # The stack the constants are pinned to, `{name: version}`.
    Field("device.software_pinned_to", Kind.MAP),
    Field("interconnect.intra_node.topology", Kind.TEXT),
    Field("interconnect.intra_node.domain_devices", Kind.COUNT),
    Field(
        "interconnect.intra_node.link_bandwidth_bytes_per_s", Kind.QUANTITY, peak=True
    ),
    Field("interconnect.intra_node.link_latency_s", Kind.QUANTITY),
    Field("interconnect.intra_node.link_setup_s", Kind.QUANTITY, required=False),
    # What the KV writes into one NIC reach together (attained, not a peak):
    # stated, they share it (kv/transfer.py `SharedNic`); absent, they do not.
    Field(
        "interconnect.intra_node.nic_bandwidth_bytes_per_s",
        Kind.QUANTITY,
        required=False,
    ),
    # What a transfer's state slot write attains on its own (attained, not a peak):
    # stated, the slot moves at it (kv_transfer.py `TransferModel`); absent, at the
    # link's rate as the blocks do.
    Field(
        "interconnect.intra_node.slot_bandwidth_bytes_per_s",
        Kind.QUANTITY,
        required=False,
    ),
    # A pipeline stage's send, per carrier the engine names; a pipeline run
    # requires its carrier's.
    *(
        Field(f"{PP}.{CARRIER}.{name}", kind, required=False)
        for name, kind in (
            ("eager_threshold_bytes", Kind.BYTES),
            ("latency_s", Kind.QUANTITY),
            ("overhead_s", Kind.QUANTITY),
            ("per_byte_s", Kind.QUANTITY),
            ("rendezvous_fixed_s", Kind.QUANTITY),
            # How late a host blocked on a part goes on after it completes.
            ("wake_s", Kind.QUANTITY),
            ("wake_rise_s", Kind.QUANTITY),
        )
    ),
    Field(
        "interconnect.inter_node.link_bandwidth_bytes_per_s",
        Kind.QUANTITY,
        peak=True,
        required=False,
    ),
    Field("interconnect.inter_node.link_latency_s", Kind.QUANTITY, required=False),
    Field("interconnect.inter_node.link_setup_s", Kind.QUANTITY, required=False),
    Field(
        "interconnect.inter_node.nic_bandwidth_bytes_per_s",
        Kind.QUANTITY,
        required=False,
    ),
    # What a transfer's state slot write attains on its own (attained, not a peak):
    # stated, the slot moves at it (kv_transfer.py `TransferModel`); absent, at the
    # link's rate as the blocks do.
    Field(
        "interconnect.inter_node.slot_bandwidth_bytes_per_s",
        Kind.QUANTITY,
        required=False,
    ),
    # How a pipelined prefill stage serves its KV writes under load (attained,
    # fitted on a record's writes; kv_transfer.py `ServeModel`): stated, all of
    # them, each stage times its own writes on its device's queue; absent, the
    # writes ride the link's lone-write law.
    Field("interconnect.inter_node.serve_chunk_bytes", Kind.COUNT, required=False),
    *(
        Field(f"interconnect.inter_node.serve_{name}", Kind.QUANTITY, required=False)
        for name in (
            "call_bandwidth_bytes_per_s",
            "call_s",
            "gather_s",
            "gather_one_s",
            "stagger_s",
        )
    ),
    # A share in (0, 1] of a device backlog, not a peak's derate.
    Field("interconnect.inter_node.serve_device_wait", Kind.QUANTITY, required=False),
    # The device-to-host copy an lmcache server's stores and loads ride, as a
    # copy reaches it (not a peak); a run with an lmcache server requires it.
    Field(
        "interconnect.host_link.bandwidth_bytes_per_s", Kind.QUANTITY, required=False
    ),
    Field("interconnect.host_link.latency_s", Kind.QUANTITY, required=False),
    # `ainic` where RCCL takes a node's network cards for AMD's AINIC.
    Field("interconnect.network_card", Kind.TEXT, required=False),
)

SCHEMA = closed(FIELDS)
BY_PATH = {field.path: field for field in SCHEMA}
#: Every dotted prefix of a declared path, so a document can be walked into.
BLOCKS = frozenset(
    path.rsplit(".", index + 1)[0]
    for path in BY_PATH
    for index in range(path.count("."))
)
SCHEMA_VERSION = 1


def generic(path: str) -> str:
    """The schema's path for a stated one: a carrier's name read as `CARRIER`."""
    if not path.startswith(f"{PP}."):
        return path
    _, dot, rest = path.removeprefix(f"{PP}.").partition(".")
    return f"{PP}.{CARRIER}{dot}{rest}"


def field_at(path: str) -> Field | None:
    """The schema's row for a stated path, at that path, or None."""
    field = BY_PATH.get(generic(path))
    return None if field is None else replace(field, path=path)


def stated_fields(paths) -> list[Field]:
    """The schema's rows, in table order, a carrier's once per carrier among
    the stated `paths`."""
    carriers = dict.fromkeys(
        p.removeprefix(f"{PP}.").partition(".")[0]
        for p in paths
        if p.startswith(f"{PP}.")
    )
    return [
        replace(field, path=field.path.replace(CARRIER, carrier))
        for field in SCHEMA
        for carrier in (carriers if CARRIER in field.path else (CARRIER,))
    ]


def _refuse(path: str, wanted: str, value: object) -> None:
    raise SpecRefusal(
        Rule.SHAPE,
        f"`{path}` holds {value!r}, which is not {wanted}",
        f"write {wanted} there",
    )


def origin(value: object, path: str, *, of_a_field: bool = False) -> str:
    """An origin as written, or a refusal; one field's origin is never `mixed`."""
    allowed = ORIGINS[:-1] if of_a_field else ORIGINS
    if value not in allowed:
        raise SpecRefusal(
            Rule.SHAPE,
            f"`{path}` holds {value!r}, which is not an origin",
            f"write one of {', '.join(allowed)}; an origin nobody defined says "
            "nothing about where a value came from",
        )
    return value


def _subject(value: object, path: str) -> dict:
    if not isinstance(value, Mapping) or not value or not set(value) <= set(SUBJECT):
        _refuse(path, f"a mapping of some of {', '.join(SUBJECT)}", value)
    return {k: check(Field(k, SUBJECT[k]), v, f"{path}.{k}") for k, v in value.items()}


def _origins(value: object, path: str) -> dict:
    if not isinstance(value, Mapping):
        _refuse(path, "a mapping from field to origin", value)
    origins = {}
    for label, entry in value.items():
        where = f"{path}[{label}]"
        if not isinstance(entry, Mapping) or "origin" not in entry:
            _refuse(where, "a mapping holding an `origin`", entry)
        stated = origin(entry["origin"], f"{where}.origin", of_a_field=True)
        subject = {k: held for k, held in entry.items() if k not in ("origin", *BAND)}
        if (subject or set(BAND) & set(entry)) and stated != "probed":
            _refuse(where, "a probed field, the only kind with a subject", entry)
        origins[label] = {
            "origin": stated,
            **(_subject(subject, where) if subject else {}),
            **_band(entry, where),
        }
    return origins


def _band(entry: Mapping, where: str) -> dict:
    """An entry's `BAND`, both ends or neither, each `p10` at most its `p90`."""
    if not set(BAND) & set(entry):
        return {}
    pair = entry.get("p10"), entry.get("p90")
    number = all(type(e) in (int, float) and finite(e) for e in pair)
    if not number or pair[0] > pair[1]:
        _refuse(where, "a band, a `p10` at most its `p90`, both finite", entry)
    return {end: entry[end] for end in BAND}


def check(field: Field, value: object, path: str) -> object:
    """The value as the schema keeps it, or a refusal naming what was wanted."""
    kind = field.kind
    if kind is Kind.ORIGIN:
        return origin(value, path)
    if kind is Kind.SUBJECT:
        return _subject(value, path)
    if kind is Kind.ORIGINS:
        return _origins(value, path)
    if kind is Kind.TEXT:
        if not isinstance(value, str) or not value.strip():
            _refuse(path, "a non-empty string", value)
        return value
    numeric = kind in (Kind.COUNT, Kind.BYTES, Kind.QUANTITY)
    if numeric and isinstance(value, int | float) and not finite(value):
        _refuse(path, "a finite number a float can hold", value)
    if kind is Kind.COUNT:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            _refuse(path, "a positive whole number", value)
        return value
    if kind is Kind.BYTES:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            _refuse(path, "a whole number of bytes", value)
        return value
    if kind in (Kind.CURVE, Kind.DERATE_CURVE):
        held = "B/s" if kind is Kind.CURVE else "derate"
        listed = isinstance(value, Sequence) and not isinstance(value, (str, bytes))
        if not listed or not value:
            _refuse(path, f"a list of [bytes, {held}] points", value)
        points = []
        for index, point in enumerate(value):
            where = f"{path}[{index}]"
            pair = isinstance(point, Sequence) and not isinstance(point, (str, bytes))
            if not pair or len(point) != 2:
                _refuse(where, f"a [bytes, {held}] point", point)
            size = check(Field(where, Kind.COUNT), point[0], f"{where}[0]")
            rate = check(Field(where, Kind.QUANTITY), point[1], f"{where}[1]")
            if points and (size <= points[-1][0] or rate < points[-1][1]):
                raise SpecRefusal(
                    Rule.SHAPE,
                    f"`{path}` goes from {points[-1][1]!r} {held} at "
                    f"{points[-1][0]} B to {rate!r} {held} at {size} B, which is "
                    "not monotone in bytes",
                    "list the points by rising size, each at least the value "
                    "of the smaller transfer before it",
                )
            points.append([size, rate])
        return tuple(points)
    if kind is Kind.QUANTITY:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            _refuse(path, "a positive number", value)
        return value
    if kind is Kind.DERATE:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _refuse(path, "a fraction in (0, 1]", value)
        if not 0 < value <= 1:
            raise SpecRefusal(
                Rule.DERATE,
                f"`{path}` is {value!r}, which is not a fraction in (0, 1]",
                "a derate is the declared gap between a spec-peak number and "
                "what a kernel reaches, so it can shrink a peak and never grow it",
            )
        return value
    if kind is Kind.MAP:
        named = isinstance(value, Mapping) and value
        if not named or not all(
            isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip()
            for k, v in value.items()
        ):
            _refuse(path, "a mapping of at least one name to its version", value)
        return dict(value)
    if kind is Kind.VENDOR:
        if value not in VENDORS:
            _refuse(path, f"one of {', '.join(VENDORS)}", value)
        return value
    if kind is Kind.CAPABILITY:
        pair = isinstance(value, Sequence) and not isinstance(value, (str, bytes))
        if (
            not pair
            or len(value) != 2
            or not all(
                isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value
            )
            or value[0] == 0
        ):
            _refuse(path, "a [major, minor] capability", value)
        return tuple(value)
    if kind is Kind.NAMES:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            _refuse(path, "a list of names", value)
        for name in value:
            if not isinstance(name, str) or not name.strip():
                _refuse(path, "a list of non-empty strings", value)
        return tuple(value)
