# SPDX-License-Identifier: MIT
"""A simulated run's Prometheus series, each LP's on its own clock.

Each engine LP, or DP member, and each frontend LP samples the instruments its
own processes hold at ATOM's metrics timer, from the start of its run
(`observe`, an observer of its runtime's lifecycle): an engine just before its
loop calls ``utility_handler.push_metrics``, from its own process's and its
workers' multiprocess files (`sample_engine`); a frontend just after its
refresh calls `AtomMetricsExporter.update`, from the families the exporter's
snapshot collector renders and its own process's files (`sample_frontend`).
A sample reads no other LP's process, and makes no clock call: one that moved
its LP's clock is refused. Each point carries the LP clock it was taken at,
seconds from the run's start.

Only `FAMILIES` is written, each family by the LP that observes it, each
series once per sample but those of `ONCE`, with the labels CI's scrape gives
the side's series (`Sampler`). The LP writes
its samples when it hands in for the last time, before its hand-in, as
OpenMetrics 1.0 under gzip, the file whole or not at all (`Sampler.write`),
having sampled once more with its timer's read at its last finite clock,
which replaces a point at that instant (`Sampler.final`).
"""

import functools
import glob
import gzip
import json
import math
import mmap
import os
import struct
from array import array
from pathlib import Path
from types import SimpleNamespace

from prometheus_client.metrics_core import Metric
from prometheus_client.multiprocess import MultiProcessCollector
from prometheus_client.openmetrics.exposition import ALLOWUTF8, generate_latest
from prometheus_client.samples import Sample

from compass.core import runtime

#: Each family a sampler writes, by the kind of LP whose sampler writes it, with
#: the class of its value: ``S`` state read when sampled, ``E`` a tally of
#: events, ``D`` a duration whose observation takes the simulated clock. A
#: family not here is written by no sampler, and one here by no other kind's:
#: every engine and worker process also holds the API server's latency
#: instruments, unobserved, made as the spawned process imports the server's
#: module.
FAMILIES = {
    "frontend": {
        # Its snapshot of its engines.
        "atom:scheduler_requests": "S",
        "atom:scheduler_kv_cache_blocks": "S",
        "atom:prefix_cache_cached_tokens": "E",
        "atom:prefix_cache_full_tokens": "E",
        "atom:prefix_cache_offload_tokens": "E",
        # Its DP router's `share_cache` decisions (`ShareCacheRouter.DECISIONS`),
        # the requests that named their rank, and each rank's requests.
        "atom:dp_share_cache_hit": "E",
        "atom:dp_share_cache_source_rank": "E",
        "atom:dp_share_cache_cold": "E",
        "atom:dp_share_cache_stale": "E",
        "atom:dp_route_explicit": "E",
        "atom:dp_requests_routed": "E",
        # Its own.
        "atom:time_to_first_token_seconds": "D",
        "atom:inter_token_latency_seconds": "D",
    },
    "engine": {
        # Its scheduler's.
        "atom:request_queue_time_seconds": "D",
        "atom:pd_kv_transfer_seconds": "D",
        "atom:decode_batch_size": "E",
        "atom:prefill_request_tokens": "E",
        "atom:prefill_batch_tokens": "E",
        "atom:prefill_context_tokens": "E",
        "atom:decode_context_tokens": "E",
        "atom:prefill_request_context_tokens": "S",
        "atom:decode_request_context_tokens": "S",
        # Its workers'.
        "atom:gpu_forward_seconds": "D",
        "atom:prefill_request_gpu_forward_seconds": "D",
    },
}
#: Families whose each series is written once, at the first sample that holds
#: it: a request's context length, set once per request.
ONCE = frozenset(
    {"atom:prefill_request_context_tokens", "atom:decode_request_context_tokens"}
)
#: The role CI's scrape gives a side's series, by its prefill-decode side.
ROLES = {"P": "prefill", "D": "decode", None: "standalone"}
#: The file an LP writes its series to, in the out_dir, by its hand-in name.
FILE = "metrics-{}.om.gz"
_EOF = b"# EOF\n"
#: A histogram's samples at one instant, in the order a point lists them.
_ORDER = {"_bucket": 0, "_count": 1, "_sum": 2}


class Sampler:
    """The series of the `FAMILIES` of `kind`, ``frontend`` or ``engine``, that
    LP runtime `rt`'s processes hold, labelled as CI's scrape labels its
    side's: ``job="atom"``, ``observer="api"``, the side's `role` and as
    ``instance`` the side's frontend LP."""

    def __init__(self, rt, kind: str, role: str, instance: str) -> None:
        self.rt, self.written = rt, FAMILIES[kind]
        self.labels = {"job": "atom", "observer": "api"}
        self.labels |= {"role": role, "instance": instance}
        # By family: its header, and by series its samples' names and labels
        # and its points, each a time then the samples' values in that order.
        self.families: dict[str, tuple[tuple, dict]] = {}
        # The read its LP's metrics timer last sampled with.
        self.read = None

    def sample(self, collect) -> None:
        """Take the families `collect()` returns at the LP's clock, while its
        run is on and its runtime is the one installed, and keep `collect` as
        the timer's read. Refused, as a reason of the LP's hand-in, when
        collecting moved the clock or called it."""
        rt = self.rt
        if not rt.in_run or runtime.installed() is not rt:
            return
        self.read = collect
        self._take(collect, rt.now)

    def final(self, t: float) -> None:
        """Sample once more with the timer's read, at the LP's last finite
        clock `t`: a series' point at `t` is replaced, not followed by a
        second. Nothing before the timer has sampled."""
        if self.read is not None:
            self._take(self.read, t, replace=True)

    def _take(self, collect, t: float, replace: bool = False) -> None:
        rt = self.rt
        now, calls = rt.now, rt.calls
        metrics = list(collect())
        if (rt.now, rt.calls) != (now, calls):
            why = f"sampling its Prometheus series moved or called its clock at {t}"
            rt.refusals.append(f"clock:{why}")
            raise RuntimeError(f"{rt.me}: {why}")
        for m in metrics:
            if m.name not in self.written:
                continue
            head = m.name, m.documentation, m.type, m.unit
            _, series = self.families.setdefault(m.name, (head, {}))
            for key, samples in _series(m):
                if key not in series:
                    labels = [(s.name, s.labels | self.labels) for s in samples]
                    series[key] = labels, array("d")
                elif m.name in ONCE:
                    continue
                labels, points = series[key]
                if replace and points and points[-len(labels) - 1] == t:
                    del points[-len(labels) - 1 :]
                points.append(t)
                points.extend(s.value for s in samples)

    def write(self, out: Path, lp: str) -> None:
        """Write the series to `FILE` for hand-in name `lp` in `out`, whole or
        not at all: OpenMetrics 1.0 under gzip, each family's series together,
        each series' points in time order."""
        path = out / FILE.format(lp)
        part = path.with_name(path.name + ".part")
        with gzip.open(part, "wb") as f:
            for head, series in self.families.values():
                family = Metric(*head)
                family.samples = [
                    s
                    for labels, points in series.values()
                    for s in _points(labels, points)
                ]
                f.write(_text(family))
            f.write(_EOF)
        part.replace(path)


def _text(family: Metric) -> bytes:
    """`family` in OpenMetrics text, less the end-of-file line."""
    one = SimpleNamespace(collect=lambda: [family])
    return generate_latest(one, escaping=ALLOWUTF8).removesuffix(_EOF)


def _series(m: Metric):
    """`m`'s samples by series, its labels less ``le``: a histogram's buckets
    in ascending order, then its count, then its sum."""
    by_series = {}
    for s in m.samples:
        key = tuple(sorted((k, v) for k, v in s.labels.items() if k != "le"))
        by_series.setdefault(key, []).append(s)
    cut = len(m.name)
    for key, samples in by_series.items():
        samples.sort(
            key=lambda s: (_ORDER.get(s.name[cut:], 0), float(s.labels.get("le", 0)))
        )
        yield key, samples


def _points(labels: list, points: array):
    """The samples of one series' `points`, each `labels` at its time."""
    step = len(labels) + 1
    for i in range(0, len(points), step):
        for (name, label), value in zip(labels, points[i + 1 : i + step]):
            yield Sample(name, label, value, points[i])


def _merged(pids) -> list:
    """The instruments of the `FAMILIES` in the multiprocess files of
    processes `pids`, as `MultiProcessCollector.merge` returns them."""
    return _FILES.merge(pids)


class _Files:
    """`MultiProcessCollector.merge` of the families `names`, each file's keys
    parsed once.

    `merge` parses every key of every file at every sample, and the files hold
    every instrument the process made, some a series a request. This reads
    what it reads: the same files in the same order, each entry's value and
    time where the file holds them, and builds `_read_metrics`' families from
    the entries of the families `names` alone, so `_accumulate_metrics`
    returns each of those families as `merge` does, and no other family. An
    entry's key and the offset of its value never move once written (a file
    only appends), so a file's entries are parsed once, past the bytes parsed
    at its last read. A file renamed over its name is another inode and is
    parsed anew; one deleted and made again may take the old inode's number
    and is not told apart, but nothing deletes these files before their
    directory goes, at its creator's exit
    (`atom.metrics.prometheus.metrics_directory`)."""

    def __init__(self, names) -> None:
        self.names = frozenset(names)
        # By path: the file's identity, the bytes parsed, and per entry the
        # offset of its value and its parsed key, None for a family not read.
        self.files: dict[str, tuple[tuple, int, list]] = {}
        # By family name and file type: whether `names` holds the family.
        self.wanted: dict[tuple, bool] = {}

    def merge(self, pids) -> list:
        directory = os.environ["PROMETHEUS_MULTIPROC_DIR"]
        files = [
            f for p in pids for f in glob.glob(os.path.join(directory, f"*_{p}.db"))
        ]
        metrics = {}
        for f in files:
            parts = os.path.basename(f).split("_")
            typ = parts[0]
            try:
                with open(f, "rb") as fp:
                    st = os.fstat(fp.fileno())
                    data = fp.read(mmap.PAGESIZE)
                    used = _INT.unpack_from(data, 0)[0]
                    if used > len(data):
                        data += fp.read(used - len(data))
            except FileNotFoundError:
                if typ == "gauge" and parts[1].startswith("live"):
                    continue
                raise
            entries = self._entries(f, (st.st_dev, st.st_ino), typ, data, used)
            for pos, parsed in entries:
                if parsed is None:
                    continue
                metric_name, name, labels_key, help_text = parsed
                value, timestamp = _TWO_DOUBLES.unpack_from(data, pos)
                metric = metrics.get(metric_name)
                if metric is None:
                    metric = Metric(metric_name, help_text, typ)
                    metrics[metric_name] = metric
                if typ == "gauge":
                    metric._multiprocess_mode = parts[1]
                    pid = parts[2][:-3]
                    metric.add_sample(
                        name, labels_key + (("pid", pid),), value, timestamp
                    )
                else:
                    metric.add_sample(name, labels_key, value)
        return list(MultiProcessCollector._accumulate_metrics(metrics, True))

    def _entries(self, path: str, ident: tuple, typ: str, data, used: int) -> list:
        """`path`'s entries, those past the bytes parsed before parsed now."""
        known = self.files.get(path)
        if known is None or known[0] != ident or known[1] > used:
            known = (ident, 8, [])
        _, pos, entries = known
        while pos < used:
            encoded_len = _INT.unpack_from(data, pos)[0]
            if encoded_len + pos > used:
                raise RuntimeError("Read beyond file size detected, file is corrupted.")
            pos += 4
            key = data[pos : pos + encoded_len].decode("utf-8")
            pos += encoded_len + (8 - (encoded_len + 4) % 8)
            metric_name, name, labels, help_text = json.loads(key)
            want = self.wanted.get((metric_name, typ))
            if want is None:
                want = Metric(metric_name, help_text, typ).name in self.names
                self.wanted[(metric_name, typ)] = want
            parsed = None
            if want:
                parsed = (metric_name, name, tuple(sorted(labels.items())), help_text)
            entries.append((pos, parsed))
            pos += 16
        self.files[path] = (ident, pos, entries)
        return entries


#: A file's used bytes and an entry's key length, and an entry's value and
#: time, as `prometheus_client.mmap_dict` packs them.
_INT, _TWO_DOUBLES = struct.Struct("i"), struct.Struct("dd")
#: This process's reader of its multiprocess files: every kind's families,
#: since a sampler keeps only its own kind's (`Sampler._take`).
_FILES = _Files(name for kind in FAMILIES.values() for name in kind)


def sample_engine(sampler: Sampler) -> None:
    """Have this process's engine sample its own process's and its workers'
    files just before each ``push_metrics`` its loop calls, which sets off its
    workers' polls without waiting for them."""
    from atom.model_engine.engine_utility import EngineUtilityHandler

    push = EngineUtilityHandler.push_metrics

    @functools.wraps(push)
    def pushed(self, *args, **kwargs):
        pids = [os.getpid(), *(p.pid for p in self.runner_mgr.procs)]
        sampler.sample(lambda: _merged(pids))
        return push(self, *args, **kwargs)

    EngineUtilityHandler.push_metrics = pushed


def sample_frontend(sampler: Sampler) -> None:
    """Have this process's `AtomMetricsExporter` sample just after each
    ``update``: the snapshot families it renders, and this process's files."""
    from atom.metrics.exporter import AtomMetricsExporter

    update = AtomMetricsExporter.update
    names = {f + suffix for f in FAMILIES["frontend"] for suffix in ("", "_total")}
    pid = os.getpid()

    @functools.wraps(update)
    def updated(self, snapshot) -> None:
        update(self, snapshot)
        snapshot_families = self.registry.restricted_registry(names)
        sampler.sample(lambda: [*snapshot_families.collect(), *_merged([pid])])

    AtomMetricsExporter.update = updated


def observe(rt, kind: str, role: str, instance: str, lp: str, out: Path) -> None:
    """Observe LP runtime `rt`'s lifecycle for the series of its `kind` LP,
    ``frontend`` or ``engine``, labelled for `role` and `instance` (`Sampler`):
    at the start of its run, sample at ATOM's metrics timer from then on
    (`sample_frontend`, `sample_engine`); before its last hand-in, sample once
    more at its last finite clock, or the clock it held before its ``+inf``
    grant, and write the series to `FILE` for hand-in name `lp` in `out`. A
    final sample that raises fails the run, the series written first."""
    sampler = Sampler(rt, kind, role, instance)
    hook = {"frontend": sample_frontend, "engine": sample_engine}[kind]
    rt.observe(runtime.START, lambda rt: hook(sampler))

    def hand_in(rt) -> None:
        t = rt.now if rt.now < math.inf else rt.before_inf
        try:
            sampler.final(t)
        except Exception as e:
            raise RuntimeError(f"metrics:{lp} final sample at {t} raised {e!r}") from e
        finally:
            sampler.write(out, lp)

    rt.observe(runtime.HAND_IN, hand_in)
