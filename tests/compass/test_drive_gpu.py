# SPDX-License-Identifier: MIT
"""A GPU command's checks before and after its run, with `rocm-smi` and
`rocminfo` planted first on PATH, so these need no GPU. The planted `rocm-smi`
prints its N-th process listing on its N-th call and the last one after that.
`quiet` runs a planted `preflight.sh` that only exits with a given code; the
`preflight.sh` tests run the real one, whose census reads this container's
load, so they assert on its output, not its exit."""

import argparse
import os
import shutil
import subprocess
from contextlib import nullcontext

import pytest

from compass.cost import node as cost_node
from compass.cost.node import GpuRefusal, add_gpu_flag, hip_visible
from compass.engines.atom.drive import gpu as drive_gpu
from compass.engines.atom.drive.gpu import PREFLIGHT, quiet
from compass.tools.drive.gpu import smi_gpus

FREE = "No KFD PIDs currently running\n"
#: As an MI308X node's rocm-smi prints it, a process on GPU 7 added; a process on no
#: GPU has no list after its line.
LISTING = """\
KFD process information:
PID    \tPROCESS NAME\tGPU(s)\tVRAM USED\tSDMA USED\tCU OCCUPANCY\t
3362894\tpython      \t0     \t0        \t0        \t0           \t
4242\tpython      \t1     \t1073741824\t0        \t0           \t
================================== GPUs Indexed by PID ===================================
PID 3362894 is using 0 DRM device(s)
PID 4242 is using 1 DRM device(s):
7
"""
EIGHT = (0, 1, 2, 3, 4, 5, 6, 7)
#: `rocm-smi --showhw` on an MI308X node, whose GPUs' KFD nodes run in
#: rocm-smi's order, so each GPU's HIP ordinal is its rocm-smi index.
SHOWHW = """\


====================================== ROCm System Management Interface ======================================
=========================================== Concise Hardware Info ============================================
GPU  NODE  DID     GUID   GFX VER  GFX RAS  SDMA RAS  UMC RAS  VBIOS             BUS           PARTITION ID
0    2     0x74a2  63420  gfx942   ENABLED  ENABLED   ENABLED  113-M3080202-101  0000:0A:00.0  0
1    3     0x74a2  61531  gfx942   ENABLED  ENABLED   ENABLED  113-M3080202-101  0000:80:00.0  0
2    4     0x74a2  60224  gfx942   ENABLED  ENABLED   ENABLED  113-M3080202-101  0000:A4:00.0  0
3    5     0x74a2  50797  gfx942   ENABLED  ENABLED   ENABLED  113-M3080202-101  0000:C8:00.0  0
4    6     0x74a2  61984  gfx942   ENABLED  ENABLED   ENABLED  113-M3080202-101  0001:0B:00.0  0
5    7     0x74a2  62919  gfx942   ENABLED  ENABLED   ENABLED  113-M3080202-101  0001:81:00.0  0
6    8     0x74a2  61148  gfx942   ENABLED  ENABLED   ENABLED  113-M3080202-101  0001:A5:00.0  0
7    9     0x74a2  50161  gfx942   ENABLED  ENABLED   ENABLED  113-M3080202-101  0001:C9:00.0  0
==============================================================================================================
============================================ End of ROCm SMI Log =============================================
"""
#: The same on an MI355X node, where they do not: HIP device 0 is
#: rocm-smi GPU 3 (bus 0x75, KFD node 2), and rocm-smi GPUs 0 and 1 are HIP
#: devices 1 and 3.
MI355X_HW = """\


======================================== ROCm System Management Interface ========================================
============================================= Concise Hardware Info ==============================================
GPU  NODE  DID     GUID   GFX VER  GFX RAS  SDMA RAS  UMC RAS  VBIOS                 BUS           PARTITION ID
0    3     0x75a3  42583  gfx950   ENABLED  ENABLED   ENABLED  113-M355-01-1K1-030A  0000:05:00.0  0
1    5     0x75a3  27226  gfx950   ENABLED  ENABLED   ENABLED  113-M355-01-1K1-030A  0000:15:00.0  0
2    4     0x75a3  36479  gfx950   ENABLED  ENABLED   ENABLED  113-M355-01-1K1-030A  0000:65:00.0  0
3    2     0x75a3  17010  gfx950   ENABLED  ENABLED   ENABLED  113-M355-01-1K1-030A  0000:75:00.0  0
4    7     0x75a3  1590   gfx950   ENABLED  ENABLED   ENABLED  113-M355-01-1K1-030A  0000:85:00.0  0
5    9     0x75a3  51771  gfx950   ENABLED  ENABLED   ENABLED  113-M355-01-1K1-030A  0000:95:00.0  0
6    8     0x75a3  11806  gfx950   ENABLED  ENABLED   ENABLED  113-M355-01-1K1-030A  0000:E5:00.0  0
7    6     0x75a3  57875  gfx950   ENABLED  ENABLED   ENABLED  113-M355-01-1K1-030A  0000:F5:00.0  0
==================================================================================================================
=============================================== End of ROCm SMI Log ===============================================
"""
#: A ten-GPU `rocm-smi --showhw` row set: rocm-smi GPU g on KFD node g + 2.
TEN = "".join(f"{g}    {g + 2}     0x74a2  gfx942\n" for g in range(10))

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _plant(tmp_path, monkeypatch, *listings, preflight_rc=0):
    # The planted rocm-smi's GPUs, whatever ROCm mask the session runs under.
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for i, text in enumerate(listings):
        (bindir / f"listing{i}").write_text(text)
    calls = bindir / "calls"
    (bindir / "showhw").write_text(SHOWHW)
    (bindir / "rocm-smi").write_text(f"""#!/bin/bash
case "$*" in *--showhw*) cat {bindir}/showhw;;
*--showpids*)
    n=$(cat {calls} 2>/dev/null || echo 0); echo $((n + 1)) > {calls}
    f={bindir}/listing$n; [ -e "$f" ] || f={bindir}/listing{len(listings) - 1}
    cat "$f";;
esac
""")
    (bindir / "rocminfo").write_text("#!/bin/sh\n")
    for tool in ("rocm-smi", "rocminfo"):
        (bindir / tool).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    flight = tmp_path / "preflight.sh"
    flight.write_text(f"echo PREFLIGHT_RC={preflight_rc}\nexit {preflight_rc}\n")
    monkeypatch.setattr(drive_gpu, "PREFLIGHT", flight)
    out = tmp_path / "out"
    out.mkdir()
    return out


def test_a_foreign_pid_on_gpu_7_refuses_before_the_run_starts(tmp_path, monkeypatch):
    out = _plant(tmp_path, monkeypatch, LISTING)
    started = []
    with pytest.raises(GpuRefusal) as refused, quiet(EIGHT, out):
        started.append(True)
    assert str(refused.value) == (
        "GPU 7 has PID 4242 on it before the run, so it was not started"
    )
    assert not started
    assert (out / "gpu_before.txt").read_text() == LISTING
    assert "PREFLIGHT_RC=0" in (out / "preflight_before.txt").read_text()
    assert not (out / "gpu_after.txt").exists()


def test_a_process_on_an_unnamed_gpu_leaves_the_run_alone(tmp_path, monkeypatch):
    out = _plant(tmp_path, monkeypatch, LISTING)
    with quiet((0, 6), out):
        pass
    assert (out / "gpu_before.txt").read_text() == LISTING
    assert (out / "gpu_after.txt").read_text() == LISTING


def test_a_process_on_a_named_gpu_at_the_stop_fails_the_run(tmp_path, monkeypatch):
    out = _plant(tmp_path, monkeypatch, FREE, LISTING)
    ran = []
    after = "^GPU 7 has PID 4242 on it after the run, so it fails$"
    with pytest.raises(GpuRefusal, match=after), quiet((6, 7), out):
        ran.append(True)
    assert ran
    assert (out / "gpu_before.txt").read_text() == FREE
    assert (out / "gpu_after.txt").read_text() == LISTING


def test_the_stop_is_checked_however_the_run_ends(tmp_path, monkeypatch):
    out = _plant(tmp_path, monkeypatch, FREE)
    with pytest.raises(KeyboardInterrupt), quiet((7,), out):
        raise KeyboardInterrupt
    assert (out / "gpu_after.txt").read_text() == FREE


def test_a_failed_preflight_refuses_before_any_listing(tmp_path, monkeypatch):
    out = _plant(tmp_path, monkeypatch, FREE, preflight_rc=1)
    failed = "^preflight.sh failed before the run"
    with pytest.raises(GpuRefusal, match=failed), quiet((7,), out):
        pytest.fail("the run started")
    assert "PREFLIGHT_RC=1" in (out / "preflight_before.txt").read_text()
    assert not (out / "gpu_before.txt").exists()


def test_the_gpu_flag_is_required_and_has_no_default(capsys):
    parser = argparse.ArgumentParser()
    add_gpu_flag(parser)
    assert parser.parse_args(["--gpu", "6,7"]).gpu == (6, 7)
    for argv in ([], ["--gpu", ""], ["--gpu", "7,7"], ["--gpu", "a"]):
        with pytest.raises(SystemExit):
            parser.parse_args(argv)
    assert "--gpu" in capsys.readouterr().err


@pytest.mark.parametrize(
    "table, gpus, hip",
    [(SHOWHW, (0, 1), "0,1"), (MI355X_HW, (0, 1), "1,3"), (MI355X_HW, (7, 3), "4,0")],
)
def test_a_gpu_s_hip_ordinal_is_its_kfd_node_s_rank(
    tmp_path, monkeypatch, table, gpus, hip
):
    _plant(tmp_path, monkeypatch, FREE)
    (tmp_path / "bin" / "showhw").write_text(table)
    assert hip_visible(gpus) == hip


#: `rocm-smi --showuniqueid` on `MI355X_HW`'s node, as another MI355X node prints it.
MI355X_UNIQUE = """\


============================ ROCm System Management Interface ============================
======================================= Unique ID ========================================
GPU[0]\t\t: Unique ID: 0xb9ebac5f14bf98f1
GPU[1]\t\t: Unique ID: 0x7160f88cb991bd5a
GPU[2]\t\t: Unique ID: 0xac7e36c9cf753afd
GPU[3]\t\t: Unique ID: 0x7c2431bef0a19e9c
GPU[4]\t\t: Unique ID: 0x57f5c23cb997acc7
GPU[5]\t\t: Unique ID: 0x9f0c86e17f55a44d
GPU[6]\t\t: Unique ID: 0xb1a42e0d0b35ae5c
GPU[7]\t\t: Unique ID: 0xe34f75a476cede3d
==========================================================================================
================================== End of ROCm SMI Log ===================================
"""


def _uuids(*gpus):
    """`ROCR_VISIBLE_DEVICES` naming `MI355X_HW`'s `gpus` by unique id, in order,
    as the GPU pool's lease does."""
    ids = [r.split("0x")[1] for r in MI355X_UNIQUE.splitlines() if r.startswith("GPU[")]
    return ",".join(f"GPU-{ids[g]}" for g in gpus)


def _plant_unique(tmp_path, monkeypatch, mask):
    """`_plant` on `MI355X_HW`'s node, its rocm-smi printing `MI355X_UNIQUE` too, under
    ROCm's mask `mask`, or none when it is None."""
    _plant(tmp_path, monkeypatch, FREE)
    bindir = tmp_path / "bin"
    (bindir / "showhw").write_text(MI355X_HW)
    (bindir / "unique").write_text(MI355X_UNIQUE)
    smi = bindir / "rocm-smi"
    case = f'case "$*" in *--showuniqueid*) cat {bindir}/unique;;'
    smi.write_text(smi.read_text().replace('case "$*" in', case, 1))
    if mask is not None:
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", mask)


#: (ROCm's mask, rocm-smi GPUs, their HIP ordinals) on `MI355X_HW`'s node.
MASKED = [
    # A lease of GPUs 4-7, listed in KFD node order (6, 7, 8, 9).
    (_uuids(7, 4, 6, 5), (4, 5, 6, 7), "1,3,2,0"),
    # HIP numbers them in the mask's order, not their nodes'.
    (_uuids(4, 5, 6, 7), (4, 5, 6, 7), "0,1,2,3"),
    (_uuids(4, 5, 6, 7), (6, 4), "2,0"),
    # Of GPUs 0-3, the four lowest nodes: as with no mask.
    (_uuids(3, 0, 2, 1), (0, 1, 2, 3), "1,3,2,0"),
    # ROCm's own ordinals 4-7: KFD nodes 6-9.
    ("4,5,6,7", (4, 5, 6, 7), "1,3,2,0"),
    (None, (4, 5, 6, 7), "5,7,6,4"),
]


@pytest.mark.parametrize("mask, gpus, hip", MASKED)
def test_under_rocm_s_mask_a_gpu_s_hip_ordinal_is_its_place_in_the_mask(
    tmp_path, monkeypatch, mask, gpus, hip
):
    _plant_unique(tmp_path, monkeypatch, mask)
    assert hip_visible(gpus) == hip


@pytest.mark.parametrize(
    "mask, gpus, shown",
    [
        (_uuids(7, 4, 6, 5), (4, 5, 6, 3), "[7, 4, 6, 5]"),
        # Set but blank, ROCm's mask shows HIP no GPU.
        ("", (3,), "[]"),
        (" ", (3,), "[]"),
    ],
)
def test_a_gpu_rocm_s_mask_hides_refuses(tmp_path, monkeypatch, mask, gpus, shown):
    _plant_unique(tmp_path, monkeypatch, mask)
    with pytest.raises(GpuRefusal) as refused:
        hip_visible(gpus)
    assert str(refused.value) == (
        f"ROCR_VISIBLE_DEVICES shows HIP rocm-smi GPUs {shown} alone, and the run "
        "names GPU [3]"
    )


@pytest.mark.parametrize("entry", ["GPU-0123456789abcdef", "8", "card4", ""])
def test_a_mask_entry_naming_no_gpu_refuses(tmp_path, monkeypatch, entry):
    _plant_unique(tmp_path, monkeypatch, f"{_uuids(7)},{entry}")
    with pytest.raises(GpuRefusal, match=f"'{entry}' is neither"):
        hip_visible((7,))


@pytest.mark.parametrize("entry", [_uuids(7), "4"])
def test_a_mask_naming_a_gpu_twice_refuses(tmp_path, monkeypatch, entry):
    # ROCm's ordinal 4 is GPU 7, on the fifth-lowest KFD node.
    _plant_unique(tmp_path, monkeypatch, f"{_uuids(7, 4)},{entry}")
    with pytest.raises(GpuRefusal, match=f"'{entry}' names GPU 7 again$"):
        hip_visible((7,))


@pytest.mark.parametrize("mask, gpus, hip", MASKED)
def test_a_hip_ordinal_names_the_rocm_smi_gpu_at_its_place_among_hip_s_gpus(
    tmp_path, monkeypatch, mask, gpus, hip
):
    _plant_unique(tmp_path, monkeypatch, mask)
    ordinals = tuple(int(k) for k in hip.split(","))
    assert smi_gpus(ordinals) == ",".join(map(str, gpus))


@pytest.mark.parametrize(
    "mask, ordinals, seen, past",
    [
        (_uuids(7, 4, 6, 5), (0, 4), "[7, 4, 6, 5]", "[4]"),
        # Set but blank, ROCm's mask shows HIP no GPU.
        ("", (0,), "[]", "[0]"),
        (None, (2, 8), "[3, 0, 2, 1, 7, 4, 6, 5]", "[8]"),
    ],
)
def test_a_hip_ordinal_past_the_gpus_hip_numbers_refuses(
    tmp_path, monkeypatch, mask, ordinals, seen, past
):
    _plant_unique(tmp_path, monkeypatch, mask)
    with pytest.raises(GpuRefusal) as refused:
        smi_gpus(ordinals)
    assert str(refused.value) == (
        f"HIP numbers rocm-smi GPUs {seen} alone, and the run names HIP device {past}"
    )


def _compass_gpus(to: str, gpus: str) -> tuple[int, str, str]:
    """`compass_gpus TO GPUS` from `_lib.sh`, run from /: its exit code, its
    output and its error output."""
    lib = PREFLIGHT.parent / "_lib.sh"
    done = subprocess.run(
        ["bash", "-c", f'source {lib}; compass_gpus "$0" "$1"', to, gpus],
        cwd="/",
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode, done.stdout.strip(), done.stderr.strip()


@pytest.mark.parametrize("mask, gpus, hip", MASKED)
def test_the_scripts_map_gpus_both_ways_as_hip_visible_does(
    tmp_path, monkeypatch, mask, gpus, hip
):
    _plant_unique(tmp_path, monkeypatch, mask)
    smi = ",".join(map(str, gpus))
    assert _compass_gpus("hip", smi) == (0, hip, "")
    assert _compass_gpus("smi", hip) == (0, smi, "")


def test_the_scripts_refuse_a_gpu_the_mask_hides_from_hip(tmp_path, monkeypatch):
    _plant_unique(tmp_path, monkeypatch, _uuids(7, 4, 6, 5))
    seen = "rocm-smi GPUs [7, 4, 6, 5] alone, and the run names"
    hidden = f"compass_gpus: ROCR_VISIBLE_DEVICES shows HIP {seen} GPU [3]"
    assert _compass_gpus("hip", "4,3") == (1, "", hidden)
    past = f"compass_gpus: HIP numbers {seen} HIP device [4]"
    assert _compass_gpus("smi", "0,4") == (1, "", past)


def test_a_gpu_rocm_smi_does_not_list_refuses(tmp_path, monkeypatch):
    _plant(tmp_path, monkeypatch, FREE)
    with pytest.raises(GpuRefusal, match=r"^rocm-smi --showhw lists no GPU \[8\]$"):
        hip_visible((0, 8))


def test_preflight_exports_the_hip_devices_of_the_free_rocm_smi_gpus(
    tmp_path, monkeypatch
):
    _plant(tmp_path, monkeypatch, FREE)
    bindir = tmp_path / "bin"
    (bindir / "showhw").write_text(MI355X_HW)
    # rocm-smi GPUs 0 and 1 idle and empty, the rest busy.
    use = "".join(f"GPU[{i}]\t\t: GPU use (%): {0 if i < 2 else 100}\n" for i in EIGHT)
    (bindir / "use").write_text(use)
    (bindir / "memuse").write_text(
        "".join(f"GPU[{i}]\t\t: GPU Memory Allocated (VRAM%): 0\n" for i in EIGHT)
    )
    smi = (bindir / "rocm-smi").read_text()
    smi = smi.replace(
        "*--showhw*)",
        f"*--showuse*) cat {bindir}/use;;\n*--showmemuse*) cat {bindir}/memuse;;\n"
        "*--showhw*)",
    )
    (bindir / "rocm-smi").write_text(smi)
    flight = subprocess.run(
        ["bash", str(PREFLIGHT)], capture_output=True, text=True, check=False
    )
    assert "idle and empty: 0 1\nexport HIP_VISIBLE_DEVICES=1,3\n" in flight.stdout


def _preflight(tmp_path, monkeypatch, use, vram, rocminfo=""):
    """Run preflight.sh with `rocm-smi --showuse` / `--showmemuse` reading
    `use` / `vram` percent on GPUs 0..n-1, and `rocminfo` running `rocminfo`."""
    _plant(tmp_path, monkeypatch, FREE)
    bindir = tmp_path / "bin"
    for name, label, pct in (("use", "GPU use (%)", use), ("mem", "VRAM%", vram)):
        rows = "".join(f"GPU[{i}]\t\t: {label}: {p}\n" for i, p in enumerate(pct))
        (bindir / name).write_text(rows)
    smi = (bindir / "rocm-smi").read_text()
    smi = smi.replace(
        "*--showhw*)",
        f"*--showuse*) cat {bindir}/use;;\n*--showmemuse*) cat {bindir}/mem;;\n"
        "*--showhw*)",
    )
    (bindir / "rocm-smi").write_text(smi)
    (bindir / "rocminfo").write_text(f"#!/bin/sh\n{rocminfo}\n")
    return subprocess.run(
        ["bash", str(PREFLIGHT)], capture_output=True, text=True, check=False
    )


def test_preflight_books_only_gpus_at_zero_use_and_zero_vram(tmp_path, monkeypatch):
    flight = _preflight(tmp_path, monkeypatch, use=(0, 0, 3), vram=(0, 3, 0))
    assert "idle and empty: 0\nexport HIP_VISIBLE_DEVICES=0\n" in flight.stdout


def test_a_failing_rocminfo_fails_preflight(tmp_path, monkeypatch):
    flight = _preflight(tmp_path, monkeypatch, (0,), (0,), rocminfo="exit 1")
    assert "rocminfo did not return in 25 s (exit 1)" in flight.stderr
    assert flight.stdout.endswith("\nPREFLIGHT_RC=1\n")


def test_preflight_reads_use_before_rocminfo_wakes_the_gpus(tmp_path, monkeypatch):
    wake = f"sed -i 's/: 0$/: 1/' {tmp_path}/bin/use"
    flight = _preflight(tmp_path, monkeypatch, (0, 0), (0, 0), rocminfo=wake)
    assert "GPU[1]\t\t: GPU use (%): 0\n" in flight.stdout
    assert "idle and empty: 0 1\n" in flight.stdout


def test_a_process_exiting_mid_census_prints_nothing(tmp_path, monkeypatch):
    # The first census read kills a process the glob already listed and waits
    # (up to 5 s) for its /proc entry to go.
    env = tmp_path / "env.sh"
    env.write_text(
        "unset BASH_ENV; sleep 60 & victim=$!\n"
        'read() { if [ -n "$victim" ]; then kill $victim; n=0\n'
        "  while [ -e /proc/$victim ] && [ $((n += 1)) -le 500 ]; do sleep 0.01; done\n"
        '  victim=; fi; builtin read "$@"; }\n'
    )
    monkeypatch.setenv("BASH_ENV", str(env))
    flight = _preflight(tmp_path, monkeypatch, (0,), (0,))
    assert "processes visible: " in flight.stdout
    assert "No such file" not in flight.stderr, flight.stderr


def _kfd(tmp_path, monkeypatch, gpu, vram, table=TEN):
    """A KFD tree of two CPU nodes and ten GPU nodes, in which PID 3362894,
    on no DRM device in LISTING, holds `vram` bytes of the `gpu`-th GPU node
    (KFD node `gpu` + 2) alone; `rocm-smi --showhw` prints `table`."""
    (tmp_path / "bin" / "showhw").write_text(table)
    kfd = tmp_path / "kfd"
    proc = kfd / "proc/3362894"
    proc.mkdir(parents=True)
    for node in range(12):
        (kfd / f"topology/nodes/{node}").mkdir(parents=True)
        gpu_id = 100 + node if node > 1 else 0
        (kfd / f"topology/nodes/{node}/gpu_id").write_text(f"{gpu_id}\n")
        if gpu_id:
            (proc / f"vram_{gpu_id}").write_text(f"{vram if node - 2 == gpu else 0}\n")
    monkeypatch.setattr(cost_node, "KFD", kfd)


@pytest.mark.parametrize(
    "listings, when",
    [
        ((LISTING,), "before the run, so it was not started"),
        ((FREE, LISTING), "after the run, so it fails"),
    ],
)
def test_memory_held_on_a_named_gpu_without_its_drm_device_fails_the_check(
    tmp_path, monkeypatch, listings, when
):
    out = _plant(tmp_path, monkeypatch, *listings)
    _kfd(tmp_path, monkeypatch, gpu=9, vram=2 << 20)
    with pytest.raises(GpuRefusal) as refused, quiet((8, 9), out):
        pass
    assert str(refused.value) == f"GPU 9 has PID 3362894 on it {when}"


def test_memory_held_only_on_unnamed_gpus_leaves_the_run_alone(tmp_path, monkeypatch):
    out = _plant(tmp_path, monkeypatch, LISTING)
    _kfd(tmp_path, monkeypatch, gpu=2, vram=2 << 20)
    with quiet((8, 9), out):
        pass


def test_the_caller_holding_a_named_gpu_is_left_out_and_others_are_not(
    tmp_path, monkeypatch
):
    out = _plant(tmp_path, monkeypatch, LISTING)
    _kfd(tmp_path, monkeypatch, gpu=9, vram=2 << 20)
    sched = tmp_path / "sched"
    sched.write_text("python3 (3362894, #threads: 66)\n-------\n")
    monkeypatch.setattr(cost_node, "SCHED", sched)
    with quiet((8, 9), out):
        pass
    refused = "^GPU 7 has PID 4242 on it before the run, so it was not started$"
    with pytest.raises(GpuRefusal, match=refused), quiet((7, 9), out):
        pass


def test_the_caller_is_the_kfd_entry_its_first_open_of_dev_kfd_added(
    tmp_path, monkeypatch
):
    # In a container with its own PID namespace, /proc/self/sched names the
    # container's PID; here it names this pytest process, which LISTING lacks.
    out = _plant(tmp_path, monkeypatch, LISTING)
    _kfd(tmp_path, monkeypatch, gpu=9, vram=2 << 20)
    entry = tmp_path / "kfd/proc/3362894"
    entry.rename(tmp_path / "entry")

    class Device:
        def open(self, mode):  # as KFD's, adds the opener's entry
            (tmp_path / "entry").rename(entry)
            return nullcontext()

    monkeypatch.setattr(cost_node, "DEV_KFD", Device())
    monkeypatch.setattr(cost_node, "_ADDED", {})
    assert cost_node.kfd_pid() == "3362894"
    # Once the process holds a GPU its opens add nothing; it is still left out.
    monkeypatch.setattr(cost_node, "DEV_KFD", tmp_path / "held")
    with quiet((8, 9), out):
        pass


@pytest.mark.skipif(not os.path.exists("/dev/kfd"), reason="needs a driver's /dev/kfd")
def test_the_test_session_names_its_kfd_entry_by_its_first_open():
    # tests/conftest.py's imports open /dev/kfd (`atom.utils.forward_context`
    # asks torch for a GPU). Opened there first, this process could not name
    # its own entry, and an in-process `compass measure memory` would refuse
    # it as a process on the GPUs.
    assert cost_node.kfd_pid() == cost_node._ADDED.get(os.getpid())


def test_memory_is_read_on_the_kfd_node_of_the_named_rocm_smi_gpu(
    tmp_path, monkeypatch
):
    # On that node rocm-smi GPU 0 is KFD node 3, the second GPU node.
    out = _plant(tmp_path, monkeypatch, LISTING)
    _kfd(tmp_path, monkeypatch, gpu=1, vram=2 << 20, table=MI355X_HW)
    refused = "^GPU 0 has PID 3362894 on it before the run, so it was not started$"
    with pytest.raises(GpuRefusal, match=refused), quiet((0, 1), out):
        pass


def test_two_gpus_on_one_kfd_node_refuse(tmp_path, monkeypatch):
    _plant(tmp_path, monkeypatch, FREE)
    (tmp_path / "bin" / "showhw").write_text("0    2     0x74a2\n1    2     0x74a2\n")
    with pytest.raises(GpuRefusal, match="two GPUs on one KFD node"):
        hip_visible((0,))
    lib = PREFLIGHT.parent / "_lib.sh"
    shell = subprocess.run(
        ["bash", "-c", f"source {lib}; compass_gpus hip 0"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert shell.returncode == 1
    assert "two GPUs on one KFD node" in shell.stderr
