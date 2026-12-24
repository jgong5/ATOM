# #5384 P measure-ops units on Crusoe: c128_r1's and c8_r1's sampled P records AAC did not reach

One 8-card job on one MI355X node (gfx950): the control unit on card 0, already measured on AAC, beside the other
48 units on cards 1 to 7. When the control ends, `check_control.py` compares its times with AAC's. PASS
lets card 0 take its share too. FAIL stops every unit and discards their points, since they would not price AAC's
reals.

## Files: this folder, at Crusoe `/shared_nfs/xingjche/p5384/`

| file | size | what |
|---|---|---|
| `compass-8bcf6129a.tar` | 95 MiB | tree snapshot, task-5384 @ `8bcf6129a5e9b1ed4a876c29e813fb69ad409241` (sha256 `eb3e01482387...`) |
| `units/<unit>.tar` | 6.6 GiB in all, 144 MiB at most | per unit, `<unit>/plan/` (the record) and `<unit>/store/op_graph/` (only the P graphs it loads) |
| `units/manifest.json` | small | per unit: record, steps, shapes, graph entries, bytes |
| `control_ref_ops.jsonl.gz` | 7.7 MiB | AAC's points of the control unit |
| `run_job.sh`, `run_unit.sh`, `unit_in.sh`, `check_control.py` | small | the job, one unit (host side, container side), the control check |

Image: `docker.io/rocm/atom-dev@sha256:b1dba76e168983ee538bb6aecd7275efdc020dc33638750b3f577c64321bd788`
(`nightly_202612101503`); `run_job.sh` pulls it.

## Steps (inside your Slurm job holding all 8 cards of one node)

    export P5384=/shared_nfs/xingjche/p5384
    export WEIGHTS=/shared_nfs/lingzha/DeepSeek-V4.1-Flash
    export WORK=/tmp/p5384_work TREE_TAR=$P5384/compass-8bcf6129a.tar BACK=$P5384/back
    bash $P5384/run_job.sh

- Cards come by UUID from the node's sysfs, padded to 16 hex digits, and each container gets its one card as
  `ROCR_VISIBLE_DEVICES=GPU-<hex>`; `HIP_VISIBLE_DEVICES` is never set. To name the cards yourself, set
  `UUIDS=GPU-<hex0>,...,GPU-<hex7>` (card 0 first) before `run_job.sh`.
- `RUNTIME=podman` uses podman instead of docker.
- `$WORK/logs/job.log` follows the job: one line a unit with its exit code, the control's check, and the verdict.

## GPU use, time, disk

49 units, one card each: about 60 to 75 min a unit (start about 5 min, the first FlyDSL builds about 10 min,
then 27k to 41k points at 450 to 1,000 a minute on AAC). The job runs about 7 h on 8 cards, about 55
GPU-h. `/tmp` holds the tree (about 1 GB), the shared kernel caches (a few GB) and one unpacked unit a card (at most
144 MiB each), removed once its points are packed: under 10 GB at once.

## What to bring back

`$BACK` (`/shared_nfs/xingjche/p5384/back/`): one `<unit>.points.tar` per unit that published (about 350 MB each;
job b's first three were 346 to 382 MB), `control_check.txt`, `VERDICT` (KEEP or DISCARD) and the units' logs. Then
release the job. At that size the packs go straight to AAC, not through g27: one directory per job,
`/shared/amdgpu/home/xingjche_qle/agent_team/scratch/crusoe/p5384/back/<job>/`, synced as they arrive.

## What we do with it (not you)

On AAC, inside a lease on the P store's node, `merge_back.sh STORE UNITS BACK...` reads each job's directory there in
place. It merges a directory once its control passed: its `VERDICT` reads KEEP or, before `run_job.sh` writes
`VERDICT` at the job's end, its `control_check.txt` ends PASS. It leaves one with neither, or with DISCARD, untouched,
and skips a pack still syncing. It checks each unit's `run.json` platform (MI355X gfx950, PTL disabled, the image's ROCm 7.2.4, aiter
22d5c7a45, RCCL 2.27.7, torch 2.10.0+rocm7.2.4, atom digest 60f13bf5c876). It then copies the unit's points into the
P store and its `out/` beside AAC's units, for `compass fit ops`, and notes the tar as merged, so it runs again as
packs arrive. The control's points are not merged; AAC holds its own.
