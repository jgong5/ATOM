# SPDX-License-Identifier: MIT
"""A pipeline's laws, a part a stage: `compass fit steps` and `compass fit
host` fit a pipelined record as one entry holding a part per pipeline stage
under ``stages``, beside what it states once for every stage. `compass run`
(`run.stage_part`, `run.host_part`) and the calibration rehearsal
(`calib.engine.Law`) read a stage's part by the one rule here."""


def stage_part(entry: dict, stages: int, stage: int, what: str) -> dict:
    """The step law or host laws `entry`, named `what`, as pipeline stage
    `stage` of `stages` reads them: above one stage, its part under ``stages``
    at `stage`, beside what `entry` states once for every stage; on one stage,
    `entry` itself. Refused where its parts are not one per stage."""
    parts = entry.get("stages")
    if parts is None and stages == 1:
        return entry
    if parts is None or len(parts) != stages:
        held = "no part per stage" if parts is None else f"{len(parts)} stages' parts"
        raise ValueError(
            f"the {what} holds {held}, and this run has {stages} pipeline "
            f"stage{'s' * (stages > 1)}, each priced by its own part of one entry, as "
            "compass fit steps and fit host fit a pipeline"
        )
    return {k: v for k, v in entry.items() if k != "stages"} | parts[stage]


def host_part(host: dict, stages: int, stage: int, what: str) -> dict:
    """`stage_part` of the host laws `host`; an entry with neither laws nor
    parts prices no forward on any stage, and is read as it is."""
    if "laws" not in host and "stages" not in host:
        return host
    return stage_part(host, stages, stage, what)


def stage_vectors(entry: dict) -> bool:
    """Whether the run file's step linear law `entry` prices a pipeline's
    stages by vectors of its own (opt-in, `compass fit steps --stage-record`
    and ``--stage-draft``): no parts under ``stages``, but a later stage's
    prefill vector (``stage_prefill``) or the stage that runs the drafter
    (``draft_stage``). A law stating parts and either is refused: it says
    both how its stages are priced and that they are not."""
    vectors = bool(entry.get("stage_prefill")) or entry.get("draft_stage") is not None
    if vectors and "stages" in entry:
        raise ValueError(
            "the run file's step linear law holds a part per stage under stages "
            "and stage_prefill or draft_stage beside them; a pipeline's law is "
            "either, the parts of compass fit steps on its stages' records or the "
            "one entry of its --stage-record and --stage-draft"
        )
    return vectors
