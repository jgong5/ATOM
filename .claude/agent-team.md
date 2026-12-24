---
repo: jgong5/ATOM
integration_branch: feature/atomcompass_new
gate_task: scripts/compass/gate_cpu.sh
gate_targeted: scripts/compass/gate_targeted.sh
design_entry: atom/compass/design/README.md
never_touch: ROCm/ATOM
new_tests_dir: tests/compass
import_check: python3 -c "import atom; print(atom.__file__)"
split_loc: 2000
landing_lock: agent-team/landing-lock
landing_lock_hours: 4
gate_base_update: true
---
**This environment.** Each owner runs from their own environment and keeps a
git-ignored `.claude/agent-team.local.md` in the main worktree
(`$(git rev-parse --path-format=absolute --git-common-dir)/../.claude/`, not
the task worktree) saying how it meets the requirements below: where git,
`gh` and `python3` run, path mappings, file ownership, the CPU gate container
and how to stage into it, GPU node access. Read it before anything else. If
it is missing, stop and ask the owner to write it from this file. Scratch and
working logs go in `agent_scratch/`, beside the repository.

## Several owners

Several owners drive agents on this repository at once, each through their
own `gh` login. Ownership is the assignee:

- **Scope.** A `run` acts only on issues and PRs assigned to its own `gh`
  login: claim, review, develop and land all stay inside that set. Every
  other open issue and PR belongs to someone else; `status` may report
  them, nothing else touches them, except the item's ruler's `verdict`
  (`verdict.md`). One exception: in a stack that holds
  another owner's PR, linking, unstacking and base PATCHes may name it,
  since they land and push nothing.
- **Assignee on creation.** Every issue and PR gets an assignee when it is
  created: an issue its creator's login, a PR the assignee of the issue it
  delivers (its creator's login when it delivers none). With `gh issue
  create`, pass `--assignee @me`. Over REST, `@me` is not accepted: read
  the login with `gh api user --jq .login` and pass `-f
  "assignees[]=<login>"` to `POST repos/<repo>/issues`; `POST
  repos/<repo>/pulls` takes no assignee, so follow it with `POST
  repos/<repo>/issues/<pr>/assignees`. An issue or PR with no assignee is
  in no run's scope: `status` lists it, and an owner assigns it.
- **Reassignment** replaces the assignee, never adds one, and moves an
  issue and its open PRs together, so nothing is in two runs' scope. It takes effect at the next pass: the old
  owner's run stops touching them, the new owner's run takes them over
  (recreating the worktree from the PR branch). A push rejected during the overlap is
  fetched and merged, never forced.
- **Rulers.** An escalation about a design decision (a D-numbered decision,
  a document under `atom/compass/design/`, a new hook point in ATOM) opens
  with `Needs ruling from @jgong5:`, so @jgong5 rules it whoever the
  assignee is. Any other escalation follows `rules.md` (Escalations). A
  design item whose ruler is not @jgong5 is handed to @jgong5 through
  `verdict`, not ruled.

## Environment requirements

- Git, `gh`, `python3`, the gates and the `agent-team` scripts run where
  the local file says, with the project's toolchain; a stray host Python
  that happens to work tells you nothing.
- A `gh` login with write access to `repo`, recent enough that `gh pr view`
  accepts `closingIssuesReferences` (`pr_state.py` asks for it on every PR;
  2.45.0 rejects it), and the `gh stack` extension.
- Every owner runs agent-team 0.30.1 or later: with `landing_lock` and
  `gate_base_update: true` it runs full gates outside the landing lock
  (`overlay.md`, The short window), where an earlier version can land a
  batch on its targeted commands alone. Each checkout sets `gate_jobs` in
  its local file (`overlay.md`, `gate_jobs`).
- Files a git command writes are owned by the user who edits them; if git
  runs as another user (root in a container), chown the worktree after every
  git command that writes files (worktree add, fetch into a branch, merge,
  checkout) and check nothing is left.
- **The CPU gates run in a CPU environment with no GPU driver**:
  `gate_targeted.sh`, the task gate, at each round's head (by default;
  where torch finds a GPU driver it runs as in the GPU container), and
  `gate_cpu.sh`, the batch gate, on a batch of approved PRs outside the
  landing lock (`land.md`, Short window), each on a
  `scripts/compass/snapshot.sh` tarball of its tree
  (`scripts/compass/README.md`). A red batch gate is judged as `land.md`
  (Judge a red) says. Not where a driver is present:
  kernel tests in the CPU gate run on the device there and fail at the base
  too. New tests in `new_tests_dir` are CPU-only: they pass there with no
  driver.
- **Python resolution.** Run `python3` and `pytest` from the tree's root, or
  with `PYTHONPATH` set to it, and run `import_check` before trusting a
  result: an environment with another ATOM checkout resolves `atom` there
  from anywhere else. A container that runs a tree mounts the worktree
  root's parent, not the tree alone; mounting one tree makes `pytest` fail
  with a path error.
- **The local integration branch.** The Compass scripts diff against the
  local `feature/atomcompass_new` when it exists, before
  `fork/feature/atomcompass_new`, so a stale local branch gives them a wrong
  base unless `COMPASS_INTEGRATION_REF` names the ref. Other owners land
  without touching your clone, so fetch and fast-forward the local branch,
  or set `COMPASS_INTEGRATION_REF=fork/feature/atomcompass_new`, before
  staging any gate.

## Project rules

- **`atom-issue` is not claimable.** An issue labelled `atom-issue` is a
  defect or inefficiency in ATOM itself, which Compass does not model; ATOM's
  side fixes it. A `run` never claims, briefs or develops one.
- **Few ATOM hook points.** Hook Compass into ATOM at the fewest points (a
  factory, a constructor, or a bootstrap patch applied only when Compass is
  on), never with per-use-site wrappers in ATOM's engine or frontend files.
  Compass-off behaviour stays byte-identical. A task touching ATOM engine
  code compares the hook options under Decided in its Dev record before
  building.
- **Production reachability.** Code a PR adds or changes outside a `tests/`
  directory must run from an entry point under some production
  configuration. For `atom/` the entry points are ATOM's serving and
  offline engine startup, Compass on or off; elsewhere, the invocation a
  README, this file or CI documents. Code only tests reach, including code
  a test installs by monkeypatch or assignment (as `wrap_encode` /
  `wrap_decode` in `atom/utils/compass_loop.py` were), is a violation. One
  exception: a building-block PR may carry code its own head does not reach
  if its body names the issue whose PR wires that code into an entry
  point's path (`Wired by #N`). It is reviewed when ready; its review
  checks the block, and that #N's brief consumes what the block adds. It
  lands only with its wiring PR, in one batch: the blocks and the wiring
  PR form one `gh stack`, the blocks below (Re-basing a stack, below).
  Each block carries `agent-team/hold-landing` until every PR in the stack is
  approved. The labels then come off, and the stack takes one batch gate and
  lands bottom-first in one window (`land.md`, Short window). A batch, gate
  or Land it, that loses the wiring PR loses its blocks too, and they get
  `agent-team/hold-landing` back. A block held only by `agent-team/hold-landing` and
  approved at its head does not count toward `max_tasks`. A task whose open
  dependencies all have open PRs is claimable, stacked on them.
  A reviewer traces each added or changed non-test symbol at the head, and
  a wiring PR's reviewer its blocks' too, to a caller outside `tests/` and
  on up to an entry point; a violation is a required finding and blocks
  APPROVE until the PR wires or deletes the code.
- **Labels.** An issue or PR gets its `module: compass-*` and `dev-process`
  labels from the `compass-labels` skill
  (`.claude/skills/compass-labels/SKILL.md`): run
  `compass_labels.py pr <N> --apply` when it is created, and again whenever a
  PR round adds files the opening round did not touch. Whoever opens an issue
  also gives it one destination label (`M3`, `backlog`, or the `e2e-stage*` it
  belongs to) and one workstream label for its main purpose (`adoption: ux`,
  `adoption: advice`, `adoption: profiling`, `adoption: upstream`,
  `scale: scenarios`, `scale: models`, `scale: systems`, `quality: accuracy`,
  `quality: speed`, `quality: maintenance`); a PR copies both from the issue it
  delivers, and a PR that delivers no issue gets both from its opener, as an
  issue does. An issue in no current milestone or stage carries `backlog`, not
  a title suffix.
- **Inline comments.** `pr_state.py` and the issue-comments endpoint do not
  show inline comments (`pulls/<n>/comments`), and owners review with them.
  Read both endpoints before acting on a PR, and answer every inline
  comment in the next round, whoever posted it. A search over a PR that
  found nothing counts only if it covered both. On REST, merge state is
  `.merged` / `.merged_at`, not `.mergedAt`.
- **`gh` and the fork's parent.** Commands that look up the fork's parent
  (`pr create`, `issue create`, `pr ready`, `stack`) can fail with a ROCm
  SAML error. Never follow the authorization link it prints: use REST on
  `repo`, and prefix `gh stack` with `GH_REPO=<repo>`. Pass file bodies as
  `-F body=@<file>`; `-f` posts the literal path and still succeeds.
  `land.py` cannot land a draft PR: open PRs ready for review, or clear
  draft with the GraphQL `markPullRequestReadyForReview` mutation.
- **Re-basing a stack.** A PR in a `gh stack` refuses a base PATCH with 422.
  Run `gh stack unstack`, PATCH each base, then `gh stack link --base
  <integration_branch>` the whole chain again.
- **Gating a stacked PR.** Run `gate_targeted.sh` with
  `COMPASS_INTEGRATION_REF` set to the parent PR's head, so
  `.compass-changed` lists only this PR's diff. Otherwise it also runs the
  test files the PRs below changed.
- **The GPU gate.** `gate_post_land` is unset: no task and no `run` runs
  `gate_gpu.sh` as a routine. About daily, the owner or an orchestrator runs
  `COMPASS_GPU_GATE_SCOPE=all scripts/compass/gate_gpu.sh` by hand on the
  integration tip; each failure outside the known-failures list is a
  finding issue.
  - **Trigger PRs.** A trigger PR is one whose diff touches a path in
    `scripts/compass/gpu_gate_triggers.txt`, where `gate_cpu.sh` exits 98
    (it lists block tables by name; neither gate runs the device code of
    EPLB or the CUDA-graph capture bounds), or whose review record's
    blind-spot call (below) says its batch needs `gate_gpu.sh`.
  - **Batches.** A batch gate (`SKILL.md`, Land and gate, part 4) holds
    either PRs with no trigger, or one trigger PR, or one stack of building
    blocks with its wiring PR (Production reachability). A trigger batch's
    gate runs in two slot runs (`SKILL.md`, Gate slots) on `R.commit`
    (`land.md`, Short window). The first is `gate_gpu.sh`, in
    the GPU container, judged as `land.md` (Judge a red) says. When it is
    green, or its reds are all the branch's and `batch.py except` names
    them, the second is `gate_task` with `COMPASS_GPU_GATE_DONE` set to
    `R.commit`'s full sha; `batch.py passed` takes the second's exit. A
    batch with no trigger runs `gate_task` alone and needs no GPU. When both
    kinds wait, a session starts the kind it did not gate last. Land it
    takes covered PRs of both kinds in one window.
  - **The blind-spot call.** A reviewer whose PR changes code that only
    test files outside the CPU gate exercise, and touches no trigger path,
    states in the review record whether its batch needs `gate_gpu.sh`.
- **The engine tests.** `gate_cpu.sh` has no vLLM or SGLang. On a docker host,
  `MODEL=<Qwen3-8B dir> timeout 1h scripts/compass/acceptance/engine_tests.sh`
  runs the adapter tests in both engines' images, with no GPU
  (`scripts/compass/acceptance/README.md`).
  - The developer of a PR that edits `compass/engines/vllm/`,
    `compass/engines/sglang/`, `tests/compass/engines/` or
    `scripts/compass/acceptance/mvp_env.sh` runs it at the PR's head and gives
    its last line in `## Testing`.
  - Whoever runs the daily `gate_gpu.sh` runs it on the integration tip too,
    which covers the shared code the engines' hooks call. A failure is a
    finding issue.
- **Timing noise.** A red `gate_cpu.sh` on a batch, or a red
  `gate_targeted.sh` on a task that edits the file, can be timing:
  `scripts/compass/README.md` ("A red CPU gate that may not be your diff")
  covers one timing class in
  `tests/entrypoints/test_stream_marker_properties.py`;
  `TestNoSizeAtWhichACallStopsBeingOne::test_a_long_call_costs_what_it_is_and_not_its_square`
  in the same file also times wall clock and is read the same way.
- **Line count for escalations.** The count an escalation compares is the
  `code` total of `line_count.py` minus the weighted rows of files under
  `atom/compass/design/` and of data a tool generates
  (`scripts/compass/machines/*.json`, fitted law JSONs). The Dev record lists
  the excluded rows. Hand-written code, docstrings, fixtures and tables still
  count.
- **Bound every gate.** Run gates under `timeout`. `gate_targeted.sh`,
  `gate_cpu.sh` and `gate_gpu.sh` print `GATE_TARGETED_RC=`, `GATE_CPU_RC=`
  and `GATE_GPU_RC=` on every exit, pass or fail; a run that shows a pytest
  summary and no such line hung.
