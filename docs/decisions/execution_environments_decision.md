# Define native execution environments

## Owner requirements

Draft [Execution Environments](../../specs/execution_environments.md) for human
review only. Keep one Mirage revision across baseline adapters, separate native
locks from root development, and share one verified SIF per baseline across
comparisons. Preserve native execution, evidence, isolation and recovery.

## Inherited constraints

- [Root metadata](../../pyproject.toml) governs uv development.
  [NablaFuzz FR-1, FR-2, FR-4 and FR-6](../../specs/nabla_fuzz.md)
  govern native parity, generation, copy handling and paired searches.
  Keep all upstream constraints. Python 3.10 remains a candidate only.
- [Architecture](../../specs/architecture.md) assigns tensor and verdict
  responsibilities. [Parallel Execution](../../specs/parallel_execution.md)
  owns planning, isolation, time and durable recovery under [AGENTS.md](../../AGENTS.md).

## Proposed choices for human review

- Ship the same execution sources in native site-packages to avoid resolving
  root metadata on older interpreters. Each runtime must pass import and
  capability checks. This adds validation per build and avoids core forks.
- Follow Docker digest guidance and Apptainer 1.4 conversion, bind and
  environment guidance linked in the draft. Preserve the platform manifest
  and actual SIF with the plan because rebuilding can change file bytes.
  Storage costs buy verifiable reuse. Reject mismatched recovery.
- Check effective access before running cases because site mounts and host
  overrides can expose secrets. Sites unable to enforce limits cannot run.
  Keep the architecture index unchanged since no shared interface changes.

## Design judgments after review

These proposals await human review.

- Upstream `classes/torch_api.py` evaluates signatures, types and API names.
  `torch_test.py` (101–116) launches `torch_adtest.py` in a child Python
  process to sample records and execute generated code. The active filter
  in `torch-diff-filter.py` evaluates the input list and calls `run_code`
  (205–216), which executes candidate code in the same process (24–34).
  Separate trusted data handling from isolated evaluation and check every
  entry and return under Parallel Execution FR-2 and FR-4. Compare generation
  and checks separately so frozen fixtures cannot hide sampling differences.
- Limit cross-environment aggregation to verified reporting. NablaFuzz
  FR-6 requires both sources for a shared cause while excluding unselected
  findings from transfer. Execution evidence remains local to its plan.
- Predeclare hardware and numerical checks to distinguish CPU reassignment
  from a changed environment without relaxing native parity or resetting
  item progress.

## Verification

Reviewed the upstream entry points, proposed command, default native plan,
prepared pairs, copy and Oracle boundaries, invalid inputs and restart
example against the linked drafts, including Parallel Execution FR-2 and
FR-4 and the NablaFuzz FR-6 two-source example.

The owner authorized correcting this log and consolidating the draft and
log into one commit. The correction left the specification unchanged.
All 23 local links and their anchors passed validation. Both `git diff --check`
and `git diff --cached --check` passed, as did
`python3 -B scripts/repository_checks.py staged`.

Scope is documentation only. No runtime tests, builds, experiments or
artifact changes. Native compatibility, isolation and parity remain
unverified pending implementation and human review.
