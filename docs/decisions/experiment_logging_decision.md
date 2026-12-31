# Experiment logging review draft

## Request

Define local retention and Grafana delivery for every future Mirage experiment, including failures, interruptions, resumes and arbitrary baselines. The assignment authorizes an English review draft, one discovery link and this log. Human review remains pending. No service access, implementation, experiments or changes to existing approvals.

## Inherited constraints

- The coordinator supplied the monitor facts in the draft. They are the only evidence for current service behavior. No repository Grafana contract surfaced in `git grep -il grafana`.
- [Architecture](../../specs/architecture.md#oracle-boundary-and-replay) and [coverage](../../specs/coverage_and_deduplication.md) govern evidence and metric meaning. Preserve the [parallel execution](../../specs/parallel_execution.md) and [environment](../../specs/execution_environments.md) drafts' ownership, recovery, accounting and isolation where applicable.
- AGENTS.md and CONTRIBUTING.md govern review, storage and repository checks. The dedicated worktree on `ilsao/experiment-logging-6084` started clean at local `feat/NablaFuzz` commit `5bb988af68aed713ad99b4308d06e3d90207d910`. Branch creation reflog, worktree list and revision checks agreed. The work volume had 359 GB available.

## Draft decisions

- Link [the proposal](../../specs/experiment_logging.md) from the README because the scope spans baselines. Leave existing component documents and entry points unchanged.
- Separate durable local events from monitor snapshots. Private streams avoid interleaved writes. Stable source bindings permit repair after forced termination without granting research credit. Fenced per-key sequencing and delayed timestamp assignment prevent equal-second overwrites even after restart.
- Block ambiguous mappings and report delivery gaps to protect the meaning of baselines and measurements. Require separate evidence for append, ingestion and display because the monitor can replace rows and filter curves. The proposed JSONL is illustrative. Receiver validation and any schema or panel extensions require follow-up review.
- No experiment artifacts were produced, modified or removed. No test programs, service checks, unit or E2E runs apply to this documentation-only assignment.

## Verification

Reviewed the three-file diff against the request and the linked contracts, including recovery after allocation loss and the distinction between symptoms and confirmed defects. The README leads to the single draft. No CLI or runtime selection changed. Local Python checks resolved all 13 local links including anchors and parsed seven JSONL objects with integer timestamps. `git diff --check`, `git diff --cached --check` and `python3 -B scripts/repository_checks.py staged` passed. These checks establish document consistency only. Live delivery and human approval remain outside this review draft.
