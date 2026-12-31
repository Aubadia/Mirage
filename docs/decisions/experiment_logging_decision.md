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

## Review revision

The follow-up asks for universal Grafana status, blind selection safeguards
and local wire validation. Work resumed on the clean task branch at
`cbee381f0b64d59741558d49655dbcf214ceb873`, directly above the original
base. The coordinator verified routing, column lookup, extra JSON, GPU
indices and text paths. This supersedes the initial routing uncertainty and
the initial example's model name and list. Only the draft and this log change.

The base [selection rules](../../specs/nabla_fuzz.md#selection-before-transfer)
already restrict selector inputs and require an immutable human choice.
They do not specify monitor isolation or delivery timing. Extend those
protections to side channels and delayed release, keeping operational status
available only to independent operators. No change to selection criteria.

A separate run index and immutable event history supersede local-only handling
of unsupported projections. They preserve truthful status without changing
item statistics. They require new ingestion and Grafana support. The proposed
single-primary counters follow Coverage FR-3, so three new keys can yield two
classes. Monitor semantics still need confirmation. Parallel elapsed time
follows FR-2 across attempts.

### Revision checks

A Python heredoc used SQLite `:memory:` with memory-only temporary storage
and a model of the supplied routes, keys, column lookups and upsert rule.
All four wire objects bound successfully, including serialized path and extra
JSON. Reverse replay retained completion, distinct occurrences stayed separate,
CPU null and zero remained distinct from missing counts. Missing routes and
keys failed lookup. Validation rejected a GPU model string, null key and null
timestamp. A list failed SQLite binding and a stale equal-second update
overwrote completion as expected. This checks examples only. No live receiver,
transport, dashboard or access policy was exercised. Cross-contract review
and local checks covered 16 links including anchors and seven JSONL objects.

## Admission, accounting and release review

The follow-up requires recoverable admission, explicit CPU attribution and
three release states. The clean task branch started at
`e66cca7de04431406de10ee1c736dcffadd16b43`. The coordinator confirmed
that `extra` holds the entire event. The previous simulation serialized only
unmapped fields. Its checks of those fields remain historical evidence and
do not establish full-event retention.

- Reserve submission evidence independently of the run directory so failure
  of its first write remains provable. Reject before dispatch if reservation
  fails. Reuse the failure identity to prevent duplicate reconstruction.
- Preserve [selection](../../specs/nabla_fuzz.md#selection-before-transfer)
  and [CPU accounting](../../specs/nabla_fuzz.md#rq5--equal-cpu-hour-efficiency).
  Freeze the cost boundary by work performed so delayed delivery cannot
  hide research costs or change the reviewed decision.
- Classify by exposure to restricted results. This lets unrelated pilots
  publish normally while preventing renamed studies, full-event copies,
  caches or release timing from bypassing the gate. Require complete history
  because a current snapshot can hide an interruption.

The revised index passed 19 local link and anchor checks and parsed all
seven JSONL objects. A SQLite `:memory:` model round-tripped all four
complete wire events through `extra`, including mapped columns. Reverse
replay, distinct findings and null versus zero passed. The model reproduced
stale equal-second replacement, missing key and route errors and list binding
failure. The producer checks rejected null keys, null timestamps and GPU
model strings. Admission, accounting, history and access examples remain
review criteria. No runtime, service or experiment artifacts changed.

## Grafana maintenance authorization

- The owner authorized direct SSH access for the Mirage experiment monitoring
  agent when Grafana falls short of logging or observability needs.
- Place the grant before the proposed contract to keep it separate from
  pending review. The introduction, FR-2 and FR-6 still govern dual retention,
  generated program isolation, credential protection and blind selection.
- Removing lines 8–12 restored the exact specification bytes at `65e863e2`.
  All 17 local Markdown links and their applicable anchors passed across
  both files, as did `git diff --check`. No runtime entry points or artifacts
  changed. Unit, end-to-end and live service checks were outside scope.
