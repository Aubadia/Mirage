# NablaFuzz representation comparisons and reference selection

## Owner requirements

Starting at `831b58649434f3bcb9439a315cbdf1850f0c16bc`, specify one
decision per mutant, check and mode for repeated direct values and partial
Jacobians. Allow eligible same-source variants as references. Cover sorting
and lost representations in acceptance examples. Freeze the candidate list
at search end, wait for possible higher priorities, preserve cutoff results
and prevent duplicate counts on recovery. Keep native labels, calls and
budgets unchanged. The owner subsequently required first recoverable
commit as the statistical boundary and mandatory recovery of all decisions
supported by durable evidence. The owner also approved common active
time accounting and explicit closure of call limits after restart.
Only specifications and this log are in scope.

## Inherited behavior

- [Oracle FR-2–3](../../specs/oracle.md#fr-2--pair-selection-and-execution)
  separates five checks, verifies actual inputs and compares captured
  observations. [Architecture](../../specs/architecture.md#oracle-boundary-and-replay)
  delegates selection to the Oracle rules.
- [NablaFuzz FR-4](../../specs/nabla_fuzz.md#fr-4--preserve-the-representation-through-input-copying)
  searches once per source, device and primary. FR-6 compares fixed budgets.
  [Parallel Execution FR-5](../../specs/parallel_execution.md#fr-5--resume-with-two-checkpoints)
  restores committed evidence and spent budgets.

## Decisions and consequences

- `5c8c7f76` compares ten eligible direct outputs in call order with aligned
  inputs and controlled draws. One or more mismatches contribute one
  disagreement and one comparison, so repeats cannot inflate the sample.
  Check overall Jacobian eligibility first. For eligible pairs, retain
  gaps even when an aligned mismatch decides the mode. Without a mismatch,
  incomplete or empty sets are skipped. Only complete agreement passes.
  This prevents fabricated zeros and order-dependent verdicts.
- Prefer contiguous candidates, then the original within each priority,
  then stable candidate order. Record the execution ID to distinguish
  equally ranked variants. The added `variant` kind represents a
  noncontiguous fallback. Architecture and NablaFuzz reference Oracle FR-2
  to avoid conflicting fallback rules.
- `f8e4ef30` uses one-based direct call indices and floating tensors.
  The native PyTorch driver (`src/torch_adtest.py`, lines 27–38 under
  `baseline/NablaFuzz/NablaFuzz-PyTorch-Jax`) checks each repeat against
  the first. With `src/classes/torch_library.py` lines 152–173 and 230,
  both deviations of 0.08 pass thresholds 0.101 and 0.10116. Call 10
  differs by 0.16 against 0.101. Independent sorting hides this difference.
  The second fixture rejects C1 on representation loss and selects C2,
  verifying that qualification precedes ranking.
- Freeze IDs and order for the same source in the existing search batch.
  An undispatched candidate can still outrank an observed fallback.
  Delay only the affected decision until the choice is settled, without
  requesting work or extending limits. Record finalization time so a later
  result cannot change an earlier denominator. Preserve pending state and
  committed decisions by case, check and mode across recovery.
- The first durable, recoverable verdict commit makes the finalization
  time in `12c9daeb` precise. Selection and computation alone leave no
  recoverable verdict. Preserve elapsed time and calls charged at that
  commit across restarts so delayed reporting cannot shift either cutoff.
  Apply the two limits separately and inclusively. Charge a call at entry
  so a commit during call N+1 cannot qualify for the first N calls.
- Inventory unfinished comparisons on every recovery. Retain sufficient
  snapshots and selection evidence until the verdict commits because
  fingerprints alone cannot reproduce a numerical mismatch. Mandatory
  comparison of saved evidence preserves late findings without reopening
  the execution budget or backdating a verdict. Reuse the first commit
  to prevent duplicate credit.
- Both workflows use the union of actual work intervals per item.
  Recovery and durable writes consume time even when they overlap other
  work. Reporting downtime separately avoids charging an outage or
  granting a fresh budget. Uncertain timing cannot establish time credit
  and leaves the independent call comparison intact.
- Clarify the no-backfill rule in `5fecb6ce`. Entry to call N+1 seals N.
  Without another call, finish the required inventory and all supported
  verdict commits before sealing N. Otherwise an early report could
  suppress a mismatch recovered at the same call count. Preserve each
  provisional snapshot and the sealed result separately across restarts.

## Verification and limits

- The first two commits passed staged checks. Their range checks lacked
  the decision file because authorization then covered specifications only.
  The owner now authorized this consolidated log.
- `git diff --check`, `git diff --cached --check` and
  `python3 -B scripts/repository_checks.py staged` passed. A local Markdown
  check resolved 47 anchors across the four specifications and this log.
  A line comparison against `f8e4ef30` preserved all existing NablaFuzz
  acceptance examples.
- Traced the adapter's pair submission, Oracle FR-2–3, cutoff reporting
  and checkpoint restoration against delayed dispatch, reversed completion,
  terminal fallback and recovery. The cutoff example uses a reporting
  boundary within a full run. A hard timeout still ends the item.
- These are specification checks. No implementation, tests, experiments,
  baseline execution or external synchronization occurred. Independent
  review and runtime verification remain outstanding.
- For the recovery revision, the staged repository and whitespace checks
  passed. A local check resolved 50 Markdown anchors and preserved the
  acceptance cases in all three changed specifications from `12c9daeb`.
  Tracing the fixtures gives no credit at 10 seconds for a verdict
  computed at 9 and committed at 11, and one comparison at 11. Likewise,
  the first commit during call N+1 misses N even after recovery. Reviewed
  recovery before and after commit, repeated crashes and missing evidence
  against Parallel Execution FR-5. Runtime behavior remains untested.
- For the timing and call limit revision, staged repository and whitespace
  checks passed. Verified 53 Markdown anchors and preserved all acceptance
  cases from `5fecb6ce`. Decimal arithmetic confirmed 9.5 seconds of work
  exceeds 9.25 and meets 9.5 exactly, with 5 seconds of downtime separate.
  Traced recovery at N with and without a provisional report to the same
  single mismatch. Entry to N+1 before recovery excludes it at N.
