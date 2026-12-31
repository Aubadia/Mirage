# Cluster parallel execution draft

## Owner direction

Draft only the Parallel Execution scheduling and persistence rules and the
Execution Environments resource contract. Keep static disjoint node ranges,
dynamic local dispatch, isolated fresh processes and native outputs. Preserve
the study and CLI. Include interruption tests and a bounded scaling pilot.
Leave review markers intact for independent review. No implementation,
cluster job, image, database access or experiment is in scope.

## Inherited constraints

At `c8e0b777d54f29af9b294499a388a1850f628bb1`, NablaFuzz FR-6 fixes the
three seeds, one filtered stream per pair, five independent searches,
limits and cost attribution. Architecture and Engine FR-3–4 keep learning
and recovery ordered within an item. Oracle FR-2 binds cutoffs to durable
verdicts. Parallel Execution FR-2–5 retain exclusive claims, output formats,
filter evidence and checkpoint recovery. Execution Environments FR-2–4
require verified images, comparable resources and restricted children.

## Draft decisions

- Put the slot cap in the plan to preserve the CLI and make the comparison
  auditable. Default to one for unprepared runs and reject excess capacity
  requests to prevent silent changes in contention. Reserve a supervisor
  core so collection can progress under load.
- Use a bounded view of ready items in API and configuration order. This
  keeps blocked searches out of slots and permits reconstruction from commits.
  Keep range claims through shutdown to prevent two summary publishers.
- Publish from verified commits so disposable local files and batched writes
  cannot advance recovery or statistical cutoffs. Treat allocation loss as
  interruption to avoid manufacturing item timeouts.
- [Slurm CPU management](https://slurm.schedmd.com/cpu_management.html)
  separates allocation from binding. [Site limits](https://man.twcc.ai/@f1-manual/partition)
  vary by queue, so installed memory alone cannot justify 111 slots.
  [Slurm signals](https://slurm.schedmd.com/sbatch.html) are optional and
  routing depends on launch settings. Verify receipt before relying on
  graceful shutdown. Use the smallest suggested pilot point as the relative
  efficiency baseline to avoid another full workload.

## Verification

- The branch creation reflog, worktree list, status and revision checks
  showed a clean independent `ilsao/cluster-parallel-03f7` at the base
  above matching local `feat/NablaFuzz`. Only the two drafts and this log
  changed. No experiment artifacts were created or superseded.
- Traced the proposed `mirage nabla-fuzz` listing, default, explicit and
  invalid settings through dispatch, native output, recovery and reporting
  against the contracts above and upstream batch writer. The CLI table and
  old headings remain intact. A local path, fragment and line check passed
  for 43 links. Searching specs found no old serial range instructions.
- `git diff --check`, `git diff --cached --check` and
  `python3 -B scripts/repository_checks.py staged` passed. Post-commit range
  checks are reported with the commit. These are document checks only.
  Runtime unit and E2E tests, binding, signal handling and pilot measurements
  remain unverified. The coordinator reviews the draft decisions before
  human approval.

## Review follow-up on filter recovery

- The owner requests a document-only correction to FR-2, FR-4 and FR-5
  at `f13e8aefe779aab527751c8cde5a7f1e05e0e4be`. Preserve required filter
  calls and duplicates, prevent recovery retries and distinguish main
  safety limits from post-run filtering and reporting.
- NablaFuzz FR-2 and FR-6 require native filtering, actual entry counts,
  partial costs and deferred selection on incomplete costs. Oracle FR-2
  preserves cutoff history. The old fresh-directory retry wording could
  repeat charged calls, so only the batch inventory is reconstructed.
- Track individual calls within each filter job to distinguish legitimate
  native repeats from reissues. Require evidence of non-entry for first
  execution after interruption. Unknown entry blocks affected work because
  either assuming completion or repeating the call could distort costs.
- Traced the 799-second candidate and two recoveries of A, B and C against
  those rules. The staged repository and whitespace checks passed, as did
  all 26 local links and original headings. No runtime tests were run.

## Review follow-up on scaling

- The owner requests matched pilot work, explicit throughput and resource
  denominators, and cross-seed isolation. Keep the original slot matrix
  and the Execution Environments FR-3 physical-core convention.
- Measure from supervisor startup through final publication to include
  scheduling and persistence. Check source fingerprints and completed
  identities because matching seeds can hide timeouts. Use illustrative
  one-hour and half-hour windows to distinguish observed throughput from
  speedup on equal work. Count occupied slots during I/O to expose the
  difference between occupancy and actual CPU consumption.
- Checked the examples against the stated denominators. The timeout yields
  110 / 112 relative efficiency, while the utilization example gives 28 / 112
  CPU and 28 / 28 occupied slots. The 26 local links, original headings,
  draft marker, whitespace and staged repository checks passed. Both
  revision ranges are checked after commit and reported separately. Only
  specification text and this log changed. No experimental artifacts,
  executable tests or pilot runs were produced. Independent review is pending.
